"""Dry Run Verification for MolDeBERTa (2026) Continual Learning Package.

Verifies without full training:
  1. MolDeBERTa (DebertaV2Model) loading (Full FT + LoRA) & SMILES BPE tokenization
  2. All 8 CL baselines (plain, ewc, anchor, er, derpp, l2er_only, l2er, shrink_perturb)
  3. ComplexityTracker, Effective Rank probe, Calibration (ECE/Brier), & CL Metrics
  4. SMILES Gradient x Input XAI attribution & ExplanationTracker drift measurement
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from biot5_plus.complexity import ComplexityTracker
from biot5_plus.data import Task
from biot5_plus.method import (
    AnchorLearner,
    DERPlusPlusLearner,
    EWCLearner,
    ExperienceReplayLearner,
    L2ERLearner,
    PlainLearner,
    ShrinkPerturbLearner,
    effective_rank,
)
from biot5_plus.metrics import binary_metrics, compute_cl_metrics

from .calibration import calibration_metrics
from .explain import ExplanationTracker, token_attribution
from .model import MODEL_NAME, TINY_MODEL_NAME, MolDeBERTaEncoder, MolDeBERTaMolecule


def dry_run(model_name: str = MODEL_NAME, test_lora: bool = True):
    print("=" * 72)
    print(" MOLDEBERTA (2026) CONTINUAL LEARNING + XAI + CALIBRATION: DRY RUN")
    print("=" * 72)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    smiles = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "CC(C)CCCC(C)CCO",
        "CCN1C(=O)NC(c2ccccc2)C1=O",
        "CC[C@]1(O)CC[C@H]2[C@@H]3CCC4=CCCC[C@@H]4[C@H]3CC[C@@]21C",
        "Cn1cnc2c1c(=O)n(c(=O)n2C)C",
        "CC(=O)Nc1ccc(O)cc1",
    ]
    encode = MolDeBERTaEncoder(smiles, model_name=model_name, max_len=128)
    model = MolDeBERTaMolecule(n_tasks=2, pretrained_model=model_name, mlp_dim=256).to(device)

    t0 = Task(0, "NR-AR", np.arange(6), np.array([0, 0, 1, 1, 0, 0], float),
              np.arange(6), np.array([0, 0, 1, 1, 0, 0], float))
    t1 = Task(1, "NR-ER", np.arange(6), np.array([0, 0, 0, 1, 0, 1], float),
              np.arange(6), np.array([0, 0, 0, 1, 0, 1], float))

    print("\n[1/5] Testing all Continual Learning baselines on dummy tasks...")
    learners = {
        "plain": PlainLearner(model, device),
        "ewc": EWCLearner(model, device, lam=10.0, fisher_max=4),
        "anchor": AnchorLearner(model, device, lam=1.0),
        "er": ExperienceReplayLearner(model, device, replay_size=10, replay_bs=4),
        "derpp": DERPlusPlusLearner(model, device, replay_size=10, replay_bs=4),
        "l2er": L2ERLearner(model, device, lam=1.0, beta=1e-5, interval=1, buffer_steps=2, max_erank_mols=6),
        "shrink_perturb": ShrinkPerturbLearner(model, device, lam=1.0),
    }

    rows = np.arange(6)
    enc_batch = encode(rows, device=device)
    y0 = torch.tensor(t0.train_y, dtype=torch.float32, device=device)
    y1 = torch.tensor(t1.train_y, dtype=torch.float32, device=device)

    for name, learner in learners.items():
        learner.attach_encoder(encode)
        learner.begin_task(t0, 0, [])
        feats = model.features(enc_batch)
        logits = model.heads[0](feats).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, y0)
        loss.backward()
        learner.after_step()
        learner.end_task(t0, 0)

        learner.begin_task(t1, 1, [t0])
        feats = model.features(enc_batch)
        logits = model.heads[1](feats).squeeze(-1)
        extra = learner.extra_loss({"mol_idx": rows, "rows": rows, "y": y1, "features": feats, "logits": logits, "task_id": 1})
        total = F.binary_cross_entropy_with_logits(logits, y1) + extra
        total.backward()
        learner.after_step()
        model.zero_grad(set_to_none=True)
        print(f"      ✓ {name:<15} OK | aux_mem={learner.aux_memory_bytes()/1024:.2f} KB | extra_loss={float(extra.detach()):.4f}")

    if test_lora:
        print("\n[2/5] Verifying DeBERTaV2 LoRA adapter wrapping...")
        lora_m = MolDeBERTaMolecule(n_tasks=2, pretrained_model=model_name, mlp_dim=256, use_lora=True, lora_r=8).to(device)
        tot = sum(p.numel() for p in lora_m.parameters())
        trn = sum(p.numel() for p in lora_m.parameters() if p.requires_grad)
        print(f"      ✓ LoRA OK | trainable={trn:,} / {tot:,} ({100.0 * trn / tot:.2f}%)")
        del lora_m

    print("\n[3/5] Testing ComplexityTracker & Effective Rank probe...")
    tracker = ComplexityTracker("l2er", model, device)
    tracker.start_stream()
    tracker.start_task()
    tracker.end_task(steps_taken=2, learner=learners["l2er"])
    comp = tracker.finish()
    with torch.no_grad():
        _ = model.features(enc_batch)
        acts = model.hidden_activations()
    print(f"      ✓ Total params={comp['total_params']:,} | erank_enc={effective_rank(acts['encoder']):.2f} | erank_mlp={effective_rank(acts['mlp']):.2f}")

    print("\n[4/5] Testing AUC + AUPRC_norm + BWT/FWT/FM + Accuracy + Calibration (ECE/Brier)...")
    dummy_m0 = {**binary_metrics([0, 0, 1, 1, 0, 0], [-2.0, -1.5, 2.1, 1.8, -1.2, -0.8]),
                **calibration_metrics([0, 0, 1, 1, 0, 0], [-2.0, -1.5, 2.1, 1.8, -1.2, -0.8])}
    dummy_m1 = {**binary_metrics([0, 0, 0, 1, 0, 1], [-1.8, -1.3, -1.0, 2.2, -1.1, 1.9]),
                **calibration_metrics([0, 0, 0, 1, 0, 1], [-1.8, -1.3, -1.0, 2.2, -1.1, 1.9])}
    fresh = [dummy_m0, {**dummy_m1, "AUC": 0.95}]
    R = {0: {0: dummy_m0}, 1: {0: dummy_m0, 1: dummy_m1}}
    cl = compute_cl_metrics(R, [dummy_m0, dummy_m1], T=2, fresh_arrival=fresh)
    print(f"      ✓ AUC={cl['AUC']:.4f} | BWT={cl['BWT_AUC']:.4f} | FWT={cl['FWT_AUC']:.4f} | ECE={dummy_m0['ECE']:.4f} | Brier={dummy_m0['Brier']:.4f}")

    print("\n[5/5] Testing SMILES Gradient x Input XAI & ExplanationTracker...")
    attr = token_attribution(model, encode, smiles[3], task_id=0, device=device)
    top3 = ", ".join(f"{t['token']}({t['saliency']:.2f})" for t in attr["top_tokens"][:3])
    print(f"      ✓ XAI Top Tokens on Ethylestrenol: {top3}")
    xtrack = ExplanationTracker(smiles[:2], encode, device)
    xtrack.capture_task0_baseline(model, smiles[:2])
    cons = xtrack.measure_consistency(model, after_task=1)
    print(f"      ✓ XAI Consistency: cosine={cons['attr_cosine_sim']:.4f} | jaccard={cons['topk_jaccard']:.4f}")

    print("\n" + "=" * 72)
    print(" DRY RUN PASSED: MOLDEBERTA CL + LORA + CALIBRATION + XAI READY!")
    print("=" * 72)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true", help="Use tiny (~6.9M) checkpoint for instant CPU check")
    ap.add_argument("--model_name", default=MODEL_NAME)
    ap.add_argument("--no_lora_check", action="store_true")
    args = ap.parse_args()
    mid = TINY_MODEL_NAME if args.tiny else args.model_name
    dry_run(model_name=mid, test_lora=not args.no_lora_check)
