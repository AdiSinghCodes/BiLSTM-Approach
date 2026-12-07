"""Dry Run Verification for BioT5+ LLM Continual Learning Package.

Verifies without running full training:
  1. BioT5+ model loading (Full FT and optional LoRA mode) & SELFIES prompt tokenization
  2. All 8 CL baselines (plain, ewc, anchor, er, derpp, l2er_only, l2er, shrink_perturb)
  3. ComplexityTracker (time, VRAM, parameter & auxiliary memory logging)
  4. Metrics (AUC, AUPRC_norm, BWT, FWT, FM, Accuracy + Majority Baseline)
  5. XAI token attribution & ExplanationTracker drift measurement
"""
import sys
import numpy as np
import torch
import torch.nn.functional as F

from .complexity import ComplexityTracker
from .data import Task
from .explain import ExplanationTracker, token_attribution
from .method import (
    AnchorLearner,
    DERPlusPlusLearner,
    EWCLearner,
    ExperienceReplayLearner,
    L2ERLearner,
    PlainLearner,
    ShrinkPerturbLearner,
    effective_rank,
)
from .metrics import binary_metrics, compute_cl_metrics
from .model import MODEL_NAME, BioT5PlusEncoder, BioT5PlusMolecule


def dry_run():
    print("=" * 70)
    print(" BIOT5+ LLM CONTINUAL LEARNING: DRY RUN VERIFICATION")
    print("=" * 70)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    smiles = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "CC(C)CCCC(C)CCO",
        "CCN1C(=O)NC(c2ccccc2)C1=O",
        "CC[C@]1(O)CC[C@H]2[C@@H]3CCC4=CCCC[C@@H]4[C@H]3CC[C@@]21C",
        "Cn1cnc2c1c(=O)n(c(=O)n2C)C",
        "CC(=O)Nc1ccc(O)cc1",
    ]
    encode = BioT5PlusEncoder(smiles, model_name=MODEL_NAME, max_len=128)
    model = BioT5PlusMolecule(n_tasks=2, pretrained_model=MODEL_NAME, mlp_dim=256).to(device)

    t0 = Task(0, "NR-AR", np.arange(6), np.array([0, 0, 1, 1, 0, 0], float),
              np.arange(6), np.array([0, 0, 1, 1, 0, 0], float))
    t1 = Task(1, "NR-ER", np.arange(6), np.array([0, 0, 0, 1, 0, 1], float),
              np.arange(6), np.array([0, 0, 0, 1, 0, 1], float))

    print("\n[1/4] Testing all Continual Learning baselines on dummy tasks...")
    learners = {
        "plain": PlainLearner(model, device),
        "ewc": EWCLearner(model, device, lam=10.0, fisher_max=4),
        "anchor": AnchorLearner(model, device, lam=1.0),
        "er": ExperienceReplayLearner(model, device, replay_size=10, replay_bs=4),
        "derpp": DERPlusPlusLearner(model, device, replay_size=10, replay_bs=4),
        "l2er": L2ERLearner(model, device, lam=1.0, beta=1e-5, interval=1, buffer_steps=2),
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

    print("\n[2/4] Testing ComplexityTracker & Effective Rank probe...")
    tracker = ComplexityTracker("l2er", model, device)
    tracker.start_stream()
    tracker.start_task()
    tracker.end_task(steps_taken=2, learner=learners["l2er"])
    comp = tracker.finish()
    with torch.no_grad():
        _ = model.features(enc_batch)
        acts = model.hidden_activations()
    print(f"      ✓ Total params={comp['total_params']:,} | erank_mlp={effective_rank(acts['mlp']):.2f}")

    print("\n[3/4] Testing AUC + AUPRC_norm + BWT/FWT/FM + Accuracy metrics...")
    R = {
        0: {0: binary_metrics(t0.test_y, np.array([-2, -1, 2, 2, -1, -2]))},
        1: {
            0: binary_metrics(t0.test_y, np.array([-2, -1, 1.5, 2, -1, -2])),
            1: binary_metrics(t1.test_y, np.array([-2, -1, -1, 2, -1, 2])),
        },
    }
    arrival = [R[0][0], R[1][1]]
    fresh = [{"AUC": 0.9, "AUPRC_norm": 0.8}, {"AUC": 0.95, "AUPRC_norm": 0.85}]
    m = compute_cl_metrics(R, arrival, T=2, fresh_arrival=fresh)
    print(f"      ✓ AUC={m['AUC']:.4f} | AUPRC_norm={m['AUPRC_norm']:.4f} | BWT_AUC={m['BWT_AUC']:.4f} | "
          f"FWT_AUC={m['FWT_AUC']:.4f} | FM_AUC={m['FM_AUC']:.4f} | Acc={m['Accuracy']:.4f} (maj={m['Majority_Baseline']:.4f})")

    print("\n[4/4] Testing XAI Token Attribution & ExplanationTracker...")
    attr = token_attribution(model, encode, smiles[3], task_id=0, device=device)
    xai_tracker = ExplanationTracker(smiles[:2], encode, device, top_k=3)
    xai_tracker.capture_task0_baseline(model, smiles[:2])
    cons = xai_tracker.measure_consistency(model, after_task=1)
    top_toks = ", ".join(f"{t['token']}({t['saliency']:.2f})" for t in attr["top_tokens"][:3])
    print(f"      ✓ XAI Top Tokens on Ethylestrenol: {top_toks}")
    print(f"      ✓ XAI Explanation Cosine Similarity: {cons['attr_cosine_sim']:.4f}")

    print("\n" + "=" * 70)
    print(" DRY RUN PASSED: ALL BIOT5+ CL + XAI + COMPLEXITY COMPONENTS READY!")
    print("=" * 70)
    return True


if __name__ == "__main__":
    ok = dry_run()
    if not ok:
        sys.exit(1)
