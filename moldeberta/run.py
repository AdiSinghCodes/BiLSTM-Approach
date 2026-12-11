"""Main Continual Learning Experiment Runner for MolDeBERTa (2026) on Tox21.

Supports:
  * All 8 CL baselines: plain, ewc, anchor, er, derpp, l2er_only, l2er, shrink_perturb
  * Full Fine-Tuning vs. LoRA (--lora) parameter-efficiency ablation
  * Uncertainty & Calibration metrics (ECE and Brier score) alongside AUC/AUPRC_norm/BWT/FWT/FM
  * Complexity profiling (time, peak VRAM, trainable params, auxiliary bytes)
  * XAI SMILES attribution stability tracking across tasks
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from biot5_plus.complexity import ComplexityTracker
from biot5_plus.data import load_tox21_stream
from biot5_plus.method import (
    AnchorLearner,
    DERPlusPlusLearner,
    EWCLearner,
    ExperienceReplayLearner,
    L2ERLearner,
    PlainLearner,
    ShrinkPerturbLearner,
    dead_unit_fraction,
    effective_rank,
)
from biot5_plus.metrics import binary_metrics, bootstrap_ci, compute_cl_metrics, print_matrix

from .calibration import calibration_metrics
from .explain import ExplanationTracker, save_molecule_heatmap, token_attribution
from .model import MODEL_NAME, TINY_MODEL_NAME, MolDeBERTaEncoder, MolDeBERTaMolecule


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(choice: str = "auto") -> torch.device:
    if choice != "auto":
        return torch.device(choice)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _batches(n: int, bs: int, shuffle: bool, rng: np.random.RandomState):
    order = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        yield order[i:i + bs]


@torch.no_grad()
def evaluate_task(learner, encode: MolDeBERTaEncoder, task, task_id: int, bs: int = 128) -> dict:
    learner.model.eval()
    logits_list = []
    for b in _batches(len(task.test_idx), bs, shuffle=False, rng=np.random.RandomState(0)):
        enc = encode(task.test_idx[b], device=learner.device)
        logits_list.append(learner.logits(enc, task_id).float().cpu().numpy())
    learner.model.train()
    logits = np.concatenate(logits_list)
    out = binary_metrics(task.test_y, logits)
    out.update(calibration_metrics(task.test_y, logits))
    return out


@torch.no_grad()
def probe_representations(learner, encode: MolDeBERTaEncoder, probe_idx: np.ndarray, bs: int = 128) -> dict:
    learner.model.eval()
    enc_acts, mlp_acts = [], []
    for i in range(0, len(probe_idx), bs):
        enc = encode(probe_idx[i:i + bs], device=learner.device)
        _ = learner.model.features(enc)
        acts = learner.model.hidden_activations()
        enc_acts.append(acts["encoder"].cpu())
        mlp_acts.append(acts["mlp"].cpu())
    learner.model.train()
    H_enc = torch.cat(enc_acts, dim=0)
    H_mlp = torch.cat(mlp_acts, dim=0)
    return {
        "erank_encoder": effective_rank(H_enc),
        "dead_encoder": dead_unit_fraction(H_enc),
        "erank_mlp": effective_rank(H_mlp),
        "dead_mlp": dead_unit_fraction(H_mlp),
    }


def train_task(learner, encode: MolDeBERTaEncoder, task, task_id: int, tasks_so_far: list, cfg: dict) -> int:
    params = learner.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    rng = np.random.RandomState(cfg["seed"] + task_id)
    learner.begin_task(task, task_id, tasks_so_far)

    y_all = torch.tensor(task.train_y, dtype=torch.float32, device=learner.device)
    n_pos = max(float(task.train_y.sum()), 1.0)
    pos_w = torch.tensor((len(task.train_y) - n_pos) / n_pos, device=learner.device)

    use_amp = bool(cfg.get("amp", False) and learner.device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    steps = 0
    for ep in range(cfg["epochs"]):
        losses = []
        for b in _batches(len(task.train_idx), cfg["batch_size"], shuffle=True, rng=rng):
            mol_idx = task.train_idx[b]
            enc = encode(mol_idx, device=learner.device)
            y = y_all[b]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                features = learner.model.features(enc)
                logits = learner.model.heads[task_id](features).squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_w)
                batch = {
                    "mol_idx": mol_idx,
                    "rows": b,
                    "y": y,
                    "features": features,
                    "logits": logits,
                    "task_id": task_id,
                }
                loss = loss + learner.extra_loss(batch)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, cfg.get("clip", 5.0))
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, cfg.get("clip", 5.0))
                opt.step()

            learner.after_step()
            losses.append(float(loss.detach()))
            steps += 1
        print(f"    epoch {ep + 1}/{cfg['epochs']}  loss {np.mean(losses):.4f}")

    learner.end_task(task, task_id)
    return steps


def run_fresh_reference(make_learner, encode: MolDeBERTaEncoder, tasks: list, cfg: dict) -> list:
    arrivals = []
    for i, task in enumerate(tasks):
        print(f"\n[fresh {i}] {task.name}")
        learner = make_learner()
        train_task(learner, encode, task, i, [], cfg)
        res = evaluate_task(learner, encode, task, i, cfg.get("eval_bs", 128))
        arrivals.append(res)
        print(f"    fresh model -> AUC: {res['AUC']:.4f} | AUPRC_norm: {res['AUPRC_norm']:.4f} | ECE: {res['ECE']:.4f}")
        del learner
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return arrivals


def build_learner(method: str, model, device, encode, args, seed: int):
    if method == "plain":
        return PlainLearner(model, device).attach_encoder(encode)
    if method == "ewc":
        return EWCLearner(model, device, lam=args.ewc_lam, seed=seed).attach_encoder(encode)
    if method == "anchor":
        return AnchorLearner(model, device, lam=args.lam, seed=seed).attach_encoder(encode)
    if method == "er":
        return ExperienceReplayLearner(
            model, device, replay_size=args.replay_size, replay_bs=args.replay_bs, lam=args.lam, seed=seed
        ).attach_encoder(encode)
    if method == "derpp":
        return DERPlusPlusLearner(
            model, device, replay_size=args.replay_size, replay_bs=args.replay_bs,
            lam=args.lam, alpha_logit=args.der_alpha, seed=seed
        ).attach_encoder(encode)
    if method == "shrink_perturb":
        return ShrinkPerturbLearner(
            model, device, lam=args.lam, shrink_alpha=args.shrink_alpha, noise_sigma=args.noise_sigma, seed=seed
        ).attach_encoder(encode)
    lam_val = 0.0 if method == "l2er_only" else args.lam
    return L2ERLearner(
        model, device, lam=lam_val, beta=args.beta, interval=args.interval,
        max_erank_mols=args.max_erank_mols, seed=seed
    ).attach_encoder(encode)


def run_single_seed(args, seed: int, smiles: np.ndarray, tasks: list, encode: MolDeBERTaEncoder,
                    model_name: str, device: torch.device):
    set_seed(seed)
    T = len(tasks)
    mode_tag = f"lora_r{args.lora_r}" if args.lora else "full"
    scale_tag = "tiny" if "tiny" in model_name.lower() else ("small" if "small" in model_name.lower() else "base")

    out_name = args.out or f"moldeberta_{scale_tag}_{mode_tag}_{args.method}_seed{seed}"
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(script_dir, "results", out_name)
    summary_path = os.path.join(out_dir, "summary.json")

    if args.skip_existing and os.path.isfile(summary_path):
        print(f"[Skip] Existing summary found at {summary_path}")
        with open(summary_path, "r") as f:
            return json.load(f)

    def make_model():
        return MolDeBERTaMolecule(
            n_tasks=T,
            pretrained_model=model_name,
            mlp_dim=args.mlp_dim,
            use_lora=args.lora,
            lora_r=args.lora_r,
        ).to(device)

    def make_learner():
        return build_learner(args.method, make_model(), device, encode, args, seed)

    default_lr = 2e-4 if args.lora else 3e-5
    lr_val = args.lr if args.lr is not None else default_lr

    cfg = {
        "model_name": model_name,
        "fine_tuning": mode_tag,
        "stream": args.stream,
        "method": args.method,
        "lr": lr_val,
        "weight_decay": args.weight_decay,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lam": 0.0 if args.method == "l2er_only" else args.lam,
        "beta": args.beta if args.method in ("l2er", "l2er_only") else 0.0,
        "ewc_lam": args.ewc_lam if args.method == "ewc" else 0.0,
        "replay_size": args.replay_size if args.method in ("er", "derpp") else 0,
        "seed": seed,
        "n_tasks": T,
        "mlp_dim": args.mlp_dim,
        "amp": bool(args.amp),
    }

    learner = make_learner()
    tracker = ComplexityTracker(args.method, learner.model, device)
    print(f"\n[Setup] MolDeBERTa ({scale_tag}, {mode_tag}) | method={args.method} | seed={seed} | "
          f"trainable={tracker.trainable_params:,} / {tracker.total_params:,} ({100.0 * tracker.trainable_params / tracker.total_params:.1f}%)")

    rng_probe = np.random.RandomState(0)
    probe_idx = rng_probe.choice(len(smiles), min(256, len(smiles)), replace=False)

    xai_tracker, xai_smiles = None, []
    if not args.no_explain:
        pos0 = tasks[0].test_idx[tasks[0].test_y == 1][:4]
        neg0 = tasks[0].test_idx[tasks[0].test_y == 0][:4]
        xai_smiles = [str(smiles[int(idx)]) for idx in np.concatenate([pos0, neg0])]
        xai_tracker = ExplanationTracker(xai_smiles, encode, device, top_k=5)

    R, arrival, probes, xai_stability = {}, [], [], []
    tracker.start_stream()

    for i, task in enumerate(tasks):
        print(f"\n[Task {i}/{T - 1}] {task.name} ({len(task.train_idx)} train, {int(task.train_y.sum())} positive)")
        tracker.start_task()
        steps = train_task(learner, encode, task, i, tasks[:i], cfg)
        tracker.end_task(steps, learner=learner)

        row = {}
        for j in range(i + 1):
            row[j] = evaluate_task(learner, encode, tasks[j], j)
        R[i] = row
        arrival.append(row[i])

        p = probe_representations(learner, encode, probe_idx)
        p["after_task"] = i
        probes.append(p)
        print(f"    just learnt: AUC {row[i]['AUC']:.4f} | AUPRC_norm {row[i]['AUPRC_norm']:.4f} "
              f"| Acc {row[i]['Accuracy']:.4f} (maj {row[i]['Majority_Baseline']:.4f}) | ECE {row[i]['ECE']:.4f}")
        print(f"    probe: erank_enc={p['erank_encoder']:.2f}, erank_mlp={p['erank_mlp']:.2f}, dead_mlp={p['dead_mlp']:.4f}")

        if xai_tracker is not None:
            if i == 0:
                xai_tracker.capture_task0_baseline(learner.model, xai_tracker.smiles_list)
            cons = xai_tracker.measure_consistency(learner.model, after_task=i)
            xai_stability.append(cons)
            print(f"    xai consistency (Task 0): cosine={cons['attr_cosine_sim']:.3f}, top5_overlap={cons['topk_jaccard']:.3f}")

    complexity = tracker.finish()

    fresh_arrival = None
    if args.fresh_from:
        ref_path = args.fresh_from
        if not os.path.isfile(ref_path):
            ref_path = os.path.join(script_dir, "results", args.fresh_from, "summary.json")
        if os.path.isfile(ref_path):
            with open(ref_path, "r") as rf:
                fresh_arrival = json.load(rf).get("fresh_arrival")
            print(f"[Fresh Reference] Loaded fresh_arrival from {ref_path}")
        else:
            print(f"[Warning] --fresh_from path not found ({args.fresh_from}); FWT will be NaN.")
    elif not args.no_fresh:
        fresh_arrival = run_fresh_reference(make_learner, encode, tasks, cfg)

    metrics = compute_cl_metrics(R, arrival, T, fresh_arrival=fresh_arrival)
    last_row = R[T - 1]
    metrics["ECE"] = float(np.nanmean([last_row[j]["ECE"] for j in range(T) if j in last_row]))
    metrics["Brier"] = float(np.nanmean([last_row[j]["Brier"] for j in range(T) if j in last_row]))

    print_matrix(R, tasks, metric_key="AUC")
    print_matrix(R, tasks, metric_key="AUPRC_norm")

    print("\n================ FINAL MOLDEBERTA CONTINUAL LEARNING SUMMARY ================")
    for k in ("AUC", "AUPRC_norm", "AUPRC", "BWT_AUC", "FWT_AUC", "FM_AUC",
              "BWT_AUPRC_norm", "FWT_AUPRC_norm", "FM_AUPRC_norm", "ECE", "Brier"):
        print(f"  {k:<22} {metrics[k]: .4f}")
    print(f"  Accuracy (footnote)    {metrics['Accuracy']: .4f}  (Majority baseline: {metrics['Majority_Baseline']:.4f})")
    print(f"  Complexity             {complexity['total_time_min']:.2f} min | Peak VRAM: {complexity['peak_vram_mb']:.1f} MB | "
          f"Aux CL Mem: {complexity['aux_cl_memory_mb']:.2f} MB")
    print("=============================================================================")

    os.makedirs(out_dir, exist_ok=True)
    if not args.no_explain and len(xai_smiles) > 0:
        attr = token_attribution(learner.model, encode, xai_smiles[0], task_id=0, device=device)
        save_molecule_heatmap(
            xai_smiles[0],
            attr["chem_tokens"],
            attr["saliency_vector"],
            os.path.join(out_dir, "xai_task0_sample.png"),
            title=f"{args.method} | {tasks[0].name} P(toxic)={attr['probability']:.2f}",
        )

    summary = {
        "config": cfg,
        "tasks": [t.name for t in tasks],
        "metrics": metrics,
        "complexity": complexity,
        "R": {str(i): {str(j): R[i][j] for j in R[i]} for i in R},
        "arrival": arrival,
        "fresh_arrival": fresh_arrival,
        "probes": probes,
        "xai_stability": xai_stability,
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    ckpt_path = os.path.join(out_dir, "checkpoint.pt")
    torch.save({
        "state_dict": learner.model.state_dict(),
        "tasks": [t.name for t in tasks],
        "config": cfg,
        "metrics": metrics,
    }, ckpt_path)
    print(f"Saved summary:    {summary_path}")
    print(f"Saved checkpoint: {ckpt_path}")
    return summary


def main():
    ap = argparse.ArgumentParser(description="MolDeBERTa (2026) Continual Learning Runner")
    ap.add_argument("--data", default=None, help="Path to tox21.csv")
    ap.add_argument("--tiny", action="store_true", help="Use tiny (~6.9M) variant instead of base")
    ap.add_argument("--model_name", default=MODEL_NAME)
    ap.add_argument("--stream", default="assay", choices=["assay", "scaffold"])
    ap.add_argument("--n_tasks", type=int, default=5)
    ap.add_argument("--method", default="l2er",
                    choices=["plain", "ewc", "anchor", "er", "derpp", "l2er_only", "l2er", "shrink_perturb"])
    ap.add_argument("--lora", action="store_true", help="Enable LoRA adapter fine-tuning")
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--ewc_lam", type=float, default=100.0)
    ap.add_argument("--beta", type=float, default=1e-5)
    ap.add_argument("--interval", type=int, default=50)
    ap.add_argument("--max_erank_mols", type=int, default=32)
    ap.add_argument("--replay_size", type=int, default=500)
    ap.add_argument("--replay_bs", type=int, default=32)
    ap.add_argument("--der_alpha", type=float, default=0.5)
    ap.add_argument("--shrink_alpha", type=float, default=0.85)
    ap.add_argument("--noise_sigma", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--mlp_dim", type=int, default=256)
    ap.add_argument("--max_len", type=int, default=160)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--fresh_from", default=None)
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--no_fresh", action="store_true")
    ap.add_argument("--no_explain", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model_name = TINY_MODEL_NAME if args.tiny else args.model_name
    device = pick_device(args.device)
    print(f"[Setup] Priority 2026 Model: {model_name} | device={device}")

    smiles, tasks = load_tox21_stream(args.data, stream_mode=args.stream, n_tasks=args.n_tasks, seed=args.seeds[0])
    encode = MolDeBERTaEncoder(smiles, model_name=model_name, max_len=args.max_len)

    seed_summaries = [run_single_seed(args, s, smiles, tasks, encode, model_name, device) for s in args.seeds]

    if len(seed_summaries) > 1:
        print("\n================ MULTI-SEED AGGREGATE (95% BOOTSTRAP CI) ================")
        for k in ("AUC", "AUPRC_norm", "BWT_AUC", "FWT_AUC", "FM_AUC", "ECE", "Brier"):
            vals = [s["metrics"][k] for s in seed_summaries]
            lo, hi = bootstrap_ci(vals)
            print(f"  {k:<16} mean={np.mean(vals):.4f}  std={np.std(vals):.4f}  95% CI=[{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    main()
