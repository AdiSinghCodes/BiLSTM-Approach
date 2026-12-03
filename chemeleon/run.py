"""Continual Learning Runner for CheMeleon on Tox21.

Trains CheMeleon sequentially across Tox21 safety assays using our custom Continual Learning
logic (Anchor Loss + Decoupled L2-ER Effective Rank Regularization) and reports strictly
the 5 standardized metrics:
  1. Accuracy
  2. AUC
  3. BWT (Backward Transfer)
  4. FWT (Forward Transfer)
  5. Forgetting Measure

Examples:
  python -m chemeleon.run --method plain
  python -m chemeleon.run --method anchor --lam 1.0
  python -m chemeleon.run --method l2er_only --beta 1e-4
  python -m chemeleon.run --method l2er --lam 1.0 --beta 1e-4
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import load_tox21_stream
from .method import AnchorLearner, L2ERLearner, PlainLearner, dead_unit_fraction, effective_rank
from .metrics import binary_metrics, compute_cl_metrics, print_matrix
from .model import CheMeleonMolecule, MolGraphEncoder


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
def evaluate_task(learner, encode: MolGraphEncoder, task, task_id: int, bs: int = 256) -> dict:
    learner.model.eval()
    logits_list = []
    for b in _batches(len(task.test_idx), bs, shuffle=False, rng=np.random.RandomState(0)):
        mol_idx = task.test_idx[b]
        bmg = encode(mol_idx, device=learner.device)
        logits_list.append(learner.logits(bmg, task_id).float().cpu().numpy())
    learner.model.train()
    return binary_metrics(task.test_y, np.concatenate(logits_list))


@torch.no_grad()
def probe_representations(learner, encode: MolGraphEncoder, probe_idx: np.ndarray, bs: int = 256) -> dict:
    """Measure representation Effective Rank & Dead Unit Fraction on fixed probe molecules."""
    learner.model.eval()
    graph_acts, mlp_acts = [], []
    for i in range(0, len(probe_idx), bs):
        bmg = encode(probe_idx[i:i + bs], device=learner.device)
        _ = learner.model.features(bmg)
        acts = learner.model.hidden_activations()
        graph_acts.append(acts["graph"].cpu())
        mlp_acts.append(acts["mlp"].cpu())
    learner.model.train()
    H_graph = torch.cat(graph_acts, dim=0)
    H_mlp = torch.cat(mlp_acts, dim=0)
    return {
        "erank_graph": effective_rank(H_graph),
        "dead_graph": dead_unit_fraction(H_graph),
        "erank_mlp": effective_rank(H_mlp),
        "dead_mlp": dead_unit_fraction(H_mlp),
    }


def train_task(learner, encode: MolGraphEncoder, task, task_id: int, tasks_so_far: list, cfg: dict) -> int:
    """Train on one sequential molecular task using custom loss & L2-ER hooks."""
    params = learner.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    rng = np.random.RandomState(cfg["seed"] + task_id)
    learner.begin_task(task, task_id, tasks_so_far)

    y_all = torch.tensor(task.train_y, dtype=torch.float32, device=learner.device)
    n_pos = max(float(task.train_y.sum()), 1.0)
    pos_w = torch.tensor((len(task.train_y) - n_pos) / n_pos, device=learner.device)

    steps = 0
    for ep in range(cfg["epochs"]):
        losses = []
        for b in _batches(len(task.train_idx), cfg["batch_size"], shuffle=True, rng=rng):
            mol_idx = task.train_idx[b]
            bmg = encode(mol_idx, device=learner.device)
            y = y_all[b]

            features = learner.model.features(bmg)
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

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.get("clip", 5.0))
            opt.step()
            learner.after_step()

            losses.append(float(loss.detach()))
            steps += 1
        print(f"    epoch {ep + 1}/{cfg['epochs']}  loss {np.mean(losses):.4f}")

    learner.end_task(task, task_id)
    return steps


def run_fresh_reference(make_learner, encode: MolGraphEncoder, tasks: list, cfg: dict) -> list:
    """Train an independent fresh CheMeleon model per task to compute FWT (Forward Transfer)."""
    arrivals = []
    for i, task in enumerate(tasks):
        print(f"\n[fresh {i}] {task.name}")
        learner = make_learner()
        train_task(learner, encode, task, i, [], cfg)
        res = evaluate_task(learner, encode, task, i, cfg.get("eval_bs", 256))
        arrivals.append(res)
        print(f"    fresh model -> Accuracy: {res['Accuracy']:.4f} | AUC: {res['AUC']:.4f}")
    return arrivals


def main():
    ap = argparse.ArgumentParser(description="CheMeleon Continual Learning on Tox21")
    ap.add_argument("--data", default=None, help="Path to tox21.csv (auto-detected if omitted)")
    ap.add_argument("--ckpt", default=None, help="Path to chemeleon_mp.pt (auto-downloaded if omitted)")
    ap.add_argument("--n_tasks", type=int, default=5)
    ap.add_argument("--method", default="l2er", choices=["plain", "anchor", "l2er_only", "l2er"])
    ap.add_argument("--lam", type=float, default=1.0, help="Anchor preservation strength")
    ap.add_argument("--beta", type=float, default=1e-4, help="Effective-rank step size (l2er)")
    ap.add_argument("--interval", type=int, default=50, help="Steps between L2-ER updates")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4, help="Learning rate for CheMeleon fine-tuning")
    ap.add_argument("--weight_decay", type=float, default=1e-4, help="L2 weight decay (AdamW)")
    ap.add_argument("--mlp_dim", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no_fresh", action="store_true", help="Skip fresh-model reference run (FWT becomes NaN)")
    ap.add_argument("--out", default=None, help="Output folder name inside chemeleon/results/")
    args = ap.parse_args()

    set_seed(args.seed)
    device = pick_device(args.device)
    print(f"[Setup] CheMeleon | device={device} | method={args.method} | seed={args.seed}")

    smiles, tasks = load_tox21_stream(args.data, n_tasks=args.n_tasks, seed=args.seed)
    encode = MolGraphEncoder(smiles)

    def make_model():
        return CheMeleonMolecule(n_tasks=len(tasks), mlp_dim=args.mlp_dim, ckpt_path=args.ckpt).to(device)

    def make_learner():
        model = make_model()
        if args.method == "plain":
            return PlainLearner(model, device).attach_encoder(encode)
        if args.method == "anchor":
            return AnchorLearner(model, device, lam=args.lam, seed=args.seed).attach_encoder(encode)
        lam_val = 0.0 if args.method == "l2er_only" else args.lam
        return L2ERLearner(
            model, device, lam=lam_val, beta=args.beta, interval=args.interval, seed=args.seed
        ).attach_encoder(encode)

    cfg = {
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "method": args.method,
        "lam": 0.0 if args.method == "l2er_only" else args.lam,
        "beta": args.beta if args.method in ("l2er", "l2er_only") else 0.0,
        "n_tasks": len(tasks),
        "mlp_dim": args.mlp_dim,
    }

    learner = make_learner()
    n_params = sum(p.numel() for p in learner.trainable_parameters())
    print(f"[Setup] {n_params:,} trainable parameters (CheMeleon D-MPNN + MLP + {len(tasks)} heads)")

    rng_probe = np.random.RandomState(0)
    probe_idx = rng_probe.choice(len(smiles), min(512, len(smiles)), replace=False)

    # Sequential Stream Training
    R, arrival, probes = {}, [], []
    t0 = time.time()
    T = len(tasks)
    for i, task in enumerate(tasks):
        print(f"\n[Task {i}/{T - 1}] {task.name} ({len(task.train_idx)} train, {int(task.train_y.sum())} positive)")
        train_task(learner, encode, task, i, tasks[:i], cfg)

        row = {}
        for j in range(i + 1):
            row[j] = evaluate_task(learner, encode, tasks[j], j)
        R[i] = row
        arrival.append(row[i])

        p = probe_representations(learner, encode, probe_idx)
        p["after_task"] = i
        probes.append(p)
        print(f"    just learnt: Accuracy {row[i]['Accuracy']:.4f} | AUC {row[i]['AUC']:.4f}")
        print(f"    probe: erank_graph={p['erank_graph']:.2f}, erank_mlp={p['erank_mlp']:.2f}, dead_mlp={p['dead_mlp']:.4f}")

    fresh_arrival = None
    if not args.no_fresh:
        fresh_arrival = run_fresh_reference(make_learner, encode, tasks, cfg)

    metrics = compute_cl_metrics(R, arrival, T, fresh_arrival=fresh_arrival)
    print_matrix(R, tasks, metric_key="AUC")
    print_matrix(R, tasks, metric_key="Accuracy")

    print("\n================ FINAL CONTINUAL LEARNING METRICS ================")
    for k in ("Accuracy", "AUC", "BWT", "FWT", "Forgetting_Measure"):
        print(f"  {k:<20} {metrics[k]: .4f}")
    print("==================================================================")

    out_name = args.out or f"chemeleon_{args.method}_seed{args.seed}"
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(script_dir, "results", out_name)
    os.makedirs(out_dir, exist_ok=True)

    summary = {
        "config": cfg,
        "tasks": [t.name for t in tasks],
        "metrics": metrics,
        "R": {str(i): {str(j): R[i][j] for j in R[i]} for i in R},
        "arrival": arrival,
        "fresh_arrival": fresh_arrival,
        "probes": probes,
        "minutes": (time.time() - t0) / 60.0,
    }
    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    ckpt_path = os.path.join(out_dir, "checkpoint.pt")
    torch.save({
        "state_dict": learner.model.state_dict(),
        "tasks": [t.name for t in tasks],
        "config": cfg,
        "metrics": metrics,
    }, ckpt_path)

    print(f"\nWritten summary:    {summary_path}")
    print(f"Saved checkpoint:   {ckpt_path}")


if __name__ == "__main__":
    main()
