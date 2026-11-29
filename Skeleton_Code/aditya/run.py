"""Run one configuration of Aditya's experiment.

  python -m aditya.run --method plain                      # baseline, synthetic data, ~1 minute on CPU
  python -m aditya.run --method anchor --lam 1.0
  python -m aditya.run --method l2er   --lam 1.0 --beta 1e-4
  python -m aditya.run --method plain --fresh              # fresh-model reference (needed for FWT)

On real data:

  python -m aditya.run --data tox21.csv --n_tasks 6 --method anchor --epochs 10

Every run writes results/<name>/summary.json with the full evaluation matrix, so two runs are always
comparable. Change the model or the data in only one place at a time.
"""
import argparse
import os

import numpy as np

from common.data import describe, load_table, scaffold_ids, stream_by_assay
from common.engine import Learner, run_fresh_reference, run_stream
from common.metrics import fwt
from common.utils import count_params, pick_device, save_json, set_seed

from .method import AnchorLearner, L2ERLearner, PlainLearner
from .model import BiLSTMMolecule
from .probe import make_probe
from common.smiles import SmilesEncoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="synthetic", help="'synthetic' or a path to a MoleculeNet-style CSV")
    ap.add_argument("--assay", default=None, help="restrict to assays starting with this prefix")
    ap.add_argument("--n_tasks", type=int, default=5)
    ap.add_argument("--method", default="plain", choices=["plain", "anchor", "l2er"])
    ap.add_argument("--lam", type=float, default=1.0, help="anchor / preservation strength")
    ap.add_argument("--beta", type=float, default=1e-4, help="effective-rank step size (l2er)")
    ap.add_argument("--interval", type=int, default=50, help="steps between effective-rank updates (l2er)")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4, help="the L2 half of L2-ER")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--emb_dim", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--hessian", type=int, default=0, help="power iterations for the top Hessian eigenvalue")
    ap.add_argument("--fresh", action="store_true", help="also train a fresh model per task (reference)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    set_seed(args.seed)
    device = pick_device(args.device)
    print(f"[setup] device {device} | method {args.method} | seed {args.seed}")

    df, smi_col, assay_cols = load_table(args.data, max_mols=None, seed=args.seed, syn_tasks=args.n_tasks + 2)
    if args.assay:
        assay_cols = [c for c in assay_cols if c.startswith(args.assay)]
    scaf = scaffold_ids(df[smi_col])
    smiles, tasks = stream_by_assay(df, smi_col, assay_cols, scaf, n_tasks=args.n_tasks, seed=args.seed)
    if len(tasks) < 2:
        raise SystemExit("fewer than 2 usable tasks - loosen min_pos or pick a different file")
    describe(tasks)

    train_smiles = smiles[np.unique(np.concatenate([t.train_idx for t in tasks]))]
    tok = SmilesEncoder(smiles, train_smiles=train_smiles)
    encode = tok

    def make_model():
        return BiLSTMMolecule(len(tok.vocab), len(tasks), emb_dim=args.emb_dim, hidden=args.hidden).to(device)

    def make_learner():
        model = make_model()
        if args.method == "plain":
            return PlainLearner(model, device)
        if args.method == "anchor":
            return AnchorLearner(model, device, lam=args.lam, seed=args.seed).attach_encoder(encode)
        return L2ERLearner(model, device, lam=args.lam, beta=args.beta, interval=args.interval,
                           seed=args.seed).attach_encoder(encode)

    cfg = {"lr": args.lr, "weight_decay": args.weight_decay, "epochs": args.epochs,
           "batch_size": args.batch_size, "seed": args.seed, "method": args.method,
           "lam": args.lam, "beta": args.beta, "data": args.data, "n_tasks": len(tasks)}

    learner = make_learner()
    print(f"[setup] {count_params(learner.model):,} trainable parameters")
    rng = np.random.RandomState(0)
    probe_idx = rng.choice(len(smiles), min(512, len(smiles)), replace=False)
    probe = make_probe(encode, probe_idx, device, n_hessian=args.hessian)

    res = run_stream(learner, encode, tasks, cfg, probe=probe)

    if args.fresh:
        fresh = run_fresh_reference(make_learner, encode, tasks, cfg)
        res["fresh_arrival"] = fresh
        for key in ("auprc_norm", "auc"):
            res[f"FWT_{key}"] = fwt(res["arrival"], fresh, key=key)
            print(f"  FWT_{key:<18} {res[f'FWT_{key}']: .4f}   (negative = losing plasticity)")

    name = args.out or f"{args.method}_seed{args.seed}"
    path = os.path.join("results", name, "summary.json")
    save_json(res, path)
    print(f"\nwritten: {path}")

    ckpt_path = os.path.join("results", name, "checkpoint.pt")
    import torch
    torch.save({
        "state_dict": learner.model.state_dict(),
        "vocab_itos": tok.vocab.itos,
        "vocab_stoi": tok.vocab.stoi,
        "max_len": tok.max_len,
        "tasks": [t.name for t in tasks],
        "config": cfg,
    }, ckpt_path)
    print(f"saved model checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
