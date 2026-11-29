"""Run this first. Two tasks, synthetic molecules, a minute on a laptop CPU.

If it ends with ALL CHECKS PASSED your environment is fine and the loop, the metrics and the evaluation
matrix all work. If it fails, fix that before touching the method code - debugging a method on top of a
broken environment wastes days.
"""
import sys

import numpy as np
import torch

from common.data import describe, load_table, scaffold_ids, stream_by_assay
from common.engine import Learner, run_stream
from common.metrics import binary_metrics, cl_summary
from common.smiles import SmilesEncoder
from common.utils import pick_device, set_seed


def main():
    print(f"python {sys.version.split()[0]} | torch {torch.__version__} | cuda {torch.cuda.is_available()}")
    set_seed(0)
    device = pick_device("cpu")

    y = np.array([0, 0, 1, 1, 0, 1.0])
    m = binary_metrics(y, np.array([-2.0, -1, 1, 2, -0.5, 0.5]))
    assert abs(m["auc"] - 1.0) < 1e-9, m
    print("metrics ok (perfect ranking -> AUC 1.0)")

    R = {0: {0: {"auc": 0.9}}, 1: {0: {"auc": 0.7}, 1: {"auc": 0.8}}}
    s = cl_summary(R, [{"auc": 0.9}, {"auc": 0.8}], 2, key="auc")
    assert abs(s["BWT_auc"] - (-0.2)) < 1e-9, s
    print("cl_summary ok (0.9 -> 0.7 gives BWT -0.2)")

    df, smi_col, assay_cols = load_table("synthetic", syn_mols=600, syn_tasks=4)
    scaf = scaffold_ids(df[smi_col])
    smiles, tasks = stream_by_assay(df, smi_col, assay_cols, scaf, n_tasks=2, min_pos=10)
    assert len(tasks) >= 2, "no usable tasks were built - check common/data.py"
    tasks = tasks[:2]
    describe(tasks)
    tok = SmilesEncoder(smiles)

    try:
        from aditya.model import BiLSTMMolecule as Net
        model = Net(len(tok.vocab), len(tasks)).to(device)
        learner = Learner(model, device)
    except ImportError:
        from dishita.method import AdapterLearner, attach_effective_weights
        from dishita.model import AdapterModel
        model = attach_effective_weights(AdapterModel(len(tok.vocab), rank=4, max_len=tok.max_len).to(device))
        learner = AdapterLearner(model, device).attach_encoder(tok)

    cfg = {"lr": 1e-3, "weight_decay": 0.0, "epochs": 1, "batch_size": 32, "seed": 0, "verbose": False}
    res = run_stream(learner, tok, tasks, cfg)
    assert np.isfinite(res["ACC_auc"]), res
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
