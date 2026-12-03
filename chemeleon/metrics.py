"""Standardized Evaluation Metrics for Continual Learning.

Strictly reports ONLY the 5 required metrics:
  1. Accuracy          (Mean classification accuracy across all tasks after training)
  2. AUC               (Mean ROC-AUC across all tasks after training)
  3. BWT               (Backward Transfer: mean_{j < T-1} (R[T-1][j] - R[j][j]))
  4. FWT               (Forward Transfer: mean_{j >= 1} (arrival[j] - fresh_arrival[j]))
  5. Forgetting Measure (FM: mean_{j < T-1} (max_{i < T-1} R[i][j] - R[T-1][j]))
"""
import numpy as np
from sklearn.metrics import roc_auc_score


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def binary_metrics(y_true: np.ndarray, logits: np.ndarray) -> dict:
    """Compute Accuracy and ROC-AUC for one task."""
    y = np.asarray(y_true, dtype=float)
    z = np.asarray(logits, dtype=float)
    probs = _sigmoid(z)
    both_classes = len(np.unique(y)) == 2

    auc = float(roc_auc_score(y, z)) if both_classes else float("nan")
    acc = float(((probs >= 0.5) == (y == 1)).mean())
    return {
        "Accuracy": acc,
        "AUC": auc,
        "n": int(len(y)),
        "pos": int(y.sum()),
    }


def compute_cl_metrics(R: dict, arrival: list, T: int, fresh_arrival: list | None = None) -> dict:
    """Compute the 5 standardized continual-learning metrics from evaluation matrix R[i][j].

    BWT, FWT, and Forgetting Measure are evaluated on ROC-AUC (the primary threshold-free
    metric for imbalanced Tox21 assays). Accuracy and AUC report final stream averages.
    """
    rows = sorted(R)
    if not rows or rows[-1] != T - 1:
        return {}

    last = R[T - 1]
    accuracy = float(np.nanmean([last[j]["Accuracy"] for j in range(T) if j in last]))
    auc = float(np.nanmean([last[j]["AUC"] for j in range(T) if j in last]))

    diag = [arrival[j]["AUC"] for j in range(T)]
    bwt = float(np.nanmean([last[j]["AUC"] - diag[j] for j in range(T - 1) if j in last])) if T > 1 else float("nan")

    fm_list = []
    for j in range(T - 1):
        hist = [diag[j]] + [R[i][j]["AUC"] for i in rows if j < i < T - 1 and j in R[i]]
        if j in last:
            fm_list.append(float(np.nanmax(hist)) - float(last[j]["AUC"]))
    forgetting_measure = float(np.nanmean(fm_list)) if fm_list else float("nan")

    if fresh_arrival is not None and len(fresh_arrival) >= T:
        fwt_list = [arrival[j]["AUC"] - fresh_arrival[j]["AUC"] for j in range(1, T)]
        fwt = float(np.nanmean(fwt_list)) if fwt_list else float("nan")
    else:
        fwt = float("nan")

    return {
        "Accuracy": accuracy,
        "AUC": auc,
        "BWT": bwt,
        "FWT": fwt,
        "Forgetting_Measure": forgetting_measure,
    }


def print_matrix(R: dict, tasks: list, metric_key: str = "AUC"):
    """Pretty-print the lower-triangular evaluation matrix R[i][j]."""
    names = [t.name for t in tasks]
    w = max(12, max(len(n) for n in names) + 2)
    print(f"\nEvaluation Matrix ({metric_key}): rows = after task i, cols = score on task j")
    print(" " * 14 + "".join(f"{n:>{w}}" for n in names))
    for i in sorted(R):
        cells = "".join(
            f"{R[i][j].get(metric_key, float('nan')):>{w}.4f}" if j in R[i] else f"{'-':>{w}}"
            for j in range(len(names))
        )
        print(f"after task {i:<3}" + cells)
