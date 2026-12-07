"""Evaluation Metrics for Continual Learning on Imbalanced Molecular Assays.

Reports:
  * Headline Metrics (for 7%-17% positive Tox21 benchmarks):
      - AUC          (ROC-AUC)
      - AUPRC_norm   (Normalized Precision-Recall AUC: 0 = random, 1 = perfect)
      - AUPRC        (Raw Average Precision)
  * Continual Learning Metrics (computed over AUC and AUPRC_norm):
      - BWT                (Backward Transfer: mean_{j < T-1} (R[T-1][j] - R[j][j]))
      - FWT                (Forward Transfer: mean_{j >= 1} (arrival[j] - fresh_arrival[j]))
      - Forgetting_Measure (FM: mean_{j < T-1} (max_{i < T-1} R[i][j] - R[T-1][j]))
  * Footnote Metric:
      - Accuracy alongside Majority-Class Baseline (to prevent imbalance distortion)
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def binary_metrics(y_true: np.ndarray, logits: np.ndarray) -> dict:
    """Compute AUC, AUPRC, AUPRC_norm, Accuracy, and Majority Baseline for one task."""
    y = np.asarray(y_true, dtype=float)
    z = np.asarray(logits, dtype=float)
    probs = _sigmoid(z)
    prev = float(y.mean()) if len(y) else float("nan")
    maj_base = max(prev, 1.0 - prev) if len(y) else float("nan")
    both = len(np.unique(y)) == 2

    auc = float(roc_auc_score(y, z)) if both else float("nan")
    auprc = float(average_precision_score(y, z)) if both else float("nan")
    auprc_norm = (auprc - prev) / (1.0 - prev) if both and prev < 1.0 else float("nan")
    acc = float(((probs >= 0.5) == (y == 1)).mean())

    return {
        "AUC": auc,
        "AUPRC": auprc,
        "AUPRC_norm": auprc_norm,
        "Accuracy": acc,
        "Majority_Baseline": maj_base,
        "n": int(len(y)),
        "pos": int(y.sum()),
        "prevalence": prev,
    }


def _cl_for_key(R: dict, arrival: list, T: int, key: str, fresh_arrival: list | None = None) -> dict:
    rows = sorted(R)
    if not rows or rows[-1] != T - 1:
        return {}
    last = R[T - 1]
    diag = [arrival[j][key] for j in range(T)]

    final_avg = float(np.nanmean([last[j][key] for j in range(T) if j in last]))
    bwt = float(np.nanmean([last[j][key] - diag[j] for j in range(T - 1) if j in last])) if T > 1 else float("nan")

    fm_list = []
    for j in range(T - 1):
        hist = [diag[j]] + [R[i][j][key] for i in rows if j < i < T - 1 and j in R[i]]
        if j in last:
            fm_list.append(float(np.nanmax(hist)) - float(last[j][key]))
    fm = float(np.nanmean(fm_list)) if fm_list else float("nan")

    if fresh_arrival is not None and len(fresh_arrival) >= T:
        fwt_curve = [float(arrival[j][key] - fresh_arrival[j][key]) for j in range(T)]
        fwt = float(np.nanmean(fwt_curve[1:])) if T > 1 else float("nan")
    else:
        fwt_curve = [float("nan")] * T
        fwt = float("nan")

    return {
        key: final_avg,
        f"BWT_{key}": bwt,
        f"FWT_{key}": fwt,
        f"FM_{key}": fm,
        f"fwt_curve_{key}": fwt_curve,
    }


def compute_cl_metrics(R: dict, arrival: list, T: int, fresh_arrival: list | None = None) -> dict:
    """Compute complete headline (AUC + AUPRC_norm) and footnote (Accuracy vs majority) metrics."""
    rows = sorted(R)
    if not rows or rows[-1] != T - 1:
        return {}
    last = R[T - 1]

    out = {}
    out.update(_cl_for_key(R, arrival, T, "AUC", fresh_arrival=fresh_arrival))
    out.update(_cl_for_key(R, arrival, T, "AUPRC_norm", fresh_arrival=fresh_arrival))
    out["AUPRC"] = float(np.nanmean([last[j]["AUPRC"] for j in range(T) if j in last]))
    out["Accuracy"] = float(np.nanmean([last[j]["Accuracy"] for j in range(T) if j in last]))
    out["Majority_Baseline"] = float(np.nanmean([last[j]["Majority_Baseline"] for j in range(T) if j in last]))
    return out


def bootstrap_ci(values, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap CI over multi-seed metric values."""
    v = np.asarray([x for x in values if x is not None and not np.isnan(x)], dtype=float)
    if len(v) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.RandomState(seed)
    means = v[rng.randint(0, len(v), (n_boot, len(v)))].mean(1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1.0 - alpha / 2)))


def print_matrix(R: dict, tasks: list, metric_key: str = "AUC"):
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
