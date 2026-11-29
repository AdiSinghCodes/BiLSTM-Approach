"""Per-task scores and the continual-learning summaries the lab reports.

binary_metrics(y, logits) -> AUC, AUPRC, normalised AUPRC, accuracy, balanced accuracy.
    AUPRC is the one to watch on an imbalanced assay like HIV (~3.5% positives); plain accuracy is
    meaningless there, a model answering "inactive" every time already scores 96.5%.
    auprc_norm = (AUPRC - positive rate) / (1 - positive rate): 0 = random, 1 = perfect. It is comparable
    across tasks with different positive rates, plain AUPRC is not.

cl_summary(R, arrival, T) from the evaluation matrix R[i][j] = score on task j after training task i:

    ACC = mean_j R[T-1][j]                              final average over all tasks
    AAA = mean_i mean_{j<=i} R[i][j]                    average anytime accuracy (the whole run, not just the end)
    BWT = mean_{j<T-1} (R[T-1][j] - R[j][j])            backward transfer; negative = forgetting
    FM  = mean_{j<T-1} (max_{i<T-1} R[i][j] - R[T-1][j])  forgetting measure, from each task's best point

R[j][j] ("arrival") is the score right after learning task j. FWT needs a separate reference run: train a
fresh model on task j alone (see engine.run_fresh_reference) and compare arrivals.
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def binary_metrics(y, logits):
    y = np.asarray(y, float)
    z = np.asarray(logits, float)
    p = _sigmoid(z)
    prev = float(y.mean()) if len(y) else float("nan")
    both = len(np.unique(y)) == 2
    out = {"n": int(len(y)), "pos": int(y.sum()), "prevalence": prev}
    out["auc"] = float(roc_auc_score(y, z)) if both else float("nan")
    ap = float(average_precision_score(y, z)) if both else float("nan")
    out["auprc"] = ap
    out["auprc_norm"] = (ap - prev) / (1 - prev) if both and prev < 1 else float("nan")
    pred = p >= 0.5
    out["acc"] = float((pred == (y == 1)).mean())
    tpr = float(pred[y == 1].mean()) if (y == 1).any() else float("nan")
    tnr = float((~pred[y == 0]).mean()) if (y == 0).any() else float("nan")
    out["bacc"] = 0.5 * (tpr + tnr)
    return out


def cl_summary(R, arrival, T, key="auprc_norm"):
    """R: {i: {j: metrics dict}}; arrival: list of T metrics dicts (score right after each task)."""
    val = lambda d: d.get(key, np.nan) if isinstance(d, dict) else d
    rows = sorted(R)
    if not rows or rows[-1] != T - 1:
        return {}
    last = R[T - 1]
    diag = [val(arrival[j]) for j in range(T)]
    acc = np.nanmean([val(last[j]) for j in range(T) if j in last])
    aaa = np.nanmean([np.nanmean([val(R[i][j]) for j in R[i]]) for i in rows])
    bwt = np.nanmean([val(last[j]) - diag[j] for j in range(T - 1) if j in last]) if T > 1 else np.nan
    fm = []
    for j in range(T - 1):
        hist = [diag[j]] + [val(R[i][j]) for i in rows if j < i < T - 1 and j in R[i]]
        if j in last:
            fm.append(np.nanmax(hist) - val(last[j]))
    return {f"ACC_{key}": float(acc), f"AAA_{key}": float(aaa), f"BWT_{key}": float(bwt),
            f"FM_{key}": float(np.nanmean(fm)) if fm else float("nan"),
            f"arrival_{key}": float(np.nanmean(diag))}


def fwt(arrival, fresh_arrival, key="auprc_norm"):
    """Forward transfer: how much better the continual model is on a NEW task than a model trained only on it.
    Negative = the stream is hurting the model's ability to pick up new tasks, i.e. loss of plasticity."""
    n = min(len(arrival), len(fresh_arrival))
    d = [arrival[j][key] - fresh_arrival[j][key] for j in range(1, n)]
    return float(np.nanmean(d)) if d else float("nan")


def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=0):
    """95% percentile bootstrap CI of a mean. Report this, not a bare mean of 3 seeds."""
    v = np.asarray([x for x in values if x is not None and not np.isnan(x)], float)
    if len(v) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.RandomState(seed)
    means = v[rng.randint(0, len(v), (n_boot, len(v)))].mean(1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def print_matrix(R, tasks, key="auprc_norm"):
    names = [t.name for t in tasks]
    w = max(10, max(len(n) for n in names) + 1)
    print("\nevaluation matrix (" + key + "): rows = after training task i, cols = score on task j")
    print(" " * 14 + "".join(f"{n:>{w}}" for n in names))
    for i in sorted(R):
        cells = "".join(f"{R[i][j].get(key, float('nan')):>{w}.3f}" if j in R[i] else f"{'-':>{w}}"
                        for j in range(len(names)))
        print(f"after task {i:<3}" + cells)
