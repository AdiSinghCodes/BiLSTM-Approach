"""Uncertainty & Calibration Metrics (ECE and Brier Score) for Continual Learning."""
import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def calibration_metrics(y_true: np.ndarray, logits: np.ndarray, n_bins: int = 10) -> dict:
    """Compute Expected Calibration Error (ECE) and Brier score for binary logits."""
    y = np.asarray(y_true, dtype=float)
    probs = _sigmoid(np.asarray(logits, dtype=float))
    if len(y) == 0:
        return {"ECE": float("nan"), "Brier": float("nan")}

    brier = float(np.mean((probs - y) ** 2))
    conf = np.maximum(probs, 1.0 - probs)
    pred = (probs >= 0.5).astype(float)
    acc = (pred == y).astype(float)

    bins = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf >= lo) & (conf <= hi if hi == 1.0 else conf < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))

    return {"ECE": float(ece), "Brier": brier}
