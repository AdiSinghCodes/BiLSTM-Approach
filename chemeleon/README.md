# CheMeleon Continual Learning (`Anchor + L2-ER`)

This folder integrates **CheMeleon** (MIT & BASF, June 2025 — Directed Message-Passing Neural Network pre-trained on 1M PubChem molecules predicting 1,613 Mordred descriptors) directly into our custom Continual Learning framework.

## Architecture & Logic Separation
* **Borrowed Foundation Encoder (`model.py`)**: Uses strictly CheMeleon's `BondMessagePassing` (2048-dim) + `MeanAggregation`, stripping away Chemprop's built-in Lightning trainer and default losses.
* **Custom Continual Learning Logic (`method.py`)**:
  * `PlainLearner`: Sequential baseline.
  * `AnchorLearner`: Snapshot teacher preservation loss (`L_preserve`) preventing catastrophic forgetting.
  * `L2ERLearner`: Adds L2 weight decay (`AdamW`) + decoupled Effective Rank maximization (`effective_rank_torch` via SVD entropy on buffered representations, step size `beta`) on shared encoder parameters.
* **Standardized Metrics (`metrics.py`)**: Reports **only** the 5 chosen metrics:
  1. `Accuracy`
  2. `AUC` (ROC-AUC)
  3. `BWT` (Backward Transfer)
  4. `FWT` (Forward Transfer via fresh per-task CheMeleon reference)
  5. `Forgetting_Measure`

## Installation
```bash
pip install -r chemeleon/requirements.txt
```

## Planned Commands (Ready When You Decide to Run)
```bash
# 1. Plain baseline
python -m chemeleon.run --method plain

# 2. Anchor only (Stability)
python -m chemeleon.run --method anchor --lam 1.0

# 3. L2-ER only (Plasticity)
python -m chemeleon.run --method l2er_only --beta 1e-4

# 4. Proposed: Anchor + L2-ER
python -m chemeleon.run --method l2er --lam 1.0 --beta 1e-4
```
