# BioT5+ LLM Continual Learning (`biot5_plus`)

Priority LLM framework built around **`QizhiPei/biot5-plus-base`** (ACL 2024, T5 Encoder-Decoder biomolecular LLM) integrating our Continual Learning methods, comprehensive CL baselines, Complexity Profiling, Ablations, and Explainability (XAI).

## Implemented Continual Learning Methods (`method.py`)
1. `plain` — Sequential fine-tuning baseline
2. `ewc` — Elastic Weight Consolidation (Diagonal Fisher Information Matrix)
3. `anchor` — Memory Preservation / LwF ($\mathcal{L}_{\text{preserve}}$ via teacher snapshot)
4. `er` — Reservoir Experience Replay
5. `derpp` — Dark Experience Replay++ (replays labels + dark logits)
6. `l2er_only` — L2 + Effective Rank SVD updates ($\lambda = 0$)
7. `l2er` — Proposed Anchor + L2 + Effective Rank
8. `shrink_perturb` — Weight Shrink & Perturb plasticity baseline

## Metrics & Complexities (`metrics.py`, `complexity.py`)
* **Headline Metrics:** `AUC` (ROC-AUC), `AUPRC_norm`, `AUPRC`
* **CL Metrics (AUC & AUPRC_norm):** `BWT`, `FWT`, `Forgetting_Measure (FM)`
* **Footnote Metric:** `Accuracy` alongside `Majority_Baseline`
* **Complexity Profiler:** Total & trainable parameters, Peak GPU VRAM (MB), wall-clock runtime, auxiliary memory (MB), and theoretical Big-$O$ costs.

## Explainability (`explain.py`)
* Gradient × Input Embedding saliency + Encoder Self-Attention over `<bom>[SELFIES]<eom>` tokens
* RDKit 2D molecular heatmap rendering highlighting high-attribution atoms
* Quantitative Task 0 **Explanation Consistency** (`attr_cosine_sim`, `topk_jaccard`) tracked across subsequent tasks

## Quick Usage (When Ready to Run)
```bash
pip install -r biot5_plus/requirements.txt

# 1. Dry run verification
python -m biot5_plus.dry_run

# 2. Run CL baselines on Tox21 (Full Fine-Tuning)
for m in plain ewc anchor er derpp l2er shrink_perturb; do
  python -m biot5_plus.run --method $m --epochs 3 --batch_size 32
done

# 3. LoRA vs Full Fine-Tuning ablation & Multi-seed CI
python -m biot5_plus.run --method anchor --lora --lora_r 8 --seeds 0 1 2

# 4. Generate diagnostic plots (FWT vs Effective Rank, Complexity, XAI Stability)
python -m biot5_plus.plots
```
