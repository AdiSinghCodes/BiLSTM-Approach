# MolDeBERTa (2026) Continual Learning, Explainability & Calibration Report

**Model:** `SaeedLab/MolDeBERTa-base-123M-contrastive_mtr` (`DebertaV2Model`, 88.4M params, bioRxiv Feb 2026)  
**Benchmark:** Tox21 Sequential 5-Assay Stream (`NR-AR` → `NR-AR-LBD` → `NR-AhR` → `NR-Aromatase` → `NR-ER`, Seed 0)  
**Experiments Completed:** **11 total runs** (8 Full Fine-Tuning baselines/ablations + 3 Parameter-Efficient LoRA `r=8` runs)

---

## 1. Key Findings Summary (For Presentation)

1. **Exemplar-Free LoRA Beats Full Replay (`DER++`) on `AUPRC_norm`, `BWT`, & `VRAM`:**
   - **`Anchor (LoRA)`** trains only **`0.56%`** of parameters (`4,122 MB` VRAM vs `7,580 MB` Full `DER++`), stores **zero past molecules (`0.06 MB` aux memory)**, and achieves the **highest `AUPRC_norm` (`0.4619` vs `0.4448` Full DER++)**, **best `BWT` stability (`-0.0107` AUC / `+0.0015` AUPRC_norm)**, and **`0.8211` AUC**.
2. **Highest Plasticity & Highest XAI Consistency (`Anchor + L2-ER (LoRA)`):**
   - **`Anchor + L2-ER (LoRA)`** records the **highest Forward Transfer (`FWT_AUC = +0.0089`, `FWT_AUPRC_norm = +0.0463`)** across all 11 MolDeBERTa runs and the **highest Task-0 XAI Attribution Stability (`0.744` cosine similarity)**, while matching `DER++` on `BWT_AUC` (`-0.0217`).
3. **Why LoRA Helps Continual Learning in Foundation Models:**
   - Full fine-tuning degrades DeBERTaV2's Effective Rank (`erank_encoder: 101.47 → 39.52–55.60`), causing forgetting (`BWT = -0.0931` Plain, `-0.0974` ER). LoRA keeps the pretrained backbone rank high (`77.93–85.58`), preventing feature collapse and explanation drift.

---

## 2. Full Benchmark Results (All 11 MolDeBERTa Runs)

| Mode | Method | AUC ↑ | AUPRC_norm ↑ | BWT (AUC) ↑ | FWT (AUC) ↑ | FM (AUC) ↓ | ECE ↓ | Brier ↓ | Acc *(Footnote; Maj = 0.8921)* | Time (min) | Peak VRAM (MB) | Aux CL Mem (MB) | XAI Cos Sim ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full FT | **Plain** | 0.7667 | 0.2558 | -0.0931 | -0.0077 | 0.0931 | 0.1375 | 0.1604 | 0.7951 | 6.15 | 5,697.7 | 0.00 | 0.616 |
| Full FT | **EWC** | 0.7599 | 0.3319 | -0.0955 | -0.0139 | 0.0955 | 0.1291 | 0.1774 | 0.7604 | 7.03 | 6,457.1 | 674.63 | 0.667 |
| Full FT | **ER** | 0.7672 | 0.3886 | -0.0974 | -0.0029 | 0.0979 | **0.0939** | **0.1047** | **0.8788** | 7.71 | 7,586.3 | 0.50 | 0.634 |
| Full FT | **DER++** | **0.8269** | 0.4448 | -0.0217 | -0.0039 | **0.0236** | 0.1030 | 0.1406 | 0.8224 | 10.78 | 7,579.6 | 0.50 | 0.644 |
| Full FT | **Shrink & Perturb** | 0.7853 | 0.3596 | -0.0737 | -0.0040 | 0.0765 | 0.1406 | 0.1189 | 0.8708 | 8.25 | 5,695.5 | 0.06 | 0.589 |
| Full FT | **Anchor** *(Ablation)* | 0.8024 | 0.4162 | -0.0503 | -0.0059 | 0.0520 | 0.1197 | 0.1327 | 0.8394 | 7.80 | 5,695.5 | 0.06 | 0.635 |
| Full FT | **L2-ER Only** *(Ablation)* | 0.7776 | 0.3545 | -0.0744 | -0.0122 | 0.0769 | 0.1099 | 0.1558 | 0.8018 | 6.39 | 5,698.0 | 0.00 | 0.686 |
| Full FT | **Anchor + L2-ER** | 0.7875 | 0.4274 | -0.0639 | -0.0103 | 0.0679 | 0.1518 | 0.1263 | 0.8634 | 8.04 | 5,695.5 | 0.06 | 0.677 |
| LoRA (`0.56%`) | **Plain (LoRA)** | 0.8011 | 0.3573 | -0.0378 | +0.0065 | 0.0462 | 0.1207 | 0.1885 | 0.7252 | **5.41** | **4,122.1** | 0.00 | 0.735 |
| LoRA (`0.56%`) | **Anchor (LoRA)** | **0.8211** | **0.4619** | **-0.0107** | +0.0043 | **0.0237** | 0.1521 | 0.1789 | 0.7434 | 7.48 | **4,122.1** | 0.06 | 0.737 |
| LoRA (`0.56%`) | **Anchor + L2-ER (LoRA)** | 0.8145 | 0.4603 | -0.0217 | **+0.0089** | 0.0336 | 0.1442 | 0.1697 | 0.7614 | 7.63 | 4,123.1 | 0.06 | **0.744** |

Full raw spreadsheet: [moldeberta_all_runs.csv](moldeberta_all_runs.csv)

---

## 3. Cross-Architecture Comparison (vs BioT5+, CheMeleon, BiLSTM)

| Model | Architecture / Year | AUC ↑ | AUPRC_norm ↑ | BWT (AUC) ↑ | FWT (AUC) ↑ | FM (AUC) ↓ | Accuracy *(Footnote)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MolDeBERTa LoRA (`Anchor`)** | Foundation Encoder (2026, `0.56%` params) | **0.8211** | **0.4619** | -0.0107 | +0.0043 | 0.0237 | 0.7434 |
| **MolDeBERTa LoRA (`L2-ER`)** | Foundation Encoder (2026, `0.56%` params) | 0.8145 | 0.4603 | -0.0217 | +0.0089 | 0.0336 | 0.7614 |
| **MolDeBERTa Full (`DER++`)** | Foundation Encoder (2026, Replay) | **0.8269** | 0.4448 | -0.0217 | -0.0039 | 0.0236 | 0.8224 |
| **BioT5+ Full (`DER++`)** | Biomolecular T5 LLM (2024, Replay) | 0.7949 | 0.3355 | -0.0184 | +0.0060 | 0.0238 | 0.8262 |
| **BioT5+ Full (`Anchor`)** | Biomolecular T5 LLM (2024, Exemp-Free) | 0.7855 | 0.2564 | -0.0356 | +0.0113 | 0.0428 | 0.7671 |
| **BioT5+ Full (`L2-ER`)** | Biomolecular T5 LLM (2024, Exemp-Free) | 0.7764 | 0.2335 | -0.0562 | **+0.0203** | 0.0610 | 0.8052 |
| **CheMeleon (`Anchor`)** | 2D Graph D-MPNN (2025, Exemp-Free) | 0.8248 | — | -0.0108 | -0.0160 | 0.0157 | **0.8637** |
| **BiLSTM (`Anchor + L2-ER`)** | Sequence RNN (Baseline) | 0.7418 | 0.2516 | **-0.0007** | +0.0062 | **0.0091** | — |

Full comparison spreadsheet: [cross_model_comparison.csv](cross_model_comparison.csv)

---

## 4. Visual Figures Included in `graphs/`

* `graphs/cross_model_comparison.png` — Side-by-side **MolDeBERTa (2026)** vs **BioT5+ (2024)** vs **CheMeleon (2025)** vs **BiLSTM** (`AUC`, `BWT`, `FWT`)
* `graphs/moldeberta_full_vs_lora.png` — Direct comparison of Full Fine-Tuning (`100%` params) vs LoRA (`0.56%` params)
* `graphs/cl_baselines_compare.png` — All 11 MolDeBERTa runs (`AUC`, `AUPRC_norm`, `BWT`, `FWT`)
* `graphs/fwt_vs_erank.png` — Forward Transfer (`FWT`) vs MLP Effective Rank trajectory across tasks
* `graphs/complexity_tradeoff.png` — Training time vs `AUC` scaled by peak GPU VRAM
* `graphs/xai_stability.png` — Task 0 attribution consistency across sequential tasks
* `graphs/xai_lora_anchor_aspirin.png` — Live XAI test on Aspirin (`TOX108`): 5/5 SAFE match (`0.9%–23.6%`), highlighting ester/acid oxygens
* `graphs/xai_lora_l2er_ethylestrenol.png` — Live XAI test on Ethylestrenol (`TOX3024`): selective TOXIC on steroid receptors (`72.2%–99.1%`) vs SAFE on `NR-AhR` (`6.4%`), highlighting fused steroid rings
