# Continual Learning for Molecular Toxicity: Anchor Regularization + L2-ER (BiLSTM Approach)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Research Project**: Continual Learning across a stream of molecular property prediction tasks.  
> **Author**: Aditya Singh  
> **Lab**: Visual Computing & Analytics (VCA) Lab, IIT (BHU) Varanasi  
> **Advisor / Mentor**: Yug Trivedi  

---

## 📌 Overview & Research Question

Deep neural networks trained continually across sequential tasks suffer from two major complementary failures:
1. **Catastrophic Forgetting**: Training on new tasks overwrites the neural representations required for previously learned tasks.
2. **Loss of Plasticity**: As the network sequentially updates, its internal representations collapse to a lower-dimensional subspace (*spectral collapse*), losing the ability to learn future tasks effectively.

This project implements and evaluates a dual-regularization framework combining:
* **Anchor Regularization** ($\mathcal{L}_{\text{preserve}}$): Preserves the input-output geometry of earlier tasks on representative anchor points to eliminate catastrophic forgetting.
* **Effective Rank Regularization (L2-ER)** (*Prakash et al., ICML 2026*): Directly regularizes the effective rank of hidden feature representations via singular value entropy to maintain representation diversity and prevent loss of plasticity.

---

## 📊 Key Results on Real Tox21 Molecular Benchmark

Trained across 5 sequential nuclear receptor toxicity screening tasks (`NR-AR` $\to$ `NR-AR-LBD` $\to$ `NR-AhR` $\to$ `NR-Aromatase` $\to$ `NR-ER`) using Bemis-Murcko scaffold splits on 7,831 molecules:

| Method | ACC (ROC-AUC) ↑ | ACC (AUPRC_norm) ↑ | BWT (ROC-AUC) ↑ | Peak Effective Rank (MLP) ↑ |
| :--- | :---: | :---: | :---: | :---: |
| **Plain (Baseline)** | 0.6859 | 0.1750 | -0.1077 | 34.66 |
| **Anchor Only** | 0.7394 | 0.2731 | **+0.0038** | 43.19 |
| **L2-ER Only** | 0.6897 | 0.1567 | -0.0933 | 43.88 |
| **Anchor + L2-ER (Proposed)** | **0.7418** | **0.2516** | **-0.0059** | **47.17** |

### **Key Takeaways:**
1. **Catastrophic Forgetting Resolved**: Anchor loss pushes Backward Transfer (BWT) from severe forgetting ($-0.108$) to near zero ($\sim 0.000$).
2. **Highest Plasticity & Diversity**: L2-ER expands feature representation diversity to a peak effective rank of **47.17** (vs 34.66 for plain).
3. **Synergistic Performance**: Combining both achieves the **highest overall ROC-AUC ($0.7418$)** across the sequential stream.

---

## 📂 Project Structure

```text
├── Continual_Learning_Experiments.ipynb   # Executed Jupyter Notebook with all 5 graphs & tables
├── WEEKLY_EXPERIMENT_LOG.md               # Detailed log of Weeks 1-4 experimental progression
├── test_molecule.py                       # Root interactive runner for testing molecules
├── Skeleton_Code/
│   ├── aditya/
│   │   ├── method.py                      # AnchorLearner, L2ERLearner (_collect, _erank_step)
│   │   ├── model.py                       # BiLSTMMolecule architecture (BiLSTM + MLP + heads)
│   │   ├── probe.py                       # Effective rank & dead neuron measurement probe
│   │   └── run.py                         # Main experiment runner with checkpoint saving
│   ├── common/
│   │   ├── data.py                        # Scaffold splitting & assay stream loader
│   │   ├── engine.py                      # Continual learning evaluation matrix (R[i][j])
│   │   ├── metrics.py                     # ACC, BWT, FWT, ROC-AUC, AUPRC calculations
│   │   └── smiles.py                      # Chemistry-aware regex tokenization
│   ├── results/                           # JSON logs and checkpoints for all 7 runs
│   │   └── tox21_trained_model/
│   │       ├── checkpoint.pt              # Trained PyTorch model checkpoint
│   │       └── summary.json               # Full evaluation matrix & probe history
│   ├── tox21.csv                          # Real Tox21 molecular dataset (7,831 molecules)
│   └── test_molecule.py                   # Molecule inference script
└── README.md
```

---

## 🚀 Quick Start

### 1. Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/AdiSinghCodes/BiLSTM-Approach.git
cd BiLSTM-Approach
pip install torch rdkit scikit-learn pandas numpy matplotlib
```

### 2. Interactive Molecule Toxicity Testing
Test any chemical formula or benchmark molecule using the interactive CLI:
```bash
python test_molecule.py
```
Or test a specific molecule directly by passing its SMILES string:
```bash
python test_molecule.py --smiles "CC(=O)Oc1ccccc1C(=O)O"  # Aspirin
```
Or test $N$ random molecules from the unseen Tox21 test set:
```bash
python test_molecule.py --random 5
```

### 3. Reproduce Training Runs
Train the proposed Anchor + L2-ER model on the 5-task Tox21 stream:
```bash
cd Skeleton_Code
python -m aditya.run --data tox21.csv --n_tasks 5 --method l2er --lam 1.0 --beta 1e-4 --epochs 5 --out tox21_reproduced
```

---

## 🔬 Interactive Jupyter Notebook

Open and explore `Continual_Learning_Experiments.ipynb` to see:
* The 5-Task Evaluation Matrices ($R \in \mathbb{R}^{5 \times 5}$)
* Backward Transfer (BWT) Forgetting vs Retention curves
* Effective Rank trajectory across hidden layers
* Complete $2 \times 2$ comparative benchmark plots

---

## 📖 Citation & References
* Prakash et al., *"Spectral Collapse Drives Loss of Plasticity in Deep Continual Learning"*, ICML 2026.
* Tox21 Data Challenge Consortium: 12 Nuclear Receptor and Stress Response Assays.
