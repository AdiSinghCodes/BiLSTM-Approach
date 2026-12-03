"""Interactive Molecule Tester for Trained CheMeleon Continual Learning Model.

Loads a trained CheMeleon checkpoint.pt and predicts safety across all 5 Tox21 assays.
Also looks up laboratory ground truth in tox21.csv when available.

Usage:
  python -m chemeleon.test_molecule
  python -m chemeleon.test_molecule --smiles "CC(=O)Oc1ccccc1C(=O)O"
  python -m chemeleon.test_molecule --random 5
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from chemprop import featurizers
from chemprop.data import BatchMolGraph
from rdkit.Chem import MolFromSmiles

from .data import find_tox21_csv
from .model import CheMeleonMolecule

ASSAY_DESCRIPTIONS = {
    "NR-AR": "Androgen Receptor (Male hormone pathway / prostate health)",
    "NR-AR-LBD": "Androgen Receptor LBD (Direct hormone binding site disruption)",
    "NR-AhR": "Aryl Hydrocarbon Receptor (Environmental toxin / dioxin defense)",
    "NR-Aromatase": "Aromatase Enzyme (Estrogen synthesis / hormone balance)",
    "NR-ER": "Estrogen Receptor (Female hormone pathway / breast health)",
}

SAMPLE_MOLECULES = {
    "Aspirin (Pain reliever)": "CC(=O)Oc1ccccc1C(=O)O",
    "Caffeine (Coffee / Tea)": "Cn1cnc2c1c(=O)n(c(=O)n2C)C",
    "Paracetamol / Acetaminophen": "CC(=O)Nc1ccc(O)cc1",
    "Ethylestrenol (Anabolic Steroid)": "CC[C@]1(O)CC[C@H]2[C@@H]3CCC4=CCCC[C@@H]4[C@H]3CC[C@@]21C",
    "3,7-Dimethyl-1-octanol (Floral Fragrance)": "CC(C)CCCC(C)CCO",
}


def find_checkpoint() -> str | None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, "results")
    candidates = [
        os.path.join(script_dir, "checkpoint.pt"),
        os.path.join(results_dir, "chemeleon_l2er_seed0", "checkpoint.pt"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    if os.path.isdir(results_dir):
        for sub in sorted(os.listdir(results_dir), reverse=True):
            p = os.path.join(results_dir, sub, "checkpoint.pt")
            if os.path.isfile(p):
                return p
    return None


class CheMeleonPredictor:
    def __init__(self, checkpoint_path: str | None = None):
        ckpt_path = checkpoint_path or find_checkpoint()
        if ckpt_path is None or not os.path.isfile(ckpt_path):
            raise FileNotFoundError(
                "No trained CheMeleon checkpoint found. Train first or place checkpoint.pt inside chemeleon/."
            )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.tasks = ckpt.get("tasks", ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER"])
        cfg = ckpt.get("config", {})
        mlp_dim = cfg.get("mlp_dim", 256)

        self.featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()
        self.model = CheMeleonMolecule(n_tasks=len(self.tasks), mlp_dim=mlp_dim).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        print(f"[Ready] Loaded CheMeleon checkpoint from {ckpt_path} on {self.device}\n")

    @torch.no_grad()
    def predict(self, smiles: str) -> list[dict]:
        mol = MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES string: {smiles}")
        bmg = BatchMolGraph([self.featurizer(mol)])
        bmg.to(device=self.device)

        results = []
        for task_id, task_name in enumerate(self.tasks):
            logit = self.model(bmg, task_id)
            prob = torch.sigmoid(logit).item()
            is_toxic = prob >= 0.5
            results.append({
                "task_name": task_name,
                "description": ASSAY_DESCRIPTIONS.get(task_name, "Biological Safety Test"),
                "probability": prob,
                "verdict": "⚠️  TOXIC / ACTIVE" if is_toxic else "✅  SAFE / INACTIVE",
            })
        return results

    def print_predictions(self, smiles: str, mol_name: str = "Input Molecule", true_labels: dict | None = None):
        preds = self.predict(smiles)
        print("=" * 82)
        print(f" CheMeleon PREDICTION: {mol_name}")
        print(f" SMILES: {smiles}")
        print("=" * 82)
        print(f"{'Task (Target)':<16} | {'Predicted Prob':<16} | {'Verdict':<20} | {'Lab Ground Truth'}")
        print("-" * 82)
        for p in preds:
            task = p["task_name"]
            prob_pct = f"{p['probability'] * 100:5.1f}%"
            truth_str, match_str = "Unknown", ""
            if true_labels and task in true_labels and not np.isnan(true_labels[task]):
                actual = int(true_labels[task])
                truth_str = "1 (Toxic)" if actual == 1 else "0 (Safe)"
                is_correct = (p["probability"] >= 0.5 and actual == 1) or (p["probability"] < 0.5 and actual == 0)
                match_str = " [✅ MATCH]" if is_correct else " [❌ MISMATCH]"
            print(f"{task:<16} | {prob_pct:<16} | {p['verdict']:<20} | {truth_str}{match_str}")
            print(f"  └─ Target: {p['description']}")
        print("=" * 82 + "\n")


def _lookup_tox21(df, smiles: str, tasks: list):
    if df is None:
        return "Custom Molecule", None
    matches = df[df["smiles"] == smiles]
    if len(matches) == 0:
        return "Custom Molecule", None
    row = matches.iloc[0]
    mol_id = row.get("mol_id", "")
    mol_name = f"Tox21 Match ({mol_id})" if mol_id else "Tox21 Match"
    true_labels = {t: row[t] for t in tasks if t in row}
    return mol_name, true_labels


def main():
    ap = argparse.ArgumentParser(description="Test trained CheMeleon Continual Learning checkpoint")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--smiles", default=None)
    ap.add_argument("--random", type=int, default=0)
    args = ap.parse_args()

    predictor = CheMeleonPredictor(args.ckpt)
    try:
        df = pd.read_csv(find_tox21_csv())
    except FileNotFoundError:
        df = None

    if args.smiles:
        mol_name, true_labels = _lookup_tox21(df, args.smiles, predictor.tasks)
        predictor.print_predictions(args.smiles, mol_name=mol_name, true_labels=true_labels)
        return

    if args.random > 0 and df is not None:
        samples = df.dropna(subset=predictor.tasks, how="all").sample(args.random)
        for _, row in samples.iterrows():
            mol_id = row.get("mol_id", "Sample")
            true_labels = {t: row[t] for t in predictor.tasks if t in row}
            predictor.print_predictions(row["smiles"], mol_name=f"Tox21 Molecule ({mol_id})", true_labels=true_labels)
        return

    while True:
        print("\n" + "=" * 50)
        print("     CHEMELEON CONTINUAL LEARNING CHECKER")
        print("=" * 50)
        print("1. Enter a custom chemical SMILES formula")
        print("2. Test a sample molecule (Aspirin, Steroid, etc.)")
        print("3. Test a random Tox21 molecule (with Lab Answer Key)")
        print("4. Exit")
        choice = input("\nChoose an option (1-4): ").strip()

        if choice == "1":
            smi = input("\nEnter SMILES string: ").strip()
            if smi:
                mol_name, true_labels = _lookup_tox21(df, smi, predictor.tasks)
                predictor.print_predictions(smi, mol_name=mol_name, true_labels=true_labels)
        elif choice == "2":
            keys = list(SAMPLE_MOLECULES.keys())
            for idx, k in enumerate(keys, 1):
                print(f"  {idx}. {k}")
            sub = input(f"Choose (1-{len(keys)}): ").strip()
            if sub.isdigit() and 1 <= int(sub) <= len(keys):
                name = keys[int(sub) - 1]
                predictor.print_predictions(SAMPLE_MOLECULES[name], mol_name=name)
        elif choice == "3" and df is not None:
            row = df.dropna(subset=predictor.tasks, how="all").sample(1).iloc[0]
            mol_id = row.get("mol_id", "Sample")
            true_labels = {t: row[t] for t in predictor.tasks if t in row}
            predictor.print_predictions(row["smiles"], mol_name=f"Tox21 Molecule ({mol_id})", true_labels=true_labels)
        elif choice in ("4", "exit", "quit", "q"):
            break


if __name__ == "__main__":
    main()
