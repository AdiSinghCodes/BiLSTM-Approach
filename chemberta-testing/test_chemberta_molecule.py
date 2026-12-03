"""Interactive Molecule Tester for Trained ChemBERTa Continual Learning Model.

Loads 'chemberta_checkpoint.pt' and tests safety predictions on:
1. Custom chemical SMILES (with automatic ground-truth lookup from tox21.csv)
2. Household medicines (Aspirin, Caffeine, Paracetamol, Ethylestrenol)
3. Random unseen test molecules from the Tox21 benchmark

Usage:
  python test_chemberta_molecule.py
  python test_chemberta_molecule.py --smiles "CC(=O)Oc1ccccc1C(=O)O"
"""

import os
import sys

# Force pure PyTorch backend BEFORE importing transformers
os.environ["USE_TORCH"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import argparse
import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from chemberta_continual_learning import ChemBERTaMolecule, MODEL_NAME

ASSAY_DESCRIPTIONS = {
    "NR-AR": "Androgen Receptor (Male hormone pathway / prostate health)",
    "NR-AR-LBD": "Androgen Receptor LBD (Direct hormone binding site disruption)",
    "NR-AhR": "Aryl Hydrocarbon Receptor (Environmental toxin / dioxin defense)",
    "NR-Aromatase": "Aromatase Enzyme (Estrogen synthesis / hormone balance)",
    "NR-ER": "Estrogen Receptor (Female hormone pathway / breast health)"
}

SAMPLE_MOLECULES = {
    "Aspirin (Pain reliever)": "CC(=O)Oc1ccccc1C(=O)O",
    "Caffeine (Coffee / Tea)": "Cn1cnc2c1c(=O)n(c(=O)n2C)C",
    "Paracetamol / Acetaminophen": "CC(=O)Nc1ccc(O)cc1",
    "Ethylestrenol (Anabolic Steroid)": "CC[C@]1(O)CC[C@H]2[C@@H]3CCC4=CCCC[C@@H]4[C@H]3CC[C@@]21C",
    "3,7-Dimethyl-1-octanol (Floral Fragrance)": "CC(C)CCCC(C)CCO"
}


def find_checkpoint():
    candidates = [
        os.path.join(SCRIPT_DIR, "chemberta_results", "chemberta_checkpoint.pt"),
        os.path.join(SCRIPT_DIR, "chemberta_checkpoint.pt"),
        os.path.join(os.path.dirname(SCRIPT_DIR), "chemberta_checkpoint.pt")
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


class ChemBERTaPredictor:
    def __init__(self, checkpoint_path=None):
        if checkpoint_path is None:
            checkpoint_path = find_checkpoint()
        if checkpoint_path is None or not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(
                "Could not find 'chemberta_checkpoint.pt'!\n"
                "Please train the model on Google Colab and place the downloaded 'chemberta_checkpoint.pt' "
                "into this folder."
            )

        print(f"[Loading Model] Loading ChemBERTa checkpoint: {checkpoint_path}")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location=self.device)

        self.tasks = ckpt.get("tasks", ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER"])
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        
        self.model = ChemBERTaMolecule(n_tasks=len(self.tasks), pretrained_model=MODEL_NAME).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        print(f"[Ready] ChemBERTa loaded on {self.device} with {len(self.tasks)} safety tasks active!\n")

    @torch.no_grad()
    def predict(self, smiles: str):
        inputs = self.tokenizer(smiles, padding=True, truncation=True, max_length=128, return_tensors="pt").to(self.device)
        results = []
        for task_id, task_name in enumerate(self.tasks):
            logit = self.model(inputs["input_ids"], inputs["attention_mask"], task_id)
            prob = torch.sigmoid(logit).item()
            is_toxic = prob >= 0.5
            desc = ASSAY_DESCRIPTIONS.get(task_name, "Biological Safety Test")
            results.append({
                "task_name": task_name,
                "description": desc,
                "probability": prob,
                "verdict": "⚠️  TOXIC / ACTIVE" if is_toxic else "✅  SAFE / INACTIVE"
            })
        return results

    def print_predictions(self, smiles: str, mol_name: str = "Molecule", true_labels: dict = None):
        preds = self.predict(smiles)
        print("=" * 82)
        print(f" ChemBERTa PREDICTION: {mol_name}")
        print(f" SMILES: {smiles}")
        print("=" * 82)
        print(f"{'Task (Target)':<16} | {'Predicted Prob':<16} | {'Verdict':<20} | {'Lab Ground Truth'}")
        print("-" * 82)

        for p in preds:
            task = p["task_name"]
            prob_pct = f"{p['probability'] * 100:5.1f}%"
            verdict = p["verdict"]

            truth_str = "Unknown"
            match_str = ""
            if true_labels and task in true_labels and not np.isnan(true_labels[task]):
                actual = int(true_labels[task])
                truth_str = "1 (Toxic)" if actual == 1 else "0 (Safe)"
                is_correct = (p["probability"] >= 0.5 and actual == 1) or (p["probability"] < 0.5 and actual == 0)
                match_str = " [✅ MATCH]" if is_correct else " [❌ MISMATCH]"

            print(f"{task:<16} | {prob_pct:<16} | {verdict:<20} | {truth_str}{match_str}")
            print(f"  └─ Target: {p['description']}")

        print("=" * 82)
        print()


def interactive_menu(predictor):
    tox21_path = os.path.join(os.path.dirname(SCRIPT_DIR), "Skeleton_Code", "tox21.csv")
    df = None
    if os.path.isfile(tox21_path):
        df = pd.read_csv(tox21_path)

    while True:
        print("\n" + "=" * 50)
        print("     CHEMBERTA CONTINUAL LEARNING CHECKER")
        print("=" * 50)
        print("1. Enter a custom chemical SMILES formula")
        print("2. Test a famous household molecule (Aspirin, Steroid, etc.)")
        print("3. Test a random molecule from Tox21 test set (with Lab Answer Key)")
        print("4. Exit")
        choice = input("\nChoose an option (1-4): ").strip()

        if choice == "1":
            smi = input("\nEnter chemical SMILES string: ").strip()
            if smi:
                true_labels = None
                mol_name = "Custom Molecule"
                if df is not None:
                    matches = df[df["smiles"] == smi]
                    if len(matches) > 0:
                        row = matches.iloc[0]
                        mol_id = row.get("mol_id", "")
                        mol_name = f"Tox21 Match ({mol_id})" if mol_id else "Tox21 Match"
                        true_labels = {t: row[t] for t in predictor.tasks if t in row}
                predictor.print_predictions(smi, mol_name=mol_name, true_labels=true_labels)
        elif choice == "2":
            keys = list(SAMPLE_MOLECULES.keys())
            for idx, k in enumerate(keys, 1):
                print(f"  {idx}. {k}")
            sub_choice = input(f"Choose (1-{len(keys)}): ").strip()
            if sub_choice.isdigit() and 1 <= int(sub_choice) <= len(keys):
                name = keys[int(sub_choice) - 1]
                smi = SAMPLE_MOLECULES[name]
                predictor.print_predictions(smi, mol_name=name)
        elif choice == "3":
            if df is None:
                print("tox21.csv not found!")
                continue
            row = df.dropna(subset=predictor.tasks, how="all").sample(1).iloc[0]
            mol_id = row.get("mol_id", "Sample")
            smi = row["smiles"]
            true_labels = {t: row[t] for t in predictor.tasks if t in row}
            predictor.print_predictions(smi, mol_name=f"Tox21 Molecule ({mol_id})", true_labels=true_labels)
        elif choice in ("4", "exit", "quit", "q"):
            print("Goodbye!")
            break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--smiles", default=None)
    args = parser.parse_args()

    predictor = ChemBERTaPredictor(args.ckpt)
    if args.smiles:
        true_labels = None
        mol_name = "User Input Molecule"
        tox21_path = os.path.join(SCRIPT_DIR, "tox21.csv")
        if not os.path.isfile(tox21_path):
            tox21_path = os.path.join(os.path.dirname(SCRIPT_DIR), "Skeleton_Code", "tox21.csv")
        if os.path.isfile(tox21_path):
            df = pd.read_csv(tox21_path)
            matches = df[df["smiles"] == args.smiles]
            if len(matches) > 0:
                row = matches.iloc[0]
                mol_id = row.get("mol_id", "")
                mol_name = f"Tox21 Match ({mol_id})" if mol_id else "Tox21 Match"
                true_labels = {t: row[t] for t in predictor.tasks if t in row}
        predictor.print_predictions(args.smiles, mol_name=mol_name, true_labels=true_labels)
    else:
        interactive_menu(predictor)


if __name__ == "__main__":
    main()
