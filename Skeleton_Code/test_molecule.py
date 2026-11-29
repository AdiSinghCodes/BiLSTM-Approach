"""Interactive Molecule Tester for Continual Learning Model.

Loads the trained neural network checkpoint and allows testing on:
1. Any custom chemical molecule (SMILES formula)
2. Famous real-world molecules (Aspirin, Caffeine, Paracetamol, Nicotine, Ibuprofen)
3. Random unseen test molecules from the Tox21 benchmark (comparing against real lab results!)

Usage:
  python test_molecule.py                          # Interactive menu
  python test_molecule.py --smiles "CC(=O)Oc1ccccc1C(=O)O"  # Test Aspirin
  python test_molecule.py --random 5               # Test 5 random test molecules
"""

import os
import sys
import argparse
import random
import torch
import numpy as np

# Ensure Skeleton_Code is in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from aditya.model import BiLSTMMolecule
from common.smiles import tokenize, PAD, UNK
from common.data import load_table, scaffold_ids, stream_by_assay

# Explanations of what each safety assay tests for (in plain English)
ASSAY_DESCRIPTIONS = {
    "NR-AR": "Androgen Receptor (Male hormone pathway / prostate health)",
    "NR-AR-LBD": "Androgen Receptor LBD (Direct hormone binding site disruption)",
    "NR-AhR": "Aryl Hydrocarbon Receptor (Environmental toxin / dioxin defense)",
    "NR-Aromatase": "Aromatase Enzyme (Estrogen synthesis / hormone balance)",
    "NR-ER": "Estrogen Receptor (Female hormone pathway / breast health)"
}

# Famous everyday molecules for quick testing
SAMPLE_MOLECULES = {
    "Aspirin (Pain reliever)": "CC(=O)Oc1ccccc1C(=O)O",
    "Caffeine (Coffee / Tea)": "Cn1cnc2c1c(=O)n(c(=O)n2C)C",
    "Paracetamol / Acetaminophen (Fever medicine)": "CC(=O)Nc1ccc(O)cc1",
    "Nicotine (Tobacco)": "CN1CCC[C@H]1c2cccnc2",
    "Ibuprofen (Advil / Motrin)": "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
    "Benzene (Known industrial toxicant)": "c1ccccc1"
}


def find_checkpoint():
    """Look for the most recent trained checkpoint in results."""
    candidates = [
        os.path.join(SCRIPT_DIR, "results", "tox21_trained_model", "checkpoint.pt"),
        os.path.join(SCRIPT_DIR, "results", "tox21_l2er_anchor_seed0", "checkpoint.pt"),
        os.path.join(SCRIPT_DIR, "results", "tox21_anchor_seed0", "checkpoint.pt"),
        os.path.join(SCRIPT_DIR, "results", "l2er_seed0", "checkpoint.pt"),
        os.path.join(SCRIPT_DIR, "results", "anchor_seed0", "checkpoint.pt"),
        os.path.join(SCRIPT_DIR, "checkpoint.pt"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    # Check any results subdirectory
    results_dir = os.path.join(SCRIPT_DIR, "results")
    if os.path.isdir(results_dir):
        for sub in sorted(os.listdir(results_dir), reverse=True):
            p = os.path.join(results_dir, sub, "checkpoint.pt")
            if os.path.isfile(p):
                return p
    return None


class MoleculePredictor:
    def __init__(self, checkpoint_path=None):
        if checkpoint_path is None:
            checkpoint_path = find_checkpoint()
        if checkpoint_path is None or not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(
                f"No checkpoint found! Please train a model first or specify --ckpt.\n"
                f"You can train one using: python -m aditya.run --data tox21.csv --method l2er --epochs 2 --out tox21_trained_model"
            )
        
        print(f"[Loading Model] Loading checkpoint from: {checkpoint_path}")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location=self.device)

        self.vocab_itos = ckpt["vocab_itos"]
        self.vocab_stoi = ckpt["vocab_stoi"]
        self.max_len = ckpt.get("max_len", 128)
        self.tasks = ckpt.get("tasks", ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER"])
        cfg = ckpt.get("config", {})

        emb_dim = cfg.get("emb_dim", 64)
        hidden = cfg.get("hidden", 128)

        self.model = BiLSTMMolecule(
            vocab_size=len(self.vocab_itos),
            n_tasks=len(self.tasks),
            emb_dim=emb_dim,
            hidden=hidden
        ).to(self.device)

        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        print(f"[Ready] Model loaded successfully on {self.device}! ({len(self.tasks)} safety tasks active)\n")

    def encode(self, smiles: str):
        """Tokenize and convert SMILES string into input tensor."""
        tokens = tokenize(smiles)
        ids = [self.vocab_stoi.get(t, UNK) for t in tokens][:self.max_len]
        padded = ids + [PAD] * (self.max_len - len(ids))
        return torch.tensor([padded], dtype=torch.long, device=self.device)

    @torch.no_grad()
    def predict(self, smiles: str):
        """Run the neural network on the given SMILES string across all 5 tasks."""
        x = self.encode(smiles)
        results = []
        for task_id, task_name in enumerate(self.tasks):
            logit = self.model(x, task_id)
            prob = torch.sigmoid(logit).item()
            is_toxic = prob >= 0.5
            desc = ASSAY_DESCRIPTIONS.get(task_name, "Biological Safety Test")
            results.append({
                "task_id": task_id,
                "task_name": task_name,
                "description": desc,
                "probability": prob,
                "verdict": "⚠️  TOXIC / ACTIVE" if is_toxic else "✅  SAFE / INACTIVE",
                "risk_level": "HIGH" if prob > 0.7 else ("MODERATE" if prob >= 0.5 else "LOW")
            })
        return results

    def print_predictions(self, smiles: str, mol_name: str = "Input Molecule", true_labels: dict = None):
        """Print an attractive, clean report for a molecule."""
        preds = self.predict(smiles)
        print("=" * 82)
        print(f" MOLECULE: {mol_name}")
        print(f" SMILES:   {smiles}")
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
    """Run an interactive CLI session."""
    tox21_path = os.path.join(SCRIPT_DIR, "tox21.csv")
    df = None
    if os.path.isfile(tox21_path):
        import pandas as pd
        df = pd.read_csv(tox21_path)

    while True:
        print("\n" + "=" * 50)
        print("     CONTINUAL LEARNING MOLECULE CHECKER")
        print("=" * 50)
        print("1. Enter a custom chemical SMILES formula")
        print("2. Test a famous household molecule (Aspirin, Caffeine, etc.)")
        print("3. Test a random unseen molecule from Tox21 test set (with Lab Answer Key)")
        print("4. Exit")
        choice = input("\nChoose an option (1-4): ").strip()

        if choice == "1":
            smi = input("\nEnter chemical SMILES string: ").strip()
            if smi:
                try:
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
                except Exception as e:
                    print(f"Error parsing molecule: {e}")
        elif choice == "2":
            print("\nSelect a molecule:")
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
                print("tox21.csv not found in folder!")
                continue
            # Pick a random row with at least some non-null labels
            row = df.dropna(subset=predictor.tasks, how="all").sample(1).iloc[0]
            mol_id = row.get("mol_id", "TOX-SAMPLE")
            smi = row["smiles"]
            true_labels = {t: row[t] for t in predictor.tasks if t in row}
            predictor.print_predictions(smi, mol_name=f"Tox21 Sample ({mol_id})", true_labels=true_labels)
        elif choice == "4" or choice.lower() in ("exit", "quit", "q"):
            print("\nGoodbye!")
            break
        else:
            print("Invalid option. Please enter 1, 2, 3, or 4.")


def main():
    parser = argparse.ArgumentParser(description="Test trained Continual Learning model on molecules")
    parser.add_argument("--ckpt", default=None, help="Path to checkpoint.pt")
    parser.add_argument("--smiles", default=None, help="Single SMILES string to predict")
    parser.add_argument("--random", type=int, default=0, help="Test N random molecules from tox21.csv")
    args = parser.parse_args()

    ckpt_file = args.ckpt or find_checkpoint()
    if ckpt_file is None:
        print("[!] No trained checkpoint found!")
        print("    Running quick training to create and save the model checkpoint now...")
        os.system(f'cd "{SCRIPT_DIR}" && python -m aditya.run --data tox21.csv --n_tasks 5 --method l2er --lam 1.0 --beta 1e-4 --epochs 2 --out tox21_trained_model')
        ckpt_file = find_checkpoint()

    predictor = MoleculePredictor(ckpt_file)

    if args.smiles:
        true_labels = None
        mol_name = "User Specified Molecule"
        tox21_path = os.path.join(SCRIPT_DIR, "tox21.csv")
        if os.path.isfile(tox21_path):
            import pandas as pd
            df = pd.read_csv(tox21_path)
            matches = df[df["smiles"] == args.smiles]
            if len(matches) > 0:
                row = matches.iloc[0]
                mol_id = row.get("mol_id", "")
                mol_name = f"Tox21 Match ({mol_id})" if mol_id else "Tox21 Match"
                true_labels = {t: row[t] for t in predictor.tasks if t in row}
        predictor.print_predictions(args.smiles, mol_name=mol_name, true_labels=true_labels)
    elif args.random > 0:
        tox21_path = os.path.join(SCRIPT_DIR, "tox21.csv")
        import pandas as pd
        df = pd.read_csv(tox21_path)
        samples = df.dropna(subset=predictor.tasks, how="all").sample(args.random)
        for _, row in samples.iterrows():
            mol_id = row.get("mol_id", "Sample")
            smi = row["smiles"]
            true_labels = {t: row[t] for t in predictor.tasks if t in row}
            predictor.print_predictions(smi, mol_name=f"Tox21 Molecule ({mol_id})", true_labels=true_labels)
    else:
        interactive_menu(predictor)


if __name__ == "__main__":
    main()
