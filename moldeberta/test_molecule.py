"""Interactive Molecule Prediction + SMILES XAI Tester for MolDeBERTa Checkpoints."""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from biot5_plus.data import find_tox21_csv
from biot5_plus.test_molecule import ASSAY_DESCRIPTIONS

from .explain import save_molecule_heatmap, token_attribution
from .model import MODEL_NAME, MolDeBERTaMolecule, canonicalize_smiles


def find_checkpoint() -> str | None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, "results")
    if os.path.isdir(results_dir):
        for sub in sorted(os.listdir(results_dir)):
            p = os.path.join(results_dir, sub, "checkpoint.pt")
            if os.path.isfile(p):
                return p
    return None


class _SingleEncoder:
    def __init__(self, model_name: str = MODEL_NAME, max_len: int = 128):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_len = max_len

    def encode_single(self, smiles: str, device=None):
        canon = canonicalize_smiles(smiles)
        enc = self.tokenizer(canon, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")
        if device is not None:
            enc = {k: v.to(device) for k, v in enc.items()}
        return enc, canon


class MolDeBERTaPredictor:
    def __init__(self, checkpoint_path: str | None = None):
        ckpt_path = checkpoint_path or find_checkpoint()
        if ckpt_path is None or not os.path.isfile(ckpt_path):
            raise FileNotFoundError("No MolDeBERTa checkpoint.pt found! Train on Colab first or pass --ckpt.")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.tasks = ckpt.get("tasks", ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER"])
        cfg = ckpt.get("config", {})
        model_name = cfg.get("model_name", MODEL_NAME)
        use_lora = cfg.get("fine_tuning", "full").startswith("lora")
        lora_r = int(cfg.get("fine_tuning", "lora_r8").replace("lora_r", "")) if use_lora else 8

        self.encoder = _SingleEncoder(model_name=model_name)
        self.model = MolDeBERTaMolecule(
            n_tasks=len(self.tasks),
            pretrained_model=model_name,
            mlp_dim=cfg.get("mlp_dim", 256),
            use_lora=use_lora,
            lora_r=lora_r,
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        print(f"[Ready] Loaded MolDeBERTa checkpoint from {ckpt_path} on {self.device}\n")

    def explain_and_predict(self, smiles: str, mol_name: str = "Molecule", true_labels: dict | None = None,
                            heatmap_out: str | None = None):
        print("=" * 84)
        print(f" MolDeBERTa (2026) PREDICTION & XAI: {mol_name}")
        print(f" SMILES: {smiles}")
        print("=" * 84)
        print(f"{'Task (Target)':<16} | {'Prob':<8} | {'Verdict':<20} | {'Lab Truth'} | Top SMILES Tokens (XAI)")
        print("-" * 84)

        best_attr, best_prob = None, -1.0
        for tid, tname in enumerate(self.tasks):
            attr = token_attribution(self.model, self.encoder, smiles, task_id=tid, device=self.device)
            prob = attr["probability"]
            if prob > best_prob:
                best_prob = prob
                best_attr = (tname, attr)
            verdict = "⚠️  TOXIC / ACTIVE" if prob >= 0.5 else "✅  SAFE / INACTIVE"
            truth_str = "Unknown"
            if true_labels and tname in true_labels and not np.isnan(true_labels[tname]):
                actual = int(true_labels[tname])
                match = (prob >= 0.5 and actual == 1) or (prob < 0.5 and actual == 0)
                truth_str = f"{actual} ({'✅' if match else '❌'})"
            top_toks = ", ".join(f"{t['token']}({t['saliency']*100:.0f}%)" for t in attr["top_tokens"][:3])
            print(f"{tname:<16} | {prob*100:5.1f}%   | {verdict:<20} | {truth_str:<9} | {top_toks}")

        print("=" * 84)
        if heatmap_out and best_attr is not None:
            tname, attr = best_attr
            saved = save_molecule_heatmap(
                smiles, attr["chem_tokens"], attr["saliency_vector"], heatmap_out,
                title=f"MolDeBERTa XAI ({tname}: {attr['probability']*100:.1f}%)",
            )
            if saved:
                print(f"[XAI Heatmap] Saved 2D atom saliency image to: {heatmap_out}")
        print()


def main():
    ap = argparse.ArgumentParser(description="MolDeBERTa Molecule Prediction + XAI")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--smiles", default=None)
    ap.add_argument("--save_heatmap", default=None)
    args = ap.parse_args()

    predictor = MolDeBERTaPredictor(args.ckpt)
    try:
        df = pd.read_csv(find_tox21_csv())
    except FileNotFoundError:
        df = None

    def _lookup(smi: str):
        if df is None:
            return "Custom Molecule", None
        m = df[df["smiles"] == smi]
        if len(m) == 0:
            return "Custom Molecule", None
        row = m.iloc[0]
        return f"Tox21 ({row.get('mol_id', 'Match')})", {t: row[t] for t in predictor.tasks if t in row}

    if args.smiles:
        name, truth = _lookup(args.smiles)
        predictor.explain_and_predict(args.smiles, mol_name=name, true_labels=truth, heatmap_out=args.save_heatmap)
    else:
        while True:
            smi = input("Enter SMILES string (or 'q' to quit): ").strip()
            if smi.lower() in ("q", "quit", "exit"):
                break
            if smi:
                name, truth = _lookup(smi)
                predictor.explain_and_predict(smi, mol_name=name, true_labels=truth)


if __name__ == "__main__":
    main()
