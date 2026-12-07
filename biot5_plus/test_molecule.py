"""Interactive Molecule Safety + XAI Explanation Tester for BioT5+ Checkpoint.

Loads a trained BioT5+ Continual Learning checkpoint and outputs:
  1. Toxicity probability & Safe/Toxic verdict across all 5 Tox21 targets
  2. Automatic Tox21 laboratory ground-truth match check
  3. XAI Explanation: Top SELFIES chemical tokens driving the LLM's prediction
  4. Optional 2D RDKit atom-highlighted heatmap image (--save_heatmap path.png)

Usage:
  python -m biot5_plus.test_molecule
  python -m biot5_plus.test_molecule --smiles "CC(=O)Oc1ccccc1C(=O)O"
  python -m biot5_plus.test_molecule --smiles "CC[C@]1(O)CC[C@H]2[C@@H]3CCC4=CCCC[C@@H]4[C@H]3CC[C@@]21C" --save_heatmap steroid_xai.png
"""
import os

os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import argparse

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from .data import find_tox21_csv
from .explain import save_molecule_heatmap, token_attribution
from .model import MODEL_NAME, BioT5PlusMolecule, smiles_to_selfies_prompt

ASSAY_DESCRIPTIONS = {
    "NR-AR": "Androgen Receptor (Male hormone pathway / prostate health)",
    "NR-AR-LBD": "Androgen Receptor LBD (Direct hormone binding site disruption)",
    "NR-AhR": "Aryl Hydrocarbon Receptor (Environmental toxin / dioxin defense)",
    "NR-Aromatase": "Aromatase Enzyme (Estrogen synthesis / hormone balance)",
    "NR-ER": "Estrogen Receptor (Female hormone pathway / breast health)",
}


def find_checkpoint() -> str | None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, "results")
    candidates = [os.path.join(script_dir, "checkpoint.pt")]
    for c in candidates:
        if os.path.isfile(c):
            return c
    if os.path.isdir(results_dir):
        for sub in sorted(os.listdir(results_dir), reverse=True):
            p = os.path.join(results_dir, sub, "checkpoint.pt")
            if os.path.isfile(p):
                return p
    return None


class _SingleEncoder:
    def __init__(self, model_name: str = MODEL_NAME, max_len: int = 192):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_len = max_len

    def encode_single(self, smiles: str, device=None):
        prompt, sel = smiles_to_selfies_prompt(smiles)
        enc = self.tokenizer(prompt, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")
        if device is not None:
            enc = {k: v.to(device) for k, v in enc.items()}
        return enc, prompt, sel


class BioT5PlusPredictor:
    def __init__(self, checkpoint_path: str | None = None):
        ckpt_path = checkpoint_path or find_checkpoint()
        if ckpt_path is None or not os.path.isfile(ckpt_path):
            raise FileNotFoundError(
                "No BioT5+ checkpoint.pt found! Train on Colab first or pass --ckpt path/to/checkpoint.pt."
            )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.tasks = ckpt.get("tasks", ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER"])
        cfg = ckpt.get("config", {})
        model_name = cfg.get("model_name", MODEL_NAME)
        use_lora = cfg.get("fine_tuning", "full").startswith("lora")
        lora_r = int(cfg.get("fine_tuning", "lora_r8").replace("lora_r", "")) if use_lora else 8

        self.encoder = _SingleEncoder(model_name=model_name)
        self.model = BioT5PlusMolecule(
            n_tasks=len(self.tasks),
            pretrained_model=model_name,
            mlp_dim=cfg.get("mlp_dim", 256),
            use_lora=use_lora,
            lora_r=lora_r,
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        print(f"[Ready] Loaded BioT5+ checkpoint from {ckpt_path} on {self.device}\n")

    def explain_and_predict(self, smiles: str, mol_name: str = "Molecule", true_labels: dict | None = None,
                            heatmap_out: str | None = None):
        print("=" * 84)
        print(f" BioT5+ LLM PREDICTION & XAI: {mol_name}")
        print(f" SMILES: {smiles}")
        print("=" * 84)
        print(f"{'Task (Target)':<16} | {'Prob':<8} | {'Verdict':<20} | {'Lab Truth'} | Top Chemical Tokens (XAI)")
        print("-" * 84)

        best_attr = None
        best_prob = -1.0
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
                title=f"BioT5+ XAI ({tname}: {attr['probability']*100:.1f}%)",
            )
            if saved:
                print(f"[XAI Heatmap] Saved 2D atom saliency image to: {heatmap_out}")
        print()


def main():
    ap = argparse.ArgumentParser(description="BioT5+ Molecule Prediction + XAI Explanation")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--smiles", default=None)
    ap.add_argument("--save_heatmap", default=None)
    args = ap.parse_args()

    predictor = BioT5PlusPredictor(args.ckpt)
    try:
        df = pd.read_csv(find_tox21_csv())
    except FileNotFoundError:
        df = None

    if args.smiles:
        name, truth = "Custom Molecule", None
        if df is not None:
            m = df[df["smiles"] == args.smiles]
            if len(m) > 0:
                row = m.iloc[0]
                name = f"Tox21 ({row.get('mol_id', 'Match')})"
                truth = {t: row[t] for t in predictor.tasks if t in row}
        predictor.explain_and_predict(args.smiles, mol_name=name, true_labels=truth, heatmap_out=args.save_heatmap)
    else:
        while True:
            smi = input("Enter SMILES string (or 'q' to quit): ").strip()
            if smi.lower() in ("q", "quit", "exit"):
                break
            if smi:
                name, truth = "Custom Molecule", None
                if df is not None:
                    m = df[df["smiles"] == smi]
                    if len(m) > 0:
                        row = m.iloc[0]
                        name = f"Tox21 ({row.get('mol_id', 'Match')})"
                        truth = {t: row[t] for t in predictor.tasks if t in row}
                predictor.explain_and_predict(smi, mol_name=name, true_labels=truth)


if __name__ == "__main__":
    main()
