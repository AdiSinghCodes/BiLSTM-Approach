"""Interactive Chemical Compound Property Predictor & Bond/Atom Explainer (BioT5+ LLM).

Allows you to enter any chemical compound (SMILES string or Tox21 ID), select which
trained BioT5+ Continual Learning checkpoint to use (e.g. anchor, l2er, derpp),
predict toxicity across all 5 Tox21 biological targets, and explain:
  1. Compound chemical profile (formula, molecular weight, rings, bonds, SELFIES)
  2. Top chemical tokens driving the LLM decision (Gradient x Input saliency)
  3. Top influential chemical BONDS (atom-pair bond scores + plain-English roles)
  4. 2D RDKit PNG image highlighting the key atoms AND bonds in red

Usage:
  python biot5_predict_explain.py
  python biot5_predict_explain.py --method l2er --smiles "CC(=O)Oc1ccccc1C(=O)O"
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

from biot5_plus.data import find_tox21_csv
from biot5_plus.explain import map_tokens_to_atoms, token_attribution
from biot5_plus.test_molecule import ASSAY_DESCRIPTIONS, BioT5PlusPredictor

AVAILABLE_MODELS = {
    "1": ("l2er", "Anchor + L2-ER (Highest Plasticity, FWT +0.0203)"),
    "2": ("anchor", "Anchor Only (Best Memory-Free AUC 0.7855, Lowest VRAM)"),
    "3": ("derpp", "DER++ (Best Overall AUC 0.7949, Replay Buffer)"),
    "4": ("ewc", "EWC (Fisher Regularization Baseline)"),
    "5": ("er", "Experience Replay Baseline"),
    "6": ("l2er_only", "L2-ER Only (Ablation Baseline)"),
}

SAMPLE_COMPOUNDS = [
    ("Ethylestrenol (Anabolic steroid)", "CC[C@]1(O)CC[C@H]2[C@@H]3CCC4=CCCC[C@@H]4[C@H]3CC[C@@]21C"),
    ("Aspirin (Painkiller)", "CC(=O)Oc1ccccc1C(=O)O"),
    ("Caffeine (Stimulant)", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
    ("Bisphenol A (Plastic monomer)", "CC(C)(c1ccc(O)cc1)c1ccc(O)cc1"),
]

BOND_SYMBOLS = {
    Chem.BondType.SINGLE: "-",
    Chem.BondType.DOUBLE: "=",
    Chem.BondType.TRIPLE: "#",
    Chem.BondType.AROMATIC: ":",
}

BOND_NAMES = {
    Chem.BondType.SINGLE: "single bond",
    Chem.BondType.DOUBLE: "double bond",
    Chem.BondType.TRIPLE: "triple bond",
    Chem.BondType.AROMATIC: "aromatic bond",
}


def resolve_checkpoint(method: str) -> str:
    """Resolve checkpoint path from method key or explicit file path."""
    if os.path.isfile(method):
        return method
    candidate = os.path.join("biot5_plus", "results", f"biot5_full_{method}_seed0", "checkpoint.pt")
    if os.path.isfile(candidate):
        return candidate
    raise FileNotFoundError(f"Could not find checkpoint for '{method}' (checked {candidate}).")


def describe_compound(smiles: str) -> dict | None:
    """Return structural summary of a SMILES compound via RDKit."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return {
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "mol_weight": float(Descriptors.MolWt(mol)),
        "num_atoms": int(mol.GetNumAtoms()),
        "num_bonds": int(mol.GetNumBonds()),
        "num_rings": int(rdMolDescriptors.CalcNumRings(mol)),
        "num_aromatic_rings": int(rdMolDescriptors.CalcNumAromaticRings(mol)),
    }


def _describe_bond_role(bond: Chem.Bond, a1: Chem.Atom, a2: Chem.Atom) -> str:
    """Generate a concise plain-English chemical description of a bond."""
    pair = tuple(sorted([a1.GetSymbol(), a2.GetSymbol()]))
    btype = bond.GetBondType()
    if btype == Chem.BondType.AROMATIC:
        return f"Aromatic {a1.GetSymbol()}:{a2.GetSymbol()} ring bond (electron-rich / planar binding)"
    if btype == Chem.BondType.DOUBLE and pair == ("C", "O"):
        return "Carbonyl C=O double bond (polar hydrogen-bond acceptor / reactive site)"
    if btype == Chem.BondType.DOUBLE and pair == ("C", "C"):
        return "Alkene C=C double bond (rigid unsaturated region)"
    if btype == Chem.BondType.SINGLE and pair == ("C", "O"):
        has_oh = (a1.GetSymbol() == "O" and a1.GetTotalNumHs() > 0) or (a2.GetSymbol() == "O" and a2.GetTotalNumHs() > 0)
        return "Hydroxyl C-OH group (polar H-bonding)" if has_oh else "Ester/Ether C-O single bond"
    if btype == Chem.BondType.SINGLE and pair == ("C", "N"):
        return "Amine/Amide C-N bond (polar / protonatable site)"
    if any(sym in ("F", "Cl", "Br", "I") for sym in pair):
        return "Carbon-Halogen bond (lipophilic / metabolic blocker)"
    ring_note = "inside ring skeleton" if bond.IsInRing() else "side-chain / linker"
    return f"{a1.GetSymbol()}{BOND_SYMBOLS.get(btype, '-')}{a2.GetSymbol()} {BOND_NAMES.get(btype, 'bond')} ({ring_note})"


def explain_bonds(smiles: str, chem_tokens: list[str], scores: np.ndarray, top_k: int = 5) -> tuple[list[dict], np.ndarray]:
    """Score RDKit chemical bonds by averaging projected endpoint atom saliency."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumBonds() == 0:
        return [], np.array([])

    atom_w = map_tokens_to_atoms(smiles, chem_tokens, scores)
    if len(atom_w) == 0:
        return [], np.array([])

    bond_entries = []
    bond_scores = np.zeros(mol.GetNumBonds(), dtype=float)
    for idx, bond in enumerate(mol.GetBonds()):
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        a1, a2 = mol.GetAtomWithIdx(u), mol.GetAtomWithIdx(v)
        score = 0.5 * (float(atom_w[u]) + float(atom_w[v]))
        bond_scores[idx] = score
        sym = BOND_SYMBOLS.get(bond.GetBondType(), "-")
        label = f"{a1.GetSymbol()}{u}{sym}{a2.GetSymbol()}{v}"
        bond_entries.append({
            "bond_idx": idx,
            "label": label,
            "score": score,
            "role": _describe_bond_role(bond, a1, a2),
        })

    if bond_scores.max() > 0:
        bond_scores = bond_scores / bond_scores.max()
        for entry in bond_entries:
            entry["norm_score"] = float(bond_scores[entry["bond_idx"]])

    bond_entries.sort(key=lambda x: -x["score"])
    return bond_entries[:top_k], bond_scores


def save_bond_heatmap(smiles: str, chem_tokens: list[str], scores: np.ndarray, out_png: str, title: str = "") -> bool:
    """Save 2D RDKit PNG highlighting both important atoms and important chemical bonds."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    atom_w = map_tokens_to_atoms(smiles, chem_tokens, scores)
    _, bond_w = explain_bonds(smiles, chem_tokens, scores, top_k=mol.GetNumBonds())
    if len(atom_w) == 0:
        return False

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    hi_atoms = [int(i) for i, w in enumerate(atom_w) if w > 0.25]
    hi_atom_colors = {int(i): (1.0, float(1.0 - 0.75 * atom_w[i]), float(1.0 - 0.75 * atom_w[i])) for i in hi_atoms}

    hi_bonds = [int(i) for i, w in enumerate(bond_w) if w > 0.35] if len(bond_w) else []
    hi_bond_colors = {int(i): (1.0, float(1.0 - 0.8 * bond_w[i]), float(1.0 - 0.8 * bond_w[i])) for i in hi_bonds}

    drawer = rdMolDraw2D.MolDraw2DCairo(560, 380)
    drawer.DrawMolecule(
        mol,
        highlightAtoms=hi_atoms,
        highlightAtomColors=hi_atom_colors,
        highlightBonds=hi_bonds,
        highlightBondColors=hi_bond_colors,
        legend=title,
    )
    drawer.FinishDrawing()
    with open(out_png, "wb") as f:
        f.write(drawer.GetDrawingText())
    return True


def _safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_").lower()[:40] or "molecule"


def analyze_compound(predictor: BioT5PlusPredictor, method_name: str, smiles: str,
                     mol_name: str, df_tox21: pd.DataFrame | None, heatmap_out: str | None = None):
    """Run prediction + chemical bond/token explanation for one compound."""
    info = describe_compound(smiles)
    if info is None:
        print(f"\n[Error] Invalid SMILES string: {smiles}\n")
        return

    truth = None
    if df_tox21 is not None:
        match = df_tox21[df_tox21["smiles"] == smiles]
        if len(match) > 0:
            row = match.iloc[0]
            mol_name = f"{mol_name} [{row.get('mol_id', 'Tox21')}]"
            truth = {t: row[t] for t in predictor.tasks if t in row}

    print("\n" + "=" * 88)
    print(f" COMPOUND: {mol_name}  |  MODEL: BioT5+ ({method_name})")
    print(f" SMILES:   {smiles}")
    print(f" PROFILE:  Formula={info['formula']} | MW={info['mol_weight']:.2f} | "
          f"Atoms={info['num_atoms']} | Bonds={info['num_bonds']} | "
          f"Rings={info['num_rings']} (Aromatic={info['num_aromatic_rings']})")
    print("=" * 88)
    print(f"{'Target Assay':<14} | {'Prob':<7} | {'Predicted Property':<20} | {'Lab Truth'} | Top SELFIES Tokens")
    print("-" * 88)

    best_task, best_attr, best_prob = None, None, -1.0
    toxic_targets = []
    for tid, tname in enumerate(predictor.tasks):
        attr = token_attribution(predictor.model, predictor.encoder, smiles, task_id=tid, device=predictor.device)
        prob = attr["probability"]
        if prob > best_prob:
            best_prob = prob
            best_task = tname
            best_attr = attr
        if prob >= 0.5:
            toxic_targets.append((tname, prob))

        verdict = "TOXIC / ACTIVE" if prob >= 0.5 else "SAFE / INACTIVE"
        truth_str = "Unknown"
        if truth and tname in truth and not np.isnan(truth[tname]):
            actual = int(truth[tname])
            ok = (prob >= 0.5 and actual == 1) or (prob < 0.5 and actual == 0)
            truth_str = f"{actual} ({'MATCH' if ok else 'MISS'})"

        top_toks = ", ".join(f"{t['token']}({t['saliency']*100:.0f}%)" for t in attr["top_tokens"][:3])
        print(f"{tname:<14} | {prob*100:5.1f}%  | {verdict:<20} | {truth_str:<9} | {top_toks}")
        print(f"   -> {ASSAY_DESCRIPTIONS.get(tname, tname)}")

    print("-" * 88)
    if toxic_targets:
        summary_str = ", ".join(f"{t} ({p*100:.1f}%)" for t, p in toxic_targets)
        print(f"OVERALL VERDICT: Potentially TOXIC on {len(toxic_targets)}/5 targets -> {summary_str}")
    else:
        print("OVERALL VERDICT: Predicted SAFE across all 5 endocrine/stress targets.")

    if best_attr is not None:
        top_bonds, _ = explain_bonds(smiles, best_attr["chem_tokens"], best_attr["saliency_vector"], top_k=5)
        print(f"\nEXPLANATION OF KEY CHEMICAL BONDS (for highest-risk target: {best_task}, {best_prob*100:.1f}%):")
        for rank, b in enumerate(top_bonds, 1):
            print(f"  {rank}. Bond {b['label']:<10} (Importance {b.get('norm_score', b['score'])*100:5.1f}%) -> {b['role']}")

        out_path = heatmap_out or os.path.join(
            "biot5_plus", "plots", f"explain_{method_name}_{_safe_filename(mol_name)}.png"
        )
        if save_bond_heatmap(
            smiles, best_attr["chem_tokens"], best_attr["saliency_vector"], out_path,
            title=f"{method_name} | {best_task}: {best_prob*100:.1f}%"
        ):
            print(f"\n[Saved 2D Atom+Bond Heatmap] -> {out_path}")
    print("=" * 88 + "\n")


def load_model_interactive(default_method: str | None = None) -> tuple[BioT5PlusPredictor, str]:
    if default_method:
        ckpt = resolve_checkpoint(default_method)
        return BioT5PlusPredictor(ckpt), default_method

    print("\nSelect trained BioT5+ model:")
    for key, (m, desc) in AVAILABLE_MODELS.items():
        print(f"  {key}. {m:<10} - {desc}")
    choice = input("Enter choice (1-6, default=1 [l2er]): ").strip() or "1"
    method = AVAILABLE_MODELS.get(choice, AVAILABLE_MODELS["1"])[0]
    ckpt = resolve_checkpoint(method)
    return BioT5PlusPredictor(ckpt), method


def main():
    ap = argparse.ArgumentParser(description="BioT5+ Compound Property Predictor & Bond Explainer")
    ap.add_argument("--method", default=None, help="l2er, anchor, derpp, ewc, er, l2er_only, or .pt path")
    ap.add_argument("--smiles", default=None, help="SMILES string for non-interactive single check")
    ap.add_argument("--save_heatmap", default=None, help="Output PNG path for 2D atom+bond heatmap")
    args = ap.parse_args()

    try:
        df_tox = pd.read_csv(find_tox21_csv())
    except FileNotFoundError:
        df_tox = None

    predictor, method_name = load_model_interactive(args.method)

    if args.smiles:
        analyze_compound(predictor, method_name, args.smiles, "Custom Compound", df_tox, args.save_heatmap)
        return

    while True:
        print("Choose an option:")
        print("  1. Enter custom chemical compound (SMILES string)")
        print("  2. Look up compound by Tox21 ID (e.g., TOX3024 or TOX108)")
        print("  3. Pick from sample compounds (Ethylestrenol, Aspirin, Caffeine, BPA)")
        print("  4. Switch BioT5+ model checkpoint")
        print("  5. Exit")
        opt = input("Option (1-5): ").strip()

        if opt == "1":
            smi = input("Enter SMILES string: ").strip()
            if smi:
                analyze_compound(predictor, method_name, smi, "Custom Compound", df_tox)
        elif opt == "2":
            if df_tox is None:
                print("tox21.csv not found locally.")
                continue
            tid = input("Enter Tox21 mol_id (e.g., TOX3024): ").strip()
            hit = df_tox[df_tox["mol_id"].astype(str).str.upper() == tid.upper()]
            if len(hit) == 0:
                print(f"No molecule found with ID '{tid}'.")
            else:
                smi = str(hit.iloc[0]["smiles"])
                analyze_compound(predictor, method_name, smi, f"Tox21 {tid.upper()}", df_tox)
        elif opt == "3":
            for i, (cname, _) in enumerate(SAMPLE_COMPOUNDS, 1):
                print(f"  {i}. {cname}")
            s_idx = input("Pick sample (1-4): ").strip()
            if s_idx.isdigit() and 1 <= int(s_idx) <= len(SAMPLE_COMPOUNDS):
                cname, smi = SAMPLE_COMPOUNDS[int(s_idx) - 1]
                analyze_compound(predictor, method_name, smi, cname, df_tox)
        elif opt == "4":
            predictor, method_name = load_model_interactive(None)
        elif opt in ("5", "q", "quit", "exit"):
            break


if __name__ == "__main__":
    main()
