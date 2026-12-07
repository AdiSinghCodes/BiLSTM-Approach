"""Explainability (XAI) & Continual Attribution Drift for BioT5+ LLM.

Provides two levels of interpretability:
  1. Chemical Saliency (Why did BioT5+ predict Toxic vs. Safe?):
       * Gradient x Input Embedding attribution over <bom> SELFIES <eom> tokens
       * Transformer encoder last-layer Self-Attention scores
       * Optional 2D RDKit molecule heatmap highlighting key functional groups
  2. Continual Learning Explanation Stability (Did the LLM forget which atoms matter?):
       * Captures Task 0 attribution profiles on fixed probe molecules after Task 0
       * Measures Cosine Similarity and Top-k Token Overlap after subsequent tasks
"""
import os
import re

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D


def _extract_chem_span(tokens: list[str], scores: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Keep only molecular SELFIES tokens strictly between <bom> and <eom>."""
    start, end = 0, len(tokens)
    for i, t in enumerate(tokens):
        if "<bom>" in t:
            start = i + 1
        elif "<eom>" in t:
            end = i
            break
    if start >= end:
        return tokens, scores
    return tokens[start:end], scores[start:end]


def token_attribution(model, encoder, smiles: str, task_id: int, device: torch.device) -> dict:
    """Compute Gradient x Input Embedding saliency and last-layer attention for a molecule."""
    was_training = model.training
    model.eval()

    inputs, prompt, sel = encoder.encode_single(smiles, device=device)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    emb_layer = model.encoder.get_input_embeddings()
    inputs_embeds = emb_layer(input_ids).detach().clone().requires_grad_(True)

    feats, outputs = model.features_from_embeds(
        inputs_embeds=inputs_embeds, attention_mask=attention_mask, output_attentions=True
    )
    logit = model.heads[task_id](feats).squeeze(-1)
    prob = float(torch.sigmoid(logit).detach().item())

    model.zero_grad(set_to_none=True)
    logit.backward()

    # Gradient x Input attribution magnitude per token
    grad = inputs_embeds.grad.detach()
    saliency = (grad * inputs_embeds.detach()).sum(dim=-1).abs().squeeze(0).cpu().numpy()

    # Last-layer encoder attention averaged over heads and query positions
    if getattr(outputs, "attentions", None):
        last_attn = outputs.attentions[-1].detach().squeeze(0).mean(dim=0)  # (seq, seq)
        attn_scores = last_attn.mean(dim=0).cpu().numpy()
    else:
        attn_scores = np.zeros_like(saliency)

    raw_tokens = encoder.tokenizer.convert_ids_to_tokens(input_ids.squeeze(0).tolist())
    chem_tokens, chem_sal = _extract_chem_span(raw_tokens, saliency)
    _, chem_attn = _extract_chem_span(raw_tokens, attn_scores)

    # Normalize attribution vector
    sal_sum = float(chem_sal.sum()) + 1e-12
    chem_sal_norm = chem_sal / sal_sum

    attn_sum = float(chem_attn.sum()) + 1e-12
    chem_attn_norm = chem_attn / attn_sum

    # Top influential chemical tokens
    top_idx = np.argsort(-chem_sal_norm)[:8]
    top_tokens = [
        {
            "token": chem_tokens[int(idx)],
            "position": int(idx),
            "saliency": float(chem_sal_norm[int(idx)]),
            "attention": float(chem_attn_norm[int(idx)]),
        }
        for idx in top_idx
    ]

    model.zero_grad(set_to_none=True)
    if was_training:
        model.train()

    return {
        "smiles": smiles,
        "selfies": sel,
        "task_id": int(task_id),
        "probability": prob,
        "verdict": "TOXIC" if prob >= 0.5 else "SAFE",
        "chem_tokens": chem_tokens,
        "saliency_vector": chem_sal_norm,
        "attention_vector": chem_attn_norm,
        "top_tokens": top_tokens,
    }


def map_tokens_to_atoms(smiles: str, chem_tokens: list[str], scores: np.ndarray) -> np.ndarray:
    """Heuristically project SELFIES token saliency onto RDKit heavy atoms for visualization."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.array([])
    n_atoms = mol.GetNumAtoms()
    atom_weights = np.zeros(n_atoms, dtype=float)

    # Match atom-bearing bracket tokens (exclude Branch / Ring grammar tokens)
    atom_idx = 0
    for tok, sc in zip(chem_tokens, scores):
        clean = tok.replace("▁", "").strip()
        if not clean:
            continue
        if "Branch" in clean or "Ring" in clean:
            continue
        if re.search(r"[BCNOSPFIbcnosp]|Cl|Br", clean) and atom_idx < n_atoms:
            atom_weights[atom_idx] += float(sc)
            atom_idx += 1
        elif atom_idx > 0:
            atom_weights[min(atom_idx - 1, n_atoms - 1)] += 0.25 * float(sc)

    if atom_weights.max() > 0:
        atom_weights = atom_weights / atom_weights.max()
    return atom_weights


def save_molecule_heatmap(smiles: str, chem_tokens: list[str], scores: np.ndarray, out_png: str,
                          title: str = "") -> bool:
    """Render an RDKit 2D molecular structure PNG highlighting high-saliency atoms in red."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    atom_w = map_tokens_to_atoms(smiles, chem_tokens, scores)
    if len(atom_w) == 0:
        return False

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    highlight_atoms = [int(i) for i, w in enumerate(atom_w) if w > 0.2]
    highlight_colors = {
        int(i): (1.0, float(1.0 - 0.75 * atom_w[i]), float(1.0 - 0.75 * atom_w[i]))
        for i in highlight_atoms
    }
    drawer = rdMolDraw2D.MolDraw2DCairo(500, 350)
    drawer.DrawMolecule(
        mol,
        highlightAtoms=highlight_atoms,
        highlightAtomColors=highlight_colors,
        legend=title,
    )
    drawer.FinishDrawing()
    with open(out_png, "wb") as f:
        f.write(drawer.GetDrawingText())
    return True


class ExplanationTracker:
    """Tracks whether Continual Learning preserves Task 0 chemical attributions over time."""

    def __init__(self, smiles_list: list[str], encoder, device: torch.device, top_k: int = 5):
        self.smiles_list = smiles_list
        self.encoder = encoder
        self.device = device
        self.top_k = top_k
        self.baseline = {}  # {smiles: (saliency_vec, top_k_set)}

    def capture_task0_baseline(self, model, task0_smiles: list[str]):
        self.baseline = {}
        for smi in task0_smiles:
            res = token_attribution(model, self.encoder, smi, task_id=0, device=self.device)
            vec = res["saliency_vector"]
            k = min(self.top_k, len(vec))
            top_idx = set(np.argsort(-vec)[:k].tolist())
            self.baseline[smi] = (vec, top_idx)

    def measure_consistency(self, model, after_task: int) -> dict:
        if not self.baseline:
            return {}
        cos_sims, overlaps = [], []
        for smi, (base_vec, base_top) in self.baseline.items():
            res = token_attribution(model, self.encoder, smi, task_id=0, device=self.device)
            cur_vec = res["saliency_vector"]
            n = min(len(base_vec), len(cur_vec))
            b, c = base_vec[:n], cur_vec[:n]
            denom = (np.linalg.norm(b) * np.linalg.norm(c)) + 1e-12
            cos_sims.append(float(np.dot(b, c) / denom))

            k = min(self.top_k, len(cur_vec))
            cur_top = set(np.argsort(-cur_vec)[:k].tolist())
            union = len(base_top | cur_top)
            overlaps.append(float(len(base_top & cur_top) / max(union, 1)))

        return {
            "after_task": int(after_task),
            "attr_cosine_sim": float(np.mean(cos_sims)),
            "topk_jaccard": float(np.mean(overlaps)),
        }
