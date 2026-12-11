"""Explainability (XAI) & Continual Attribution Stability for MolDeBERTa.

Computes Gradient x Input Embedding saliency and last-layer attention directly over
SMILES BPE tokens (excluding [CLS], [SEP], [PAD]), maps multi-atom SMILES tokens onto
RDKit heavy atoms/bonds, and tracks Task 0 explanation stability across tasks.
"""
import os
import re

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

SPECIAL_TOKENS = {"[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]"}
ATOM_PATTERN = re.compile(r"Cl|Br|[BCNOSPFIbcnosp]")


def _extract_smiles_span(tokens: list[str], scores: np.ndarray) -> tuple[list[str], np.ndarray]:
    keep_idx = [i for i, t in enumerate(tokens) if t not in SPECIAL_TOKENS]
    if not keep_idx:
        return tokens, scores
    return [tokens[i] for i in keep_idx], scores[keep_idx]


def token_attribution(model, encoder, smiles: str, task_id: int, device: torch.device) -> dict:
    """Compute Gradient x Input Embedding saliency and encoder attention for one SMILES."""
    was_training = model.training
    model.eval()

    inputs, canon = encoder.encode_single(smiles, device=device)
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

    grad = inputs_embeds.grad.detach()
    saliency = (grad * inputs_embeds.detach()).sum(dim=-1).abs().squeeze(0).cpu().numpy()

    if getattr(outputs, "attentions", None):
        last_attn = outputs.attentions[-1].detach().squeeze(0).mean(dim=0)
        attn_scores = last_attn.mean(dim=0).cpu().numpy()
    else:
        attn_scores = np.zeros_like(saliency)

    raw_tokens = encoder.tokenizer.convert_ids_to_tokens(input_ids.squeeze(0).tolist())
    chem_tokens, chem_sal = _extract_smiles_span(raw_tokens, saliency)
    _, chem_attn = _extract_smiles_span(raw_tokens, attn_scores)

    chem_sal_norm = chem_sal / (float(chem_sal.sum()) + 1e-12)
    chem_attn_norm = chem_attn / (float(chem_attn.sum()) + 1e-12)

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
        "smiles": canon,
        "task_id": int(task_id),
        "probability": prob,
        "verdict": "TOXIC" if prob >= 0.5 else "SAFE",
        "chem_tokens": chem_tokens,
        "saliency_vector": chem_sal_norm,
        "attention_vector": chem_attn_norm,
        "top_tokens": top_tokens,
    }


def map_tokens_to_atoms(smiles: str, chem_tokens: list[str], scores: np.ndarray) -> np.ndarray:
    """Project SMILES BPE token saliency onto RDKit heavy atoms."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.array([])
    n_atoms = mol.GetNumAtoms()
    atom_weights = np.zeros(n_atoms, dtype=float)

    atom_idx = 0
    for tok, sc in zip(chem_tokens, scores):
        clean = tok.replace("▁", "").replace("Ġ", "").strip()
        if not clean:
            continue
        matched = ATOM_PATTERN.findall(clean)
        if matched and atom_idx < n_atoms:
            take = min(len(matched), n_atoms - atom_idx)
            per_atom = float(sc) / max(take, 1)
            for _ in range(take):
                atom_weights[atom_idx] += per_atom
                atom_idx += 1
        elif atom_idx > 0:
            atom_weights[min(atom_idx - 1, n_atoms - 1)] += 0.25 * float(sc)

    if atom_weights.max() > 0:
        atom_weights = atom_weights / atom_weights.max()
    return atom_weights


def save_molecule_heatmap(smiles: str, chem_tokens: list[str], scores: np.ndarray, out_png: str,
                          title: str = "") -> bool:
    """Render an RDKit 2D structure PNG highlighting high-saliency atoms in red."""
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
    drawer.DrawMolecule(mol, highlightAtoms=highlight_atoms, highlightAtomColors=highlight_colors, legend=title)
    drawer.FinishDrawing()
    with open(out_png, "wb") as f:
        f.write(drawer.GetDrawingText())
    return True


class ExplanationTracker:
    """Tracks Task 0 chemical attribution drift after subsequent tasks."""

    def __init__(self, smiles_list: list[str], encoder, device: torch.device, top_k: int = 5):
        self.smiles_list = smiles_list
        self.encoder = encoder
        self.device = device
        self.top_k = top_k
        self.baseline = {}

    def capture_task0_baseline(self, model, task0_smiles: list[str]):
        self.baseline = {}
        for smi in task0_smiles:
            res = token_attribution(model, self.encoder, smi, task_id=0, device=self.device)
            vec = res["saliency_vector"]
            k = min(self.top_k, len(vec))
            self.baseline[smi] = (vec, set(np.argsort(-vec)[:k].tolist()))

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
            overlaps.append(float(len(base_top & cur_top) / max(len(base_top | cur_top), 1)))

        return {
            "after_task": int(after_task),
            "attr_cosine_sim": float(np.mean(cos_sims)),
            "topk_jaccard": float(np.mean(overlaps)),
        }
