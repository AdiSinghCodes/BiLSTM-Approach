"""MolDeBERTa (2026) DeBERTaV2 Molecular Foundation Architecture & SMILES Encoder.

Uses SaeedLab/MolDeBERTa-base-123M-contrastive_mtr (bioRxiv Feb 2026, DeBERTaV2,
d_model=768, pretrained on 123M PubChem SMILES with physicochemical contrastive MTR),
while letting our Continual Learning engine drive all training, Anchor preservation,
L2-ER Effective Rank optimization, LoRA adaptation, and XAI attribution.

Variants supported via --model_name:
  * SaeedLab/MolDeBERTa-base-123M-contrastive_mtr  (default, 768-dim, 12 layers)
  * SaeedLab/MolDeBERTa-small-123M-contrastive_mtr (512-dim, 6 layers)
  * SaeedLab/MolDeBERTa-tiny-123M-contrastive_mtr  (384-dim, 3 layers, ~6.9M params)
"""
import os

os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem
from transformers import AutoConfig, AutoTokenizer, DebertaV2Model

MODEL_NAME = "SaeedLab/MolDeBERTa-base-123M-contrastive_mtr"
TINY_MODEL_NAME = "SaeedLab/MolDeBERTa-tiny-123M-contrastive_mtr"


def canonicalize_smiles(smiles: str) -> str:
    """Return canonical RDKit SMILES when valid, otherwise return raw string."""
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else smiles


class MolDeBERTaEncoder:
    """Pre-tokenizes SMILES strings once into RAM using MolDeBERTa's BPE tokenizer."""

    def __init__(self, smiles_list, model_name: str = MODEL_NAME, max_len: int | None = 128):
        self.model_name = model_name
        cfg = AutoConfig.from_pretrained(model_name)
        max_pos = int(getattr(cfg, "max_position_embeddings", 128))
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.smiles_list = [canonicalize_smiles(str(s)) for s in smiles_list]

        raw_lens = [
            len(self.tokenizer.encode(s, truncation=False))
            for s in self.smiles_list[:min(1000, len(self.smiles_list))]
        ]
        cap = min(max_len or max_pos, max_pos)
        self.max_len = int(min(max(int(np.percentile(raw_lens, 99)) + 4, 32), cap))

        encoded = self.tokenizer(
            self.smiles_list,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        self.input_ids = encoded["input_ids"]
        self.attention_mask = encoded["attention_mask"]
        trunc_pct = float((np.asarray(raw_lens) > self.max_len).mean() * 100)
        print(f"[MolDeBERTa Tokenizer] {len(smiles_list):,} canonical SMILES | "
              f"max_len={self.max_len} | truncated~{trunc_pct:.1f}%")

    def __call__(self, indices, device=None) -> dict:
        idx = torch.as_tensor(indices, dtype=torch.long)
        ids = self.input_ids[idx]
        mask = self.attention_mask[idx]
        max_b = max(int(mask.sum(dim=1).max().item()), 1)
        out = {"input_ids": ids[:, :max_b], "attention_mask": mask[:, :max_b]}
        if device is not None:
            out = {k: v.to(device) for k, v in out.items()}
        return out

    def encode_single(self, smiles: str, device=None) -> tuple[dict, str]:
        canon = canonicalize_smiles(smiles)
        enc = self.tokenizer(
            canon, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt"
        )
        if device is not None:
            enc = {k: v.to(device) for k, v in enc.items()}
        return enc, canon


class MolDeBERTaMolecule(nn.Module):
    """MolDeBERTa DebertaV2Model -> Masked Mean Pool -> Shared MLP -> Per-Task Heads."""

    def __init__(self, n_tasks: int, pretrained_model: str = MODEL_NAME, mlp_dim: int = 256,
                 dropout: float = 0.1, use_lora: bool = False, lora_r: int = 8, lora_alpha: int = 16):
        super().__init__()
        self.pretrained_model = pretrained_model
        self.use_lora = use_lora
        try:
            self.encoder = DebertaV2Model.from_pretrained(pretrained_model, attn_implementation="eager")
        except TypeError:
            self.encoder = DebertaV2Model.from_pretrained(pretrained_model)
        self.d_model = int(self.encoder.config.hidden_size)

        if use_lora:
            try:
                from peft import LoraConfig, TaskType, get_peft_model
            except ImportError as exc:
                raise ImportError("Package 'peft' is required for --lora. Install via: pip install peft") from exc

            lora_cfg = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                inference_mode=False,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=dropout,
                target_modules=["query_proj", "value_proj"],
            )
            self.encoder = get_peft_model(self.encoder, lora_cfg)

        self.mlp = nn.Sequential(
            nn.Linear(self.d_model, mlp_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.heads = nn.ModuleList([nn.Linear(mlp_dim, 1) for _ in range(n_tasks)])
        self.mlp_dim = mlp_dim
        self._last = {}

    def _pool_hidden(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.float().unsqueeze(-1)
        return (last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

    def features(self, batch_or_ids, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        if isinstance(batch_or_ids, dict):
            input_ids = batch_or_ids["input_ids"]
            attention_mask = batch_or_ids["attention_mask"]
        else:
            input_ids = batch_or_ids

        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self._pool_hidden(outputs.last_hidden_state, attention_mask)
        f = self.mlp(pooled)
        self._last = {"encoder": pooled.detach(), "mlp": f.detach()}
        return f

    def features_from_embeds(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor,
                             output_attentions: bool = False):
        """Pass non-leaf cloned embeddings (DebertaV2 adds position embeddings in-place)."""
        outputs = self.encoder(
            inputs_embeds=inputs_embeds.clone(),
            attention_mask=attention_mask,
            output_attentions=output_attentions,
        )
        pooled = self._pool_hidden(outputs.last_hidden_state, attention_mask)
        f = self.mlp(pooled)
        return f, outputs

    def forward(self, batch_or_ids, task_id: int, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        feats = self.features(batch_or_ids, attention_mask=attention_mask)
        return self.heads[task_id](feats).squeeze(-1)

    def hidden_activations(self) -> dict:
        return {k: v for k, v in self._last.items()}
