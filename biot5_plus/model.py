"""BioT5+ Biomolecular LLM Architecture & SELFIES Prompt Encoder.

Uses QizhiPei/biot5-plus-base (ACL 2024, T5 Encoder backbone, d_model=768)
pre-trained across SELFIES, IUPAC nomenclature, and biological text, while stripping
away HuggingFace's default Trainer/generation loop so our Continual Learning engine
drives all training, regularization, optimization, and explainability.

Supports:
  * Full Fine-Tuning of the T5 Encoder + MLP + task heads
  * LoRA parameter-efficient fine-tuning (--lora) via PEFT for ablation studies
  * Embedding-level forward pass (features_from_embeds) for XAI saliency attribution
"""
import os

# Force pure PyTorch backend before importing transformers
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem
from transformers import AutoTokenizer, T5EncoderModel

MODEL_NAME = "QizhiPei/biot5-plus-base"


def smiles_to_selfies_prompt(smiles: str, task_prompt: str = "Assess molecular toxicity") -> tuple[str, str]:
    """Convert SMILES -> canonical RDKit SMILES -> SELFIES wrapped in BioT5+ tags."""
    try:
        import selfies as sf
    except ImportError as exc:
        raise ImportError(
            "Package 'selfies' is required for BioT5+. Install via: pip install selfies"
        ) from exc

    mol = Chem.MolFromSmiles(smiles)
    canon = Chem.MolToSmiles(mol) if mol is not None else smiles
    try:
        sel = sf.encoder(canon)
        if not sel:
            sel = smiles
    except Exception:
        sel = smiles
    prompt = f"Definition: {task_prompt}.\n\nInput: <bom>{sel}<eom>\nOutput:"
    return prompt, sel


class BioT5PlusEncoder:
    """Pre-tokenizes all molecules into BioT5+ SELFIES prompts once in RAM."""

    def __init__(self, smiles_list, model_name: str = MODEL_NAME, max_len: int | None = 192,
                 task_prompt: str = "Assess molecular toxicity"):
        self.model_name = model_name
        self.task_prompt = task_prompt
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        prompts, selfies_list = [], []
        for s in smiles_list:
            p, sel = smiles_to_selfies_prompt(str(s), task_prompt=task_prompt)
            prompts.append(p)
            selfies_list.append(sel)

        self.prompts = prompts
        self.selfies_list = selfies_list

        # Determine adaptive sequence length (99th percentile capped at max_len)
        raw_lens = [len(self.tokenizer.encode(p, truncation=False)) for p in prompts[:min(1000, len(prompts))]]
        cap = max_len or 256
        self.max_len = int(min(max(int(np.percentile(raw_lens, 99)) + 4, 32), cap))

        encoded = self.tokenizer(
            prompts,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        self.input_ids = encoded["input_ids"]
        self.attention_mask = encoded["attention_mask"]
        trunc_pct = float((np.asarray(raw_lens) > self.max_len).mean() * 100)
        print(f"[BioT5+ Tokenizer] {len(smiles_list):,} molecules -> SELFIES prompts | max_len={self.max_len} | truncated~{trunc_pct:.1f}%")

    def __call__(self, indices, device=None) -> dict:
        idx = torch.as_tensor(indices, dtype=torch.long)
        ids = self.input_ids[idx]
        mask = self.attention_mask[idx]
        # Dynamic batch trimming: avoid computing attention over unused pad tokens
        max_b = max(int(mask.sum(dim=1).max().item()), 1)
        ids = ids[:, :max_b]
        mask = mask[:, :max_b]
        out = {"input_ids": ids, "attention_mask": mask}
        if device is not None:
            out = {k: v.to(device) for k, v in out.items()}
        return out

    def encode_single(self, smiles: str, device=None) -> tuple[dict, str, str]:
        prompt, sel = smiles_to_selfies_prompt(smiles, task_prompt=self.task_prompt)
        enc = self.tokenizer(
            prompt, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt"
        )
        if device is not None:
            enc = {k: v.to(device) for k, v in enc.items()}
        return enc, prompt, sel


class BioT5PlusMolecule(nn.Module):
    """BioT5+ T5EncoderModel (d_model=768) -> Masked Mean Pool -> MLP -> per-task heads.

    Supports both Full Fine-Tuning and LoRA adapter mode for complexity & forgetting ablations.
    """

    def __init__(self, n_tasks: int, pretrained_model: str = MODEL_NAME, mlp_dim: int = 256,
                 dropout: float = 0.1, use_lora: bool = False, lora_r: int = 8, lora_alpha: int = 16):
        super().__init__()
        self.pretrained_model = pretrained_model
        self.use_lora = use_lora
        try:
            self.encoder = T5EncoderModel.from_pretrained(pretrained_model, attn_implementation="eager")
        except TypeError:
            self.encoder = T5EncoderModel.from_pretrained(pretrained_model)
        self.d_model = int(self.encoder.config.d_model)  # 768 for BioT5+-base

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
                target_modules=["q", "v"],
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
        """Compute pooled BioT5+ representation + shared MLP features."""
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
        """Embedding-space forward pass used by XAI gradient saliency and attention extraction."""
        outputs = self.encoder(
            inputs_embeds=inputs_embeds,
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
