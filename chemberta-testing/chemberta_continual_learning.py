"""Continual Learning for ChemBERTa: Anchor Regularization + L2-ER (Effective Rank).

This file integrates our custom continual learning logic directly with the ChemBERTa Transformer backbone:
1. ChemBERTaMolecule: Pre-trained Transformer backbone + task-incremental linear heads
2. Anchor Regularization: Preserves geometric feature representations of prior tasks (eliminating catastrophic forgetting)
3. L2-ER (Effective Rank Regularizer): Decoupled SVD-entropy gradient updates on Transformer layers (preventing loss of plasticity)
4. Continual Evaluation Matrix: R[i][j] tracking ACC, BWT, FWT, and representation rank probes
"""

import os
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

# Environment setup
os.environ["USE_TORCH"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

MODEL_NAME = "DeepChem/ChemBERTa-77M-MLM"


# ============================================================================
# 1. ARCHITECTURE: ChemBERTa Backbone + Custom Multi-Head Output
# ============================================================================

class ChemBERTaMolecule(nn.Module):
    """ChemBERTa Transformer backbone wrapped with task-incremental linear heads.
    
    Excludes all default HuggingFace trainer/loss logic. We extract raw hidden
    representations to drive our custom Anchor and L2-ER regularization.
    """
    def __init__(self, n_tasks: int, pretrained_model: str = MODEL_NAME, dropout: float = 0.1):
        super().__init__()
        # Borrow solely the pretrained Transformer weights
        self.transformer = AutoModel.from_pretrained(pretrained_model)
        hidden_dim = self.transformer.config.hidden_size  # 384 for ChemBERTa-77M

        self.dropout = nn.Dropout(dropout)
        # Dedicated linear head per task (task-incremental continual learning)
        self.heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(n_tasks)])
        
        # Buffer to capture internal activations for our L2-ER effective rank calculation
        self._last = {}

    def features(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        """Pass inputs through ChemBERTa and extract [CLS] pooled representations."""
        outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)
        # Sequence of hidden states: (batch_size, seq_len, 384)
        hidden = outputs.last_hidden_state
        # [CLS] representation at index 0
        cls_rep = hidden[:, 0, :]
        f = self.dropout(cls_rep)
        
        # Store detached activations for effective rank probe
        self._last = {"cls": cls_rep.detach(), "features": f.detach()}
        return f

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, task_id: int):
        """Forward pass through Transformer and the specific task head."""
        feats = self.features(input_ids, attention_mask)
        return self.heads[task_id](feats).squeeze(-1)

    def hidden_activations(self):
        """Expose dense activations for the Effective Rank regularizer and probes."""
        return {k: v for k, v in self._last.items()}


# ============================================================================
# 2. MATHEMATICAL CORE: Diwfferentiable Effective Rank via SVD Entropy
# ============================================================================

def effective_rank_torch(A: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Computes differentiable Effective Rank of activation matrix A in R^{B x D}.
    
    Singular values s_i are normalized into a probability distribution p_i.
    Effective Rank is exp(Entropy(p)).
    Maximizing this prevents Spectral Collapse and preserves plasticity.
    """
    if A.dim() != 2:
        A = A.reshape(A.size(0), -1)
    
    # Center the activations
    A_centered = A - A.mean(dim=0, keepdim=True)
    
    # Singular Value Decomposition (SVD)
    try:
        S = torch.linalg.svdvals(A_centered)
    except Exception:
        # Fallback via covariance eigenvalues if SVD fails to converge
        cov = torch.matmul(A_centered.T, A_centered) / (A_centered.size(0) - 1 + eps)
        evals = torch.linalg.eigvalsh(cov).clamp(min=eps)
        S = torch.sqrt(evals)

    s_sum = S.sum()
    if s_sum < eps:
        return torch.tensor(1.0, device=A.device)

    # Convert singular values to probability distribution
    p = S / s_sum
    p = p[p > eps]
    
    # Shannon entropy: H(p) = -sum(p * log(p))
    entropy = -torch.sum(p * torch.log(p + eps))
    
    # Effective Rank: exp(H(p))
    return torch.exp(entropy)


# ============================================================================
# 3. OUR CONTINUAL LEARNING REGULARIZERS (Anchor Loss + L2-ER Step)
# ============================================================================

class ChemBERTaContinualLearner:
    """Our full continual learning engine wrapping the ChemBERTa model.
    
    Replaces all default optimization with:
    - Anchor Regularization (L_preserve) to eliminate Catastrophic Forgetting
    - Decoupled L2-ER Gradient Ascent to eliminate Loss of Plasticity
    """
    def __init__(self, model: ChemBERTaMolecule, device: torch.device,
                 lr: float = 1e-4, weight_decay: float = 1e-4,
                 lam: float = 1.0, beta: float = 1e-4, erank_interval: int = 50,
                 n_anchors_per_task: int = 32):
        self.model = model.to(device)
        self.device = device
        self.lam = lam                    # Anchor preservation strength
        self.beta = beta                  # L2-ER effective rank step size
        self.erank_interval = erank_interval
        self.n_anchors_per_task = n_anchors_per_task
        
        # Primary Task Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )

        # Continual Learning Memory Buffers
        self.anchors = {}                 # {task_id: {"input_ids": ..., "attention_mask": ..., "targets": ...}}
        self.old_feature_anchors = {}     # Cached representations of earlier tasks on anchors
        self.activation_buffer = []       # Buffers recent batch (kept on CPU) for L2-ER step
        self.step_count = 0

    # --- ANCHOR REGULARIZATION (Protects Past Knowledge) ---
    def register_anchors(self, task_id: int, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        """Selects representative anchor molecules to preserve geometry of task_id."""
        n = min(self.n_anchors_per_task, input_ids.size(0))
        idx = torch.randperm(input_ids.size(0))[:n]
        
        self.model.eval()
        with torch.no_grad():
            anc_ids = input_ids[idx].to(self.device)
            anc_mask = attention_mask[idx].to(self.device)
            features = self.model.features(anc_ids, anc_mask).detach()
            logits = self.model.heads[task_id](features).squeeze(-1).detach()

        self.anchors[task_id] = {"input_ids": anc_ids, "attention_mask": anc_mask, "logits": logits}
        self.old_feature_anchors[task_id] = features
        self.model.train()

    def anchor_loss(self) -> torch.Tensor:
        """Computes L_preserve drift penalty over stored anchors across all past tasks."""
        if not self.anchors:
            return torch.zeros((), device=self.device)

        loss = torch.tensor(0.0, device=self.device)
        for task_id, data in self.anchors.items():
            # Single forward pass for both features and logits
            curr_feats = self.model.features(data["input_ids"], data["attention_mask"])
            curr_logits = self.model.heads[task_id](curr_feats).squeeze(-1)
            
            # Penalize deviation from original prediction on anchors
            loss = loss + F.mse_loss(curr_logits, data["logits"])
            # Penalize representation drift in feature space
            loss = loss + F.mse_loss(curr_feats, self.old_feature_anchors[task_id])

        return self.lam * loss

    # --- L2-ER REGULARIZATION (Maximizes Plasticity / Effective Rank) ---
    def collect_for_erank(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        """Buffer latest batch on CPU to prevent GPU VRAM accumulation."""
        if self.beta > 0:
            # Store at most 64 samples on CPU
            n = min(64, input_ids.size(0))
            self.activation_buffer = [(input_ids[:n].detach().cpu(), attention_mask[:n].detach().cpu())]

    def erank_step(self):
        """Performs decoupled gradient ascent on Effective Rank across buffered representations."""
        if self.beta <= 0 or not self.activation_buffer:
            return

        all_ids = self.activation_buffer[0][0].to(self.device)
        all_mask = self.activation_buffer[0][1].to(self.device)
        self.activation_buffer.clear()

        # Recompute features with gradients enabled
        feats = self.model.features(all_ids, all_mask)
        erank = effective_rank_torch(feats)

        # Maximize effective rank: Loss = -erank
        erank_loss = -erank
        
        # Target Transformer encoder parameters
        transformer_params = [p for p in self.model.transformer.parameters() if p.requires_grad]
        grads = torch.autograd.grad(erank_loss, transformer_params, retain_graph=False, allow_unused=True)

        # Apply decoupled gradient update: theta = theta - beta * grad
        with torch.no_grad():
            for p, g in zip(transformer_params, grads):
                if g is not None:
                    p.add_(g, alpha=-self.beta)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- STEP HOOKS ---
    def training_step(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                      labels: torch.Tensor, task_id: int) -> float:
        """Executes one complete continual learning step with our joint loss."""
        self.model.train()
        self.optimizer.zero_grad()

        # 1. Main task classification loss (Binary Cross Entropy)
        logits = self.model(input_ids, attention_mask, task_id)
        task_loss = F.binary_cross_entropy_with_logits(logits, labels.float())

        # 2. Add our Anchor preservation loss
        pres_loss = self.anchor_loss()
        total_loss = task_loss + pres_loss

        # 3. Backward pass & task optimizer step
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
        self.optimizer.step()

        # 4. Buffer for Effective Rank
        self.collect_for_erank(input_ids, attention_mask)
        self.step_count += 1

        # 5. Periodic decoupled L2-ER step
        if self.step_count % self.erank_interval == 0:
            self.erank_step()

        return float(total_loss.detach())
