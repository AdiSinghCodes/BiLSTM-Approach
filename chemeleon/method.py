"""Continual Learning Methods for CheMeleon: Plain, Anchor (L_preserve), and L2-ER.

Implements our exact continual learning logic cleanly decoupled from Chemprop's trainer:
  1. PlainLearner   - Baseline sequential training without forgetting or plasticity protection.
  2. AnchorLearner  - Memory Preservation (L_preserve): penalizes logit drift on earlier task heads
                      using a frozen teacher snapshot at task boundaries (prevents Catastrophic Forgetting).
  3. L2ERLearner    - Full Proposed Method combining:
                        * Anchor Preservation (Stability)
                        * L2 Weight Regularization (via decoupled AdamW weight_decay)
                        * Effective Rank Regularization (Plasticity via decoupled SVD-entropy ascent)
"""
import copy

import numpy as np
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- Effective Rank Math
def effective_rank(H: torch.Tensor, eps: float = 1e-12) -> float:
    """Detached Effective Rank (Roy & Vetterli, 2007) for representation probing."""
    H = H.detach().float()
    if H.size(0) < 2:
        return 1.0
    H_c = H - H.mean(0, keepdim=True)
    s = torch.linalg.svdvals(H_c)
    s_sum = s.sum()
    if s_sum < eps:
        return 1.0
    p = s / s_sum
    p = p[p > eps]
    return float(torch.exp(-(p * p.log()).sum()))


def dead_unit_fraction(H: torch.Tensor, tol: float = 1e-6) -> float:
    """Fraction of units inactive across the probe batch (Prakash et al. Fig. 6)."""
    H = H.detach().float()
    return float((H.abs().max(0).values < tol).float().mean())


def effective_rank_torch(H: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Differentiable Effective Rank exp(H(p)) computed over batch x dim feature matrix.

    Maximizing this prevents Spectral Collapse in the CheMeleon D-MPNN and MLP layers,
    preserving representation plasticity across sequential molecular tasks.
    """
    H = H.float()
    if H.dim() != 2:
        H = H.reshape(H.size(0), -1)
    H_c = H - H.mean(0, keepdim=True)
    try:
        s = torch.linalg.svdvals(H_c)
    except Exception:
        # Covariance eigenvalue fallback if SVD fails on nearly-degenerate singular values
        cov = torch.matmul(H_c.T, H_c) / max(H_c.size(0) - 1, 1)
        evals = torch.linalg.eigvalsh(cov).clamp_min(eps)
        s = torch.sqrt(evals)
    s_sum = s.sum()
    if s_sum < eps:
        return torch.tensor(1.0, device=H.device)
    p = s / s_sum
    p = p.clamp_min(eps)
    return torch.exp(-(p * p.log()).sum())


# --------------------------------------------------------------------------- Base & Baseline Learners
class BaseLearner:
    """Base continual learner exposing training lifecycle hooks."""

    def __init__(self, model, device):
        self.model = model
        self.device = device
        self._encode = None

    def attach_encoder(self, encode):
        self._encode = encode
        return self

    def begin_task(self, task, task_id, tasks_so_far):
        pass

    def extra_loss(self, batch):
        return torch.zeros((), device=self.device)

    def after_step(self):
        pass

    def end_task(self, task, task_id):
        pass

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def logits(self, x, task_id):
        return self.model(x, task_id)


class PlainLearner(BaseLearner):
    """Sequential fine-tuning baseline (no continual learning regularization)."""
    pass


# --------------------------------------------------------------------------- Anchor Regularization
class AnchorLearner(BaseLearner):
    """Anchor Regularization (L_preserve) to prevent Catastrophic Forgetting.

    At the start of each new task > 0:
      - Snapshot the current model as a frozen teacher.
      - Compute and cache teacher logits across all previously learned task heads.
    During training on the new task:
      - Penalize BCE drift between current old-head logits and teacher anchor targets.

    L_total = L_task + lam * L_preserve
    """

    def __init__(self, model, device, lam: float = 1.0, anchor_max: int = 4000, seed: int = 0):
        super().__init__(model, device)
        self.lam = lam
        self.anchor_max = anchor_max
        self.seed = seed
        self.anchor_logits = None
        self._idx_lookup = {}
        self.n_old = 0

    def begin_task(self, task, task_id, tasks_so_far):
        self.n_old = task_id
        if task_id == 0 or self.lam == 0:
            self.anchor_logits = None
            self._idx_lookup = {}
            return

        rng = np.random.RandomState(self.seed + task_id)
        rows = np.arange(len(task.train_idx))
        if len(rows) > self.anchor_max:
            rows = rng.choice(rows, self.anchor_max, replace=False)

        self._idx_lookup = {int(r): k for k, r in enumerate(rows)}
        teacher = copy.deepcopy(self.model).to(self.device).eval()

        # Compute teacher logits in chunks to keep GPU memory bounded
        chunks = []
        bs = 256
        with torch.no_grad():
            for i in range(0, len(rows), bs):
                mol_idx = task.train_idx[rows[i:i + bs]]
                bmg = self._encode(mol_idx, device=self.device)
                f = teacher.features(bmg)
                logits_chunk = torch.stack([teacher.heads[j](f).squeeze(-1) for j in range(task_id)], dim=1)
                chunks.append(logits_chunk)

        self.anchor_logits = torch.cat(chunks, dim=0)
        del teacher
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def extra_loss(self, batch):
        if self.anchor_logits is None or self.n_old == 0 or self.lam == 0:
            return torch.zeros((), device=self.device)

        keep = [(k, self._idx_lookup[int(r)]) for k, r in enumerate(batch["rows"]) if int(r) in self._idx_lookup]
        if not keep:
            return torch.zeros((), device=self.device)

        bpos = [k for k, _ in keep]
        apos = [a for _, a in keep]

        # Re-use features already computed during forward pass if available, else compute on anchor subset
        if "features" in batch and batch["features"] is not None:
            f = batch["features"][bpos]
        else:
            bmg_sub = self._encode(batch["mol_idx"][bpos], device=self.device)
            f = self.model.features(bmg_sub)

        cur = torch.stack([self.model.heads[j](f).squeeze(-1) for j in range(self.n_old)], dim=1)
        tgt = torch.sigmoid(self.anchor_logits[apos])
        return self.lam * F.binary_cross_entropy_with_logits(cur, tgt)


# --------------------------------------------------------------------------- L2-ER + Anchor Learner
class L2ERLearner(AnchorLearner):
    """Anchor Regularization + L2-ER (Prakash et al., ICML 2026) on CheMeleon.

    Combines:
      1. Memory Stability: Anchor preservation loss (L_preserve) scaled by lam.
      2. L2 Regularization: Decoupled weight decay in AdamW optimizer.
      3. Plasticity Preservation: Every `interval` steps, collects buffered molecule indices,
         forwards through the shared CheMeleon encoder + MLP, computes differentiable
         Effective Rank via SVD entropy, and applies a decoupled gradient ascent step
         (step size `beta`) strictly on shared parameters (excluding task heads).
    """

    def __init__(self, model, device, lam: float = 1.0, beta: float = 1e-4,
                 interval: int = 50, buffer_steps: int = 50, max_erank_mols: int = 256,
                 anchor_max: int = 4000, seed: int = 0):
        super().__init__(model, device, lam=lam, anchor_max=anchor_max, seed=seed)
        self.beta = beta
        self.interval = interval
        self.buffer_steps = buffer_steps
        self.max_erank_mols = max_erank_mols
        self.buffers = []
        self._step = 0
        self._last_mol_idx = None

    def extra_loss(self, batch):
        if "mol_idx" in batch:
            self._last_mol_idx = np.asarray(batch["mol_idx"])
        return super().extra_loss(batch)

    def after_step(self):
        self._step += 1
        self._collect()
        if self.beta > 0 and self._step % self.interval == 0:
            self._erank_step()
            self.buffers = []

    def _collect(self):
        """Buffer recent molecule indices across steps for Effective Rank computation."""
        if self._last_mol_idx is not None:
            self.buffers.append(self._last_mol_idx)
            if len(self.buffers) > self.buffer_steps:
                self.buffers.pop(0)

    def _erank_step(self):
        """Decoupled gradient ascent step maximizing Effective Rank on shared encoder parameters."""
        if not self.buffers or self._encode is None:
            return

        mol_buf = np.concatenate(self.buffers, axis=0)
        if len(mol_buf) > self.max_erank_mols:
            # Take balanced recent window up to max_erank_mols so SVD rank > batch size artifacts are avoided
            mol_buf = mol_buf[-self.max_erank_mols:]

        bmg_buf = self._encode(mol_buf, device=self.device)
        self.model.train()
        f = self.model.features(bmg_buf)
        loss_er = -effective_rank_torch(f)

        # Update ONLY shared parameters (D-MPNN + MLP), leaving anchored task heads untouched
        shared_params = [p for name, p in self.model.named_parameters() if not name.startswith("heads")]
        grads = torch.autograd.grad(loss_er, shared_params, allow_unused=True)
        with torch.no_grad():
            for p, g in zip(shared_params, grads):
                if g is not None and not torch.isnan(g).any() and not torch.isinf(g).any():
                    p -= self.beta * g
