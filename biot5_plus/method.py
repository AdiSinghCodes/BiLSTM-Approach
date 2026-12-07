"""Continual Learning Methods & Baselines for BioT5+ LLM.

Implements 8 distinct continual-learning methods under one unified interface:
  1. PlainLearner              ('plain')          : Sequential fine-tuning baseline
  2. EWCLearner                ('ewc')            : Elastic Weight Consolidation (Fisher penalty)
  3. AnchorLearner             ('anchor')         : Memory Preservation / LwF (L_preserve on teacher logits)
  4. ExperienceReplayLearner   ('er')             : Reservoir Experience Replay on stored molecules
  5. DERPlusPlusLearner        ('derpp')          : Dark Experience Replay++ (replay labels + dark logits)
  6. L2ERLearner               ('l2er_only')      : L2 + Effective Rank (SVD ascent, lam=0)
  7. L2ERLearner               ('l2er')           : Proposed Anchor + L2 + Effective Rank (Stability + Plasticity)
  8. ShrinkPerturbLearner      ('shrink_perturb') : Weight shrink-and-perturb plasticity baseline
"""
import copy

import numpy as np
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- Effective Rank & Probes
def effective_rank(H: torch.Tensor, eps: float = 1e-12) -> float:
    """Detached Effective Rank (Roy & Vetterli, 2007) for representation probing."""
    H = H.detach().float()
    if H.size(0) < 2:
        return 1.0
    s = torch.linalg.svdvals(H - H.mean(0, keepdim=True))
    s_sum = s.sum()
    if s_sum < eps:
        return 1.0
    p = s / s_sum
    p = p[p > eps]
    return float(torch.exp(-(p * p.log()).sum()))


def dead_unit_fraction(H: torch.Tensor, tol: float = 1e-6) -> float:
    """Fraction of neurons inactive across a probe batch."""
    H = H.detach().float()
    return float((H.abs().max(0).values < tol).float().mean())


def effective_rank_torch(H: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Differentiable Effective Rank exp(H(p)) for L2-ER optimization."""
    with torch.amp.autocast(H.device.type, enabled=False):
        H = H.float()
        if H.dim() != 2:
            H = H.reshape(H.size(0), -1)
        H_c = H - H.mean(0, keepdim=True)
        try:
            s = torch.linalg.svdvals(H_c)
        except Exception:
            cov = torch.matmul(H_c.T, H_c) / max(H_c.size(0) - 1, 1)
            evals = torch.linalg.eigvalsh(cov).clamp_min(eps)
            s = torch.sqrt(evals)
        s_sum = s.sum()
        if s_sum < eps:
            return torch.tensor(1.0, device=H.device)
        p = (s / s_sum).clamp_min(eps)
        return torch.exp(-(p * p.log()).sum())


# --------------------------------------------------------------------------- Base & Plain
class BaseLearner:
    """Base continual learner exposing training hooks and memory profiler helper."""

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

    def aux_memory_bytes(self) -> int:
        return 0


class PlainLearner(BaseLearner):
    """Sequential fine-tuning baseline."""
    pass


# --------------------------------------------------------------------------- 1. EWC Baseline
class EWCLearner(BaseLearner):
    """Elastic Weight Consolidation (Kirkpatrick et al., 2017).

    Accumulates diagonal Fisher Information Matrix over shared trainable parameters
    after each finished task and penalizes squared parameter drift weighted by Fisher.
    """

    def __init__(self, model, device, lam: float = 100.0, fisher_max: int = 512, seed: int = 0):
        super().__init__(model, device)
        self.lam = lam
        self.fisher_max = fisher_max
        self.seed = seed
        self.fisher = {}
        self.optpar = {}

    def extra_loss(self, batch):
        if not self.fisher or self.lam == 0:
            return torch.zeros((), device=self.device)
        loss = torch.zeros((), device=self.device)
        for name, p in self.model.named_parameters():
            if p.requires_grad and name in self.fisher:
                loss = loss + (self.fisher[name] * (p - self.optpar[name]).pow(2)).sum()
        return 0.5 * self.lam * loss

    def end_task(self, task, task_id):
        if self._encode is None:
            return
        rng = np.random.RandomState(self.seed + task_id)
        n = min(self.fisher_max, len(task.train_idx))
        idx = rng.choice(len(task.train_idx), n, replace=False)

        accum = {
            name: torch.zeros_like(p, device=self.device)
            for name, p in self.model.named_parameters()
            if p.requires_grad and not name.startswith("heads")
        }

        self.model.eval()
        bs = 32
        batches_seen = 0
        for i in range(0, n, bs):
            b = idx[i:i + bs]
            enc = self._encode(task.train_idx[b], device=self.device)
            y = torch.tensor(task.train_y[b], dtype=torch.float32, device=self.device)
            self.model.zero_grad(set_to_none=True)
            logits = self.model(enc, task_id)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            loss.backward()
            for name, p in self.model.named_parameters():
                if name in accum and p.grad is not None:
                    accum[name] += p.grad.detach().pow(2)
            batches_seen += 1

        self.model.zero_grad(set_to_none=True)
        self.model.train()

        denom = max(batches_seen, 1)
        for name, p in self.model.named_parameters():
            if name in accum:
                f_val = accum[name] / denom
                if name in self.fisher:
                    self.fisher[name] = self.fisher[name] + f_val
                else:
                    self.fisher[name] = f_val
                self.optpar[name] = p.detach().clone()

    def aux_memory_bytes(self) -> int:
        total = sum(t.numel() * t.element_size() for t in self.fisher.values())
        total += sum(t.numel() * t.element_size() for t in self.optpar.values())
        return int(total)


# --------------------------------------------------------------------------- 2. Anchor / LwF
class AnchorLearner(BaseLearner):
    """Anchor Preservation Loss (L_preserve) / Learning without Forgetting.

    Caches frozen teacher logits on current task's samples at task start and
    penalizes drift on old task heads during subsequent training.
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

        chunks = []
        bs = 128
        with torch.no_grad():
            for i in range(0, len(rows), bs):
                enc = self._encode(task.train_idx[rows[i:i + bs]], device=self.device)
                f = teacher.features(enc)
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

        if "features" in batch and batch["features"] is not None:
            f = batch["features"][bpos]
        else:
            enc_sub = self._encode(batch["mol_idx"][bpos], device=self.device)
            f = self.model.features(enc_sub)

        cur = torch.stack([self.model.heads[j](f).squeeze(-1) for j in range(self.n_old)], dim=1)
        tgt = torch.sigmoid(self.anchor_logits[apos])
        return self.lam * F.binary_cross_entropy_with_logits(cur, tgt)

    def aux_memory_bytes(self) -> int:
        if self.anchor_logits is None:
            return 0
        return int(self.anchor_logits.numel() * self.anchor_logits.element_size())


# --------------------------------------------------------------------------- 3. Experience Replay (ER)
class ExperienceReplayLearner(BaseLearner):
    """Reservoir Experience Replay over past tasks' molecules and binary labels."""

    def __init__(self, model, device, replay_size: int = 500, replay_bs: int = 32,
                 lam: float = 1.0, seed: int = 0):
        super().__init__(model, device)
        self.replay_size = replay_size
        self.replay_bs = replay_bs
        self.lam = lam
        self.rng = np.random.RandomState(seed)
        self.buffer_mol_idx = []
        self.buffer_task_id = []
        self.buffer_y = []
        self.seen_total = 0

    def extra_loss(self, batch):
        if not self.buffer_mol_idx or batch.get("task_id", 0) == 0:
            return torch.zeros((), device=self.device)

        n_buf = len(self.buffer_mol_idx)
        k = min(self.replay_bs, n_buf)
        sample_idx = self.rng.choice(n_buf, k, replace=False)

        mol_idx = np.array([self.buffer_mol_idx[i] for i in sample_idx])
        tids = np.array([self.buffer_task_id[i] for i in sample_idx])
        ys = torch.tensor([self.buffer_y[i] for i in sample_idx], dtype=torch.float32, device=self.device)

        enc = self._encode(mol_idx, device=self.device)
        feats = self.model.features(enc)

        loss = torch.zeros((), device=self.device)
        unique_tids = np.unique(tids)
        for tid in unique_tids:
            mask = torch.tensor(tids == tid, device=self.device)
            logits_t = self.model.heads[int(tid)](feats[mask]).squeeze(-1)
            loss = loss + F.binary_cross_entropy_with_logits(logits_t, ys[mask])
        return self.lam * (loss / max(len(unique_tids), 1))

    def end_task(self, task, task_id):
        """Update reservoir buffer via Vitter reservoir sampling."""
        for m_idx, y_val in zip(task.train_idx, task.train_y):
            self.seen_total += 1
            if len(self.buffer_mol_idx) < self.replay_size:
                self.buffer_mol_idx.append(int(m_idx))
                self.buffer_task_id.append(int(task_id))
                self.buffer_y.append(float(y_val))
            else:
                j = self.rng.randint(0, self.seen_total)
                if j < self.replay_size:
                    self.buffer_mol_idx[j] = int(m_idx)
                    self.buffer_task_id[j] = int(task_id)
                    self.buffer_y[j] = float(y_val)

    def aux_memory_bytes(self) -> int:
        # Approx size of stored molecule indices, labels, and cached token sequences
        if not self.buffer_mol_idx or self._encode is None:
            return 0
        seq_len = int(getattr(self._encode, "max_len", 192))
        return int(len(self.buffer_mol_idx) * (seq_len * 8 + 16))


# --------------------------------------------------------------------------- 4. DER++ (Dark Experience Replay++)
class DERPlusPlusLearner(ExperienceReplayLearner):
    """Dark Experience Replay++ (Buzzega et al., 2020).

    Replays BOTH ground-truth labels AND past predicted dark logits from the reservoir buffer.
    """

    def __init__(self, model, device, replay_size: int = 500, replay_bs: int = 32,
                 lam: float = 0.5, alpha_logit: float = 0.5, seed: int = 0):
        super().__init__(model, device, replay_size=replay_size, replay_bs=replay_bs, lam=lam, seed=seed)
        self.alpha_logit = alpha_logit
        self.buffer_logits = []

    def extra_loss(self, batch):
        if not self.buffer_mol_idx or batch.get("task_id", 0) == 0:
            return torch.zeros((), device=self.device)

        n_buf = len(self.buffer_mol_idx)
        k = min(self.replay_bs, n_buf)
        sample_idx = self.rng.choice(n_buf, k, replace=False)

        mol_idx = np.array([self.buffer_mol_idx[i] for i in sample_idx])
        tids = np.array([self.buffer_task_id[i] for i in sample_idx])
        ys = torch.tensor([self.buffer_y[i] for i in sample_idx], dtype=torch.float32, device=self.device)
        z_old = torch.tensor([self.buffer_logits[i] for i in sample_idx], dtype=torch.float32, device=self.device)

        enc = self._encode(mol_idx, device=self.device)
        feats = self.model.features(enc)

        bce_loss = torch.zeros((), device=self.device)
        mse_loss = torch.zeros((), device=self.device)
        unique_tids = np.unique(tids)
        for tid in unique_tids:
            mask = torch.tensor(tids == tid, device=self.device)
            cur_z = self.model.heads[int(tid)](feats[mask]).squeeze(-1)
            bce_loss = bce_loss + F.binary_cross_entropy_with_logits(cur_z, ys[mask])
            mse_loss = mse_loss + F.mse_loss(cur_z, z_old[mask])

        n_u = max(len(unique_tids), 1)
        return self.lam * (bce_loss / n_u) + self.alpha_logit * (mse_loss / n_u)

    def end_task(self, task, task_id):
        if self._encode is None:
            return
        self.model.eval()
        all_logits = []
        bs = 128
        with torch.no_grad():
            for i in range(0, len(task.train_idx), bs):
                enc = self._encode(task.train_idx[i:i + bs], device=self.device)
                all_logits.append(self.model(enc, task_id).cpu())
        task_logits = torch.cat(all_logits, dim=0).numpy()
        self.model.train()

        for m_idx, y_val, z_val in zip(task.train_idx, task.train_y, task_logits):
            self.seen_total += 1
            if len(self.buffer_mol_idx) < self.replay_size:
                self.buffer_mol_idx.append(int(m_idx))
                self.buffer_task_id.append(int(task_id))
                self.buffer_y.append(float(y_val))
                self.buffer_logits.append(float(z_val))
            else:
                j = self.rng.randint(0, self.seen_total)
                if j < self.replay_size:
                    self.buffer_mol_idx[j] = int(m_idx)
                    self.buffer_task_id[j] = int(task_id)
                    self.buffer_y[j] = float(y_val)
                    self.buffer_logits[j] = float(z_val)


# --------------------------------------------------------------------------- 5. L2-ER + Anchor (Proposed)
class L2ERLearner(AnchorLearner):
    """Anchor Regularization + L2-ER (Prakash et al., ICML 2026) on BioT5+ LLM.

    Set lam=0.0 for 'l2er_only', or lam>0.0 for 'l2er' (Anchor + L2-ER).
    """

    def __init__(self, model, device, lam: float = 1.0, beta: float = 1e-5,
                 interval: int = 50, buffer_steps: int = 50, max_erank_mols: int = 64,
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
        if self._last_mol_idx is not None:
            self.buffers.append(self._last_mol_idx)
            if len(self.buffers) > self.buffer_steps:
                self.buffers.pop(0)

    def _erank_step(self):
        if not self.buffers or self._encode is None:
            return
        mol_buf = np.concatenate(self.buffers, axis=0)
        if len(mol_buf) > self.max_erank_mols:
            mol_buf = mol_buf[-self.max_erank_mols:]

        enc_buf = self._encode(mol_buf, device=self.device)
        self.model.train()
        f = self.model.features(enc_buf)
        loss_er = -effective_rank_torch(f)

        shared_params = [
            p for name, p in self.model.named_parameters()
            if p.requires_grad and not name.startswith("heads")
        ]
        grads = torch.autograd.grad(loss_er, shared_params, allow_unused=True)
        with torch.no_grad():
            for p, g in zip(shared_params, grads):
                if g is not None and not torch.isnan(g).any() and not torch.isinf(g).any():
                    p -= self.beta * g


# --------------------------------------------------------------------------- 6. Shrink & Perturb (Plasticity Baseline)
class ShrinkPerturbLearner(AnchorLearner):
    """Shrink & Perturb (Ash & Adams, 2020) plasticity baseline.

    At task boundaries, shrinks MLP (and LoRA/non-frozen shared weights gently)
    plus Gaussian noise to refresh saturated units while optionally keeping Anchor.
    """

    def __init__(self, model, device, lam: float = 1.0, shrink_alpha: float = 0.85,
                 noise_sigma: float = 1e-3, anchor_max: int = 4000, seed: int = 0):
        super().__init__(model, device, lam=lam, anchor_max=anchor_max, seed=seed)
        self.shrink_alpha = shrink_alpha
        self.noise_sigma = noise_sigma

    def begin_task(self, task, task_id, tasks_so_far):
        super().begin_task(task, task_id, tasks_so_far)
        if task_id == 0:
            return
        # Gently shrink & perturb projection MLP (plus LoRA weights if active) to restore plasticity
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                if not p.requires_grad or name.startswith("heads"):
                    continue
                if name.startswith("mlp") or "lora_" in name:
                    noise = torch.randn_like(p) * self.noise_sigma
                    p.mul_(self.shrink_alpha).add_(noise)
