"""Aditya's methods.

Three learners:

  PlainLearner    - sequential training, nothing else. The baseline everything is measured against.
  AnchorLearner   - the preservation term from your slide 2: keep the model's answers on earlier tasks from
                    drifting. Written out in full, because it is your baseline, not your contribution.
                    (This is Learning-without-Forgetting with your anchor set; say so in the paper, and cite
                    Li & Hoiem 2017 - a reviewer will recognise it immediately and the comparison is fine.)
  L2ERLearner     - YOUR PART. Prakash et al.'s L2-ER on top. The two stubs below are what you implement.

Why L2-ER belongs here: your anchor term protects old answers (stability) but does nothing about the model's
ability to learn the NEXT task (plasticity). Prakash et al. show plasticity dies because the curvature
spectrum collapses, and that penalising low effective rank of the layer activations prevents it. So the two
are complementary, and "anchor + L2-ER" is a claim you can actually test with the 2x2 table in run.py.
"""
import copy

import numpy as np
import torch
import torch.nn.functional as F

from common.engine import Learner


# --------------------------------------------------------------------------- effective rank (implemented)
def effective_rank(H, eps=1e-12):
    """Effective rank of a stacked activation matrix H (N x d), Roy & Vetterli (2007).

    Take the singular values, normalise them into a distribution p_i = s_i / sum(s), and return
    exp(entropy(p)). It is between 1 and min(N, d): 1 means every molecule produces essentially the same
    direction of activation (collapse), high means the layer still spreads molecules over many directions.

    This is the quantity Prakash et al. maximise, and it is cheap enough to measure every task.
    """
    H = H.detach().float()
    s = torch.linalg.svdvals(H - H.mean(0, keepdim=True))
    p = s / (s.sum() + eps)
    p = p[p > eps]
    return float(torch.exp(-(p * p.log()).sum()))


def dead_unit_fraction(H, tol=1e-6):
    """Fraction of units that are ~never active across the batch (Prakash et al. Fig. 6 plots these next to
    effective rank; dead units and collapsed rank move together)."""
    H = H.detach().float()
    return float((H.abs().max(0).values < tol).float().mean())


# --------------------------------------------------------------------------- baselines (implemented)
class PlainLearner(Learner):
    pass


class AnchorLearner(Learner):
    """Store the model's logits on this task's molecules under the OLD heads at the start of each task,
    then penalise how far they drift while the new task trains.

    L_total = L_new + lam * L_preserve,   L_preserve = BCE(current old-head logits, sigmoid(stored logits))

    Note what this does and does not do: it anchors the heads' answers through the shared BiLSTM, so the
    encoder cannot drift in a way that changes old predictions. It costs one forward pass per task (not per
    step), because the anchors are computed once and cached.
    """

    def __init__(self, model, device, lam=1.0, anchor_max=4000, seed=0):
        super().__init__(model, device)
        self.lam = lam
        self.anchor_max = anchor_max
        self.seed = seed
        self.anchor_x = None
        self.anchor_logits = None
        self.n_old = 0

    def begin_task(self, task, task_id, tasks_so_far):
        self.n_old = task_id
        if task_id == 0:
            self.anchor_x = None
            return
        rng = np.random.RandomState(self.seed + task_id)
        rows = np.arange(len(task.train_idx))
        if len(rows) > self.anchor_max:
            rows = rng.choice(rows, self.anchor_max, replace=False)
        self._rows = rows
        self._idx_lookup = {int(r): k for k, r in enumerate(rows)}
        x = self._encode(task.train_idx[rows]).to(self.device)
        teacher = copy.deepcopy(self.model).eval()
        with torch.no_grad():
            f = teacher.features(x)
            self.anchor_logits = torch.stack([teacher.heads[j](f).squeeze(-1) for j in range(task_id)], 1)
        self.anchor_x = x
        del teacher

    def extra_loss(self, batch):
        if self.anchor_x is None or self.n_old == 0 or self.lam == 0:
            return torch.zeros((), device=self.device)
        keep = [(k, self._idx_lookup[int(r)]) for k, r in enumerate(batch["rows"]) if int(r) in self._idx_lookup]
        if not keep:
            return torch.zeros((), device=self.device)
        bpos = [k for k, _ in keep]
        apos = [a for _, a in keep]
        f = self.model.features(batch["x"][bpos])
        cur = torch.stack([self.model.heads[j](f).squeeze(-1) for j in range(self.n_old)], 1)
        tgt = torch.sigmoid(self.anchor_logits[apos])
        return self.lam * F.binary_cross_entropy_with_logits(cur, tgt)

    def attach_encoder(self, encode):
        self._encode = encode
        return self


# --------------------------------------------------------------------------- YOUR PART
class L2ERLearner(AnchorLearner):
    """L2-ER (Prakash et al., ICML 2026) on top of the anchor term.

    Their Algorithm 1, translated to this code base:

      * every step:   task loss + lambda * ||theta||^2        <- the L2 half. AdamW's weight_decay already
                      does the decoupled version of this; set cfg['weight_decay'] and say which you used.
      * every U steps: collect the hidden activations seen over the last U steps into a buffer, compute
                      L_erank = -(1/L) * sum_layers ER(stack(buffer_layer)), take ONE gradient step on it
                      with its own step size beta, then empty the buffer.

    The second gradient step is separate on purpose: it has different scale and geometry from the task
    gradient, so mixing them inside one optimiser (and inside Adam's moments) makes the effective strength
    unpredictable. Rosseau et al. make the same argument for their isometry term, which is why AdamO exists.

    What you have to write:

      1. _collect(): append this step's activations to self.buffers (detached is WRONG here - you need the
         graph only at the moment you take the ER step, so the usual trick is to re-run a forward pass over
         the buffered INPUTS at step time rather than keeping U graphs alive. Keeping the inputs costs memory
         U * batch * max_len longs; keeping the graphs will blow up your laptop.)
      2. _erank_step(): re-forward the buffered inputs, compute ER per layer with effective_rank_torch below,
         average, negate, backward, and step with lr = self.beta on the shared parameters only (not the heads
         - the heads are not where collapse happens, and stepping them moves predictions you just anchored).

    Start with U = 50 steps, beta = lr / 10, buffer the MLP layer only, and check the probe output: if
    effective rank stops falling across tasks and FWT stops going negative, it is working.
    """

    def __init__(self, model, device, lam=1.0, beta=1e-4, interval=50, buffer_steps=50,
                 layers=("mlp",), anchor_max=4000, seed=0):
        super().__init__(model, device, lam=lam, anchor_max=anchor_max, seed=seed)
        self.beta = beta
        self.interval = interval
        self.buffer_steps = buffer_steps
        self.layers = layers
        self.buffers = []
        self._step = 0
        self._last_x = None

    def extra_loss(self, batch):
        self._last_x = batch["x"].detach().cpu()
        return super().extra_loss(batch)

    def after_step(self):
        self._step += 1
        self._collect()
        if self._step % self.interval == 0:
            self._erank_step()
            self.buffers = []

    def _collect(self):
        """Keep what the next ER step needs: buffered inputs across steps."""
        if self._last_x is not None:
            self.buffers.append(self._last_x)
            if len(self.buffers) > self.buffer_steps:
                self.buffers.pop(0)

    def _erank_step(self):
        """One gradient step that MAXIMISES effective rank of the buffered activations.
        Use effective_rank_torch (differentiable), not effective_rank (which detaches)."""
        if not self.buffers:
            return
        x_buf = torch.cat(self.buffers, dim=0).to(self.device)
        self.model.train()
        if hasattr(self.model.lstm, "flatten_parameters"):
            self.model.lstm.flatten_parameters()
        f = self.model.features(x_buf)
        loss_er = -effective_rank_torch(f)
        shared_params = [p for name, p in self.model.named_parameters() if not name.startswith("heads")]
        grads = torch.autograd.grad(loss_er, shared_params)
        with torch.no_grad():
            for p, g in zip(shared_params, grads):
                if g is not None and not torch.isnan(g).any() and not torch.isinf(g).any():
                    p -= self.beta * g


def effective_rank_torch(H, eps=1e-12):
    """Differentiable effective rank - use this one inside the penalty.

    torch.linalg.svdvals has a gradient, but it is unstable when singular values are nearly equal; if you see
    NaNs, add a tiny jitter to H or switch to the eigenvalues of H^T H / N. Prakash et al. compute it on the
    stacked feature matrix over a window of steps, not on a single batch - a single batch of 32 has at most
    rank 32 and the measurement is dominated by batch size, not by collapse.
    """
    H = H.float()
    s = torch.linalg.svdvals(H - H.mean(0, keepdim=True))
    p = s / (s.sum() + eps)
    p = p.clamp_min(eps)
    return torch.exp(-(p * p.log()).sum())
