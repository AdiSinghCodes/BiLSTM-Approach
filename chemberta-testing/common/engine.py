"""The sequential training loop, the evaluation matrix, and the hooks a continual-learning method plugs into.

Nothing here knows anything about your method. You write a Learner (see aditya/method.py, dishita/method.py)
and the engine calls these hooks at the right moments:

    begin_task(task, task_id, tasks_so_far)   before the first step of a task   (store anchors, build memory)
    extra_loss(batch)                         added to the task loss every step (drift penalty, isometry penalty)
    on_backward_end()                         after loss.backward(), BEFORE optimiser.step()  (project gradients)
    after_step()                              after optimiser.step()            (decoupled isometry step, resets)
    end_task(task, task_id)                   after the last step of a task     (update stored directions)

Any hook you do not need can be left as it is - the base class does nothing.

The evaluation matrix R[i][j] is filled after every task: the model is tested on EVERY task seen so far, not
only the newest one. That matrix is what ACC / AAA / BWT / FM are computed from, so do not shortcut it.
"""
import time

import numpy as np
import torch
import torch.nn.functional as F

from .metrics import binary_metrics, cl_summary, print_matrix


class Learner:
    """Base class: a plain sequential learner with no continual-learning method at all (the 'plain' baseline).

    Subclass it and override the hooks. `model` must expose logits(x_batch, task_id) -> (B,) real values.
    """

    def __init__(self, model, device):
        self.model = model
        self.device = device

    # --- the hooks -------------------------------------------------------
    def begin_task(self, task, task_id, tasks_so_far):
        pass

    def extra_loss(self, batch):
        return torch.zeros((), device=self.device)

    def on_backward_end(self):
        pass

    def after_step(self):
        pass

    def end_task(self, task, task_id):
        pass

    # --- what the engine needs -------------------------------------------
    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def logits(self, x, task_id):
        return self.model(x, task_id)


def _batches(n, bs, shuffle, rng):
    order = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        yield order[i:i + bs]


@torch.no_grad()
def evaluate(learner, encode, task, task_id, bs=256):
    learner.model.eval()
    zs = []
    for b in _batches(len(task.test_idx), bs, False, np.random.RandomState(0)):
        x = encode(task.test_idx[b]).to(learner.device)
        zs.append(learner.logits(x, task_id).float().cpu().numpy())
    learner.model.train()
    return binary_metrics(task.test_y, np.concatenate(zs))


def train_task(learner, encode, task, task_id, tasks_so_far, cfg):
    """Train on one task. Returns the number of optimiser steps taken."""
    params = learner.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    rng = np.random.RandomState(cfg["seed"] + task_id)
    learner.begin_task(task, task_id, tasks_so_far)

    y_all = torch.tensor(task.train_y, dtype=torch.float32, device=learner.device)
    pos_w = None
    if cfg.get("pos_weight", True):
        n_pos = max(float(task.train_y.sum()), 1.0)
        pos_w = torch.tensor((len(task.train_y) - n_pos) / n_pos, device=learner.device)

    steps = 0
    for ep in range(cfg["epochs"]):
        losses = []
        for b in _batches(len(task.train_idx), cfg["batch_size"], True, rng):
            x = encode(task.train_idx[b]).to(learner.device)
            y = y_all[b]
            logits = learner.logits(x, task_id)
            loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_w)
            batch = {"x": x, "y": y, "rows": b, "logits": logits, "task_id": task_id}
            loss = loss + learner.extra_loss(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            learner.on_backward_end()
            torch.nn.utils.clip_grad_norm_(params, cfg.get("clip", 5.0))
            opt.step()
            learner.after_step()
            losses.append(float(loss.detach()))
            steps += 1
        if cfg.get("verbose", True):
            print(f"    epoch {ep + 1}/{cfg['epochs']}  loss {np.mean(losses):.4f}")
    learner.end_task(task, task_id)
    return steps


def run_stream(learner, encode, tasks, cfg, probe=None):
    """Train the tasks in order, evaluating every seen task after each one. Returns the results dict."""
    T = len(tasks)
    R, arrival, probes = {}, [], []
    t0 = time.time()
    for i, task in enumerate(tasks):
        print(f"\n[task {i}/{T - 1}] {task.name}  ({len(task.train_idx)} train molecules, "
              f"{int(task.train_y.sum())} positive)")
        train_task(learner, encode, task, i, tasks[:i], cfg)
        row = {}
        for j in range(i + 1):
            row[j] = evaluate(learner, encode, tasks[j], j, cfg.get("eval_bs", 256))
        R[i] = row
        arrival.append(row[i])
        print(f"    just learnt: AUPRC_norm {row[i]['auprc_norm']:.3f} | AUC {row[i]['auc']:.3f}"
              + ("" if i == 0 else f" | earlier tasks now: "
                 + ", ".join(f"{R[i][j]['auprc_norm']:.3f}" for j in range(i))))
        if probe is not None:
            p = probe(learner, encode, tasks[:i + 1])
            p["after_task"] = i
            probes.append(p)
            print("    probe:", {k: round(v, 4) for k, v in p.items() if k != "after_task"})

    out = {"config": cfg, "tasks": [t.name for t in tasks], "R": R, "arrival": arrival,
           "probes": probes, "minutes": (time.time() - t0) / 60.0}
    for key in ("auprc_norm", "auc"):
        out.update(cl_summary(R, arrival, T, key=key))
    print_matrix(R, tasks)
    print("\nsummary")
    for k, v in out.items():
        if k.split("_")[0] in ("ACC", "AAA", "BWT", "FM", "arrival") and isinstance(v, float):
            print(f"  {k:<22} {v: .4f}")
    return out


def run_fresh_reference(make_learner, encode, tasks, cfg):
    """Train a FRESH model on each task alone. The reference for plasticity: if the continual model's arrival
    score sits well below the fresh model's on later tasks, the model is losing the ability to learn, which is
    exactly the failure both of your base papers are about. Needed for FWT."""
    arrivals = []
    for i, task in enumerate(tasks):
        print(f"\n[fresh {i}] {task.name}")
        learner = make_learner()
        train_task(learner, encode, task, i, [], cfg)
        arrivals.append(evaluate(learner, encode, task, i, cfg.get("eval_bs", 256)))
        print(f"    fresh model: AUPRC_norm {arrivals[-1]['auprc_norm']:.3f}")
    return arrivals
