"""The diagnosis: is the BiLSTM actually losing plasticity, and does the spectrum collapse?

Run this before you write a single line of method code. Prakash et al.'s whole argument is about networks
whose curvature collapses as tasks accumulate - if your model does not show that on molecules, L2-ER has
nothing to fix and you need to say so (which is itself a publishable negative result, a "does the ICML
finding transfer to sequence models on molecules" paper).

Three measurements, cheapest first:

  effective rank of the hidden activations   - falls as the layer collapses onto fewer directions
  dead unit fraction                         - units that never activate; they receive no gradient
  top Hessian eigenvalues (power iteration)  - the direct version of Prakash et al.'s Figure 1

The first two run in milliseconds. The third costs a handful of extra backward passes; it is still fine on a
laptop for a model this size, but keep n_iter small.
"""
import numpy as np
import torch

from .method import dead_unit_fraction, effective_rank


def make_probe(encode, probe_idx, device, n_hessian=0):
    """Returns a probe(learner, encode, tasks_so_far) -> dict, for engine.run_stream(probe=...)."""
    x_probe = encode(probe_idx)

    def probe(learner, _encode, tasks_so_far):
        model = learner.model
        model.eval()
        with torch.no_grad():
            model.features(x_probe.to(device))
            acts = model.hidden_activations()
        out = {}
        for name, H in acts.items():
            out[f"erank_{name}"] = effective_rank(H)
            out[f"dead_{name}"] = dead_unit_fraction(H)
        if n_hessian:
            out.update(hessian_top(learner, x_probe.to(device), len(tasks_so_far) - 1, n_iter=n_hessian))
        model.train()
        return out

    return probe


def hessian_top(learner, x, task_id, n_iter=10, seed=0):
    """Largest Hessian eigenvalue of the loss at the current weights, by power iteration on Hessian-vector
    products. Prakash et al. plot the whole spectrum; the top eigenvalue and the ratio top/mean is enough to
    show the same trend and costs ~n_iter backward passes.

    A collapsing spectrum looks like: top eigenvalue roughly flat or rising, while the bulk goes to zero -
    so track `hess_top` together with `erank_*`, not on its own.
    """
    import torch.nn.functional as F
    model = learner.model
    params = [p for p in model.parameters() if p.requires_grad]
    model.eval()
    logits = model(x, task_id)
    y = (torch.sigmoid(logits.detach()) > 0.5).float()          # self-labels: curvature of the loss surface here
    loss = F.binary_cross_entropy_with_logits(logits, y)
    g = torch.autograd.grad(loss, params, create_graph=True, allow_unused=True)
    # the heads of tasks other than this one take no part in the loss, so they have no gradient: drop them
    params = [p for p, gi in zip(params, g) if gi is not None]
    g = [gi for gi in g if gi is not None]
    torch.manual_seed(seed)
    v = [torch.randn_like(p) for p in params]
    nrm = torch.sqrt(sum((vi * vi).sum() for vi in v))
    v = [vi / nrm for vi in v]
    lam = float("nan")
    for _ in range(n_iter):
        hv = torch.autograd.grad(g, params, grad_outputs=v, retain_graph=True)
        lam = float(sum((a * b).sum() for a, b in zip(hv, v)))
        nrm = torch.sqrt(sum((h * h).sum() for h in hv)) + 1e-12
        v = [h.detach() / nrm for h in hv]
    model.train()
    return {"hess_top": lam}
