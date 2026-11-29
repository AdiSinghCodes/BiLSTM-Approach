"""Embedding -> BiLSTM -> per-task head.

Multi-head (task-incremental) by default: one small linear head per task, so a new task cannot overwrite an
older task's output layer. Forgetting then happens in the shared BiLSTM, which is what you want to study -
with a single shared head you cannot tell the two apart.

The model returns hidden features as well as logits, because both the effective-rank probe and the L2-ER
penalty need the layer activations, not only the prediction.
"""
import torch
import torch.nn as nn


class BiLSTMMolecule(nn.Module):
    def __init__(self, vocab_size, n_tasks, emb_dim=64, hidden=128, layers=1, dropout=0.1, mlp_dim=128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.mlp = nn.Sequential(nn.Linear(2 * hidden, mlp_dim), nn.ReLU(), nn.Dropout(dropout))
        self.heads = nn.ModuleList([nn.Linear(mlp_dim, 1) for _ in range(n_tasks)])
        self._last = {}

    def features(self, x):
        mask = (x != 0).float().unsqueeze(-1)
        h, _ = self.lstm(self.emb(x))
        pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1)     # mean over real tokens only, never over padding
        f = self.mlp(pooled)
        # detached on purpose: this is for measurement only, and holding the graph here would both leak
        # memory and break deepcopy of the model. The L2-ER penalty re-runs its own forward pass.
        self._last = {"pooled": pooled.detach(), "mlp": f.detach()}
        return f

    def forward(self, x, task_id):
        return self.heads[task_id](self.features(x)).squeeze(-1)

    def hidden_activations(self):
        """The dense-layer activations of the most recent forward pass, newest first.
        Prakash et al. collect exactly these to compute effective rank (they exclude conv layers; here the
        dense layers are the pooled BiLSTM output and the MLP output)."""
        return {k: v for k, v in self._last.items()}

