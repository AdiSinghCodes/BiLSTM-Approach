"""Computational & Memory Complexity Profiler for Continual Learning Baselines.

Automatically tracks:
  * Total parameters vs. Trainable parameters (Full FT vs. LoRA)
  * Wall-clock training time (total minutes & seconds/epoch)
  * Peak GPU VRAM allocated (MB) via torch.cuda.max_memory_allocated()
  * Auxiliary CL memory footprint (MB) (Fisher dicts, Anchor snapshots, Replay buffers)
  * Theoretical Big-O time & space complexity summary per method
"""
import time
import numpy as np
import torch


THEORETICAL_COMPLEXITY = {
    "plain": {
        "time_per_step": "O(F + B)  [1 forward + 1 backward]",
        "time_task_boundary": "O(1)",
        "extra_space": "O(1)  [0 extra tensors]",
    },
    "ewc": {
        "time_per_step": "O(F + B + |theta|)",
        "time_task_boundary": "O(N_fisher * (F + B))  [Fisher diagonal pass]",
        "extra_space": "O(2 * |theta|)  [Fisher diag + old params]",
    },
    "anchor": {
        "time_per_step": "O(F + B + K * D)  [reuses encoder features for K old heads]",
        "time_task_boundary": "O(N_anc * F)  [frozen teacher snapshot pass]",
        "extra_space": "O(N_anc * T)  [cached teacher logits]",
    },
    "er": {
        "time_per_step": "O(2 * (F + B))  [new batch + replay batch]",
        "time_task_boundary": "O(1)",
        "extra_space": "O(M * L)  [reservoir buffer of M tokenized molecules]",
    },
    "derpp": {
        "time_per_step": "O(2 * (F + B) + M_b)  [new batch + replay labels & dark logits]",
        "time_task_boundary": "O(1)",
        "extra_space": "O(M * (L + T))  [reservoir molecules + dark logits]",
    },
    "l2er_only": {
        "time_per_step": "O(F + B) + (1/U) * O(F_buf + B_buf + B_m * D^2)  [SVD every U steps]",
        "time_task_boundary": "O(1)",
        "extra_space": "O(U * B)  [buffered input indices]",
    },
    "l2er": {
        "time_per_step": "O(F + B + K*D) + (1/U) * O(F_buf + B_buf + B_m * D^2)",
        "time_task_boundary": "O(N_anc * F)",
        "extra_space": "O(N_anc * T + U * B)  [anchor logits + index buffer]",
    },
    "shrink_perturb": {
        "time_per_step": "O(F + B)",
        "time_task_boundary": "O(|theta|)  [shrink & perturb weights at task switch]",
        "extra_space": "O(1)",
    },
}


class ComplexityTracker:
    """Profiles runtime, GPU VRAM, parameter counts, and auxiliary CL memory."""

    def __init__(self, method_name: str, model: torch.nn.Module, device: torch.device):
        self.method_name = method_name
        self.device = device
        self.total_params = int(sum(p.numel() for p in model.parameters()))
        self.trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        self.task_times_sec = []
        self.total_steps = 0
        self._t_stream_start = None
        self._t_task_start = None
        self.peak_vram_mb = 0.0
        self.aux_memory_mb = 0.0

    def start_stream(self):
        self._t_stream_start = time.time()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def start_task(self):
        self._t_task_start = time.time()

    def end_task(self, steps_taken: int, learner=None):
        elapsed = time.time() - self._t_task_start if self._t_task_start else 0.0
        self.task_times_sec.append(float(elapsed))
        self.total_steps += int(steps_taken)
        if self.device.type == "cuda":
            vram = torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
            self.peak_vram_mb = max(self.peak_vram_mb, float(vram))
        if learner is not None and hasattr(learner, "aux_memory_bytes"):
            self.aux_memory_mb = max(self.aux_memory_mb, learner.aux_memory_bytes() / (1024 ** 2))

    def finish(self) -> dict:
        total_sec = time.time() - self._t_stream_start if self._t_stream_start else sum(self.task_times_sec)
        theo = THEORETICAL_COMPLEXITY.get(self.method_name, {})
        return {
            "method": self.method_name,
            "total_params": self.total_params,
            "trainable_params": self.trainable_params,
            "trainable_pct": float(100.0 * self.trainable_params / max(self.total_params, 1)),
            "total_time_sec": float(total_sec),
            "total_time_min": float(total_sec / 60.0),
            "avg_sec_per_task": float(np.mean(self.task_times_sec)) if self.task_times_sec else 0.0,
            "ms_per_step": float(1000.0 * total_sec / max(self.total_steps, 1)),
            "total_steps": int(self.total_steps),
            "peak_vram_mb": float(self.peak_vram_mb),
            "aux_cl_memory_mb": float(self.aux_memory_mb),
            "theoretical_time_per_step": theo.get("time_per_step", "N/A"),
            "theoretical_task_boundary": theo.get("time_task_boundary", "N/A"),
            "theoretical_extra_space": theo.get("extra_space", "N/A"),
        }
