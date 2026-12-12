"""Visualizations for MolDeBERTa (2026) Continual Learning Experiments."""
import os

from biot5_plus.plots import (
    load_all_summaries,
    plot_cl_baselines,
    plot_complexity_tradeoff,
    plot_fwt_vs_erank,
    plot_xai_stability,
)


def _label_runs(runs: list[dict]) -> list[dict]:
    """Ensure Full FT and LoRA runs display distinct labels on all plots."""
    labeled = []
    for r in runs:
        copy_r = dict(r)
        cfg = dict(r.get("config", {}))
        method = cfg.get("method", r.get("_name", "unknown"))
        if str(cfg.get("fine_tuning", "")).startswith("lora"):
            cfg["method"] = f"{method} (LoRA)"
        copy_r["config"] = cfg
        labeled.append(copy_r)
    return labeled


def generate_all_plots(results_dir: str | None = None):
    if results_dir is None:
        results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    plots_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
    os.makedirs(plots_dir, exist_ok=True)
    runs = _label_runs(load_all_summaries(results_dir))
    if not runs:
        print(f"No summary.json files found in {results_dir}")
        return
    plot_fwt_vs_erank(runs, os.path.join(plots_dir, "fwt_vs_erank.png"))
    plot_cl_baselines(runs, os.path.join(plots_dir, "cl_baselines_compare.png"), model_label="MolDeBERTa (2026)")
    plot_complexity_tradeoff(runs, os.path.join(plots_dir, "complexity_tradeoff.png"))
    plot_xai_stability(runs, os.path.join(plots_dir, "xai_stability.png"))


if __name__ == "__main__":
    generate_all_plots()
