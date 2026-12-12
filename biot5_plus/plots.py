"""Publication-Ready Visualizations for BioT5+ LLM Continual Learning.

Generates 4 key figures from saved summary.json files in biot5_plus/results/:
  1. fwt_vs_erank.png         : Dual-axis diagnostic plot (FWT & Effective Rank vs Task Index)
  2. cl_baselines_compare.png : Multi-baseline bar comparison (AUC, AUPRC_norm, BWT, FWT, FM)
  3. complexity_tradeoff.png  : Complexity vs Performance scatter (AUC & BWT vs Time / VRAM)
  4. xai_stability.png        : Continual Explanation Consistency across sequential tasks

Usage:
  python -m biot5_plus.plots
"""
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np


def load_all_summaries(results_dir: str) -> list[dict]:
    paths = sorted(glob.glob(os.path.join(results_dir, "*", "summary.json")))
    runs = []
    for p in paths:
        with open(p, "r") as f:
            d = json.load(f)
        d["_name"] = os.path.basename(os.path.dirname(p))
        runs.append(d)
    return runs


def plot_fwt_vs_erank(runs: list[dict], out_path: str):
    """Plot FWT curve alongside Effective Rank across task index to test rank-collapse coupling."""
    fig, ax1 = plt.subplots(figsize=(8, 4.8))
    ax2 = ax1.twinx()

    plotted = False
    for r in runs:
        m = r.get("metrics", {})
        probes = r.get("probes", [])
        fwt_curve = m.get("fwt_curve_AUC", [])
        if not probes or not fwt_curve or all(np.isnan(x) for x in fwt_curve[1:]):
            continue
        xs = [p["after_task"] for p in probes]
        eranks = [p.get("erank_mlp", np.nan) for p in probes]
        label = r["config"].get("method", r["_name"])

        ax1.plot(xs[1:], fwt_curve[1:], marker="o", linewidth=2, label=f"{label} FWT (left)")
        ax2.plot(xs, eranks, marker="s", linestyle="--", alpha=0.75, label=f"{label} Effective Rank (right)")
        plotted = True

    if not plotted:
        plt.close(fig)
        return

    ax1.axhline(0.0, color="gray", linestyle=":", linewidth=1)
    ax1.set_xlabel("Task Index (0 -> 4)")
    ax1.set_ylabel("Forward Transfer FWT (AUC)")
    ax2.set_ylabel("Representation Effective Rank (MLP)")
    ax1.set_title("Diagnostic: Forward Transfer (Plasticity) vs. Effective Rank Across Tasks")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[Plot] Saved {out_path}")


def plot_cl_baselines(runs: list[dict], out_path: str, model_label: str = "BioT5+"):
    if not runs:
        return
    names = [r["config"].get("method", r["_name"]) for r in runs]
    auc = [r["metrics"].get("AUC", np.nan) for r in runs]
    auprc = [r["metrics"].get("AUPRC_norm", np.nan) for r in runs]
    bwt = [r["metrics"].get("BWT_AUC", np.nan) for r in runs]
    fwt = [r["metrics"].get("FWT_AUC", np.nan) for r in runs]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(names))
    w = 0.35

    axes[0].bar(x - w / 2, auc, w, label="ROC-AUC")
    axes[0].bar(x + w / 2, auprc, w, label="AUPRC_norm")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=25, ha="right")
    axes[0].set_ylabel("Score (Higher = Better)")
    axes[0].set_title(f"{model_label} Predictive Performance Across CL Baselines")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x - w / 2, bwt, w, label="BWT (Stability)")
    axes[1].bar(x + w / 2, fwt, w, label="FWT (Plasticity)")
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=25, ha="right")
    axes[1].set_ylabel("Transfer (Higher / Near 0 = Better)")
    axes[1].set_title("Stability (BWT) vs. Plasticity (FWT)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[Plot] Saved {out_path}")


def plot_complexity_tradeoff(runs: list[dict], out_path: str):
    valid = [r for r in runs if "complexity" in r]
    if not valid:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for r in valid:
        c = r["complexity"]
        m = r["metrics"]
        t_min = c.get("total_time_min", 0.0)
        auc = m.get("AUC", np.nan)
        vram = max(c.get("peak_vram_mb", 100.0), 100.0)
        label = r["config"].get("method", r["_name"])
        ax.scatter(t_min, auc, s=vram / 8.0, alpha=0.75)
        ax.annotate(f"{label}\n({vram:.0f} MB)", (t_min, auc), textcoords="offset points", xytext=(6, 4), fontsize=8)

    ax.set_xlabel("Total Training Time (minutes)")
    ax.set_ylabel("Final Average ROC-AUC")
    ax.set_title("Complexity vs. Performance (Marker Size = Peak GPU VRAM)")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[Plot] Saved {out_path}")


def plot_xai_stability(runs: list[dict], out_path: str):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    plotted = False
    for r in runs:
        xai = r.get("xai_stability", [])
        if not xai:
            continue
        xs = [e["after_task"] for e in xai]
        ys = [e["attr_cosine_sim"] for e in xai]
        label = r["config"].get("method", r["_name"])
        ax.plot(xs, ys, marker="o", linewidth=2, label=label)
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.set_xlabel("After Training Task Index")
    ax.set_ylabel("Task 0 Attribution Cosine Similarity")
    ax.set_title("XAI Explanation Stability: Does the LLM Remember Which Atoms Matter?")
    ax.set_ylim(0.0, 1.05)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[Plot] Saved {out_path}")


def generate_all_plots(results_dir: str | None = None):
    if results_dir is None:
        results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    plots_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
    os.makedirs(plots_dir, exist_ok=True)
    runs = load_all_summaries(results_dir)
    if not runs:
        print(f"No summary.json files found in {results_dir}")
        return
    plot_fwt_vs_erank(runs, os.path.join(plots_dir, "fwt_vs_erank.png"))
    plot_cl_baselines(runs, os.path.join(plots_dir, "cl_baselines_compare.png"))
    plot_complexity_tradeoff(runs, os.path.join(plots_dir, "complexity_tradeoff.png"))
    plot_xai_stability(runs, os.path.join(plots_dir, "xai_stability.png"))


if __name__ == "__main__":
    generate_all_plots()
