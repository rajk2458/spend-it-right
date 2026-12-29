"""Update plot_baselines.png once Check 2B (zero-shot LLM baseline) finishes."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def main() -> None:
    s = json.loads((ARTIFACTS / "validation_summary.json").read_text(encoding="utf-8"))
    b2 = s.get("check_2b_llm_baseline")
    if not b2:
        raise SystemExit("check_2b_llm_baseline not present yet in validation_summary.json")

    plt.rcParams.update({
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#475569",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#f8fafc",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "grid.color": "#334155",
        "grid.alpha": 0.6,
        "font.size": 10,
    })

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))

    # Left panel: same 100 unseen test posts (fair head-to-head incl. LLM!)
    model_short = "Zero-Shot LLM\n(gpt-oss-120b)" if "120b" in str(b2.get("provider", "")) or "groq" == b2.get("provider") else "Zero-Shot LLM\n(Baseline 2B)"
    names = [model_short, "Creator\nRecent Med-5", "Our LightGBM\n(Trained)"]
    maes = [
        b2["llm_zero_shot"]["mae_log"],
        b2["creator_recent_med5"]["mae_log"],
        b2["our_lgbm"]["mae_log"],
    ]
    colors = ["#f59e0b", "#94a3b8", "#38bdf8"]
    bars = axes[0].bar(names, maes, color=colors, width=0.56)
    axes[0].set_title(f"Check 2: Same {b2['sample_size']} Future Posts — MAE (Lower is Better)", fontweight="bold", pad=10)
    axes[0].set_ylabel("MAE on log1p(views)")
    axes[0].grid(axis="y")
    for b, v in zip(bars, maes):
        axes[0].text(b.get_x() + b.get_width() / 2, v + max(maes) * 0.025, f"{v:.3f}", ha="center", fontweight="bold")
    axes[0].set_ylim(0, max(maes) * 1.24)

    # Right panel: full test set (2,972 posts) subgroups
    sg = s["subgroups_by_history"]
    sg_labels = ["0 prior\n(cold start)", "1–4 prior\nposts", "5–14 prior\nposts", "15+ prior\nposts"]
    sg_keys = ["cold_0", "low_1_4", "mid_5_14", "high_15_plus"]
    sg_lgb = [sg[k]["our_lgbm"]["mae_log"] for k in sg_keys]
    sg_med = [sg[k]["recent_med5"]["mae_log"] for k in sg_keys]
    x = np.arange(len(sg_labels))
    w = 0.36
    axes[1].bar(x - w / 2, sg_med, w, label="Recent Med-5", color="#94a3b8")
    axes[1].bar(x + w / 2, sg_lgb, w, label="Our LightGBM", color="#38bdf8")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(sg_labels)
    axes[1].set_title("Full Test Set (n=2,972): Where Model Helps & Struggles", fontweight="bold", pad=10)
    axes[1].set_ylabel("MAE on log1p(views)")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y")
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "plot_baselines.png", dpi=160)
    plt.close()
    print("Updated plot_baselines.png with real Check 2B LLM bar!")


if __name__ == "__main__":
    main()
