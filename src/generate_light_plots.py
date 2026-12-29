"""Re-render all 3 validation charts in a clean, light, balanced editorial palette.

Uses exact verified metrics & predictions from saved artifacts/ and models/ (no metric changes).
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
MODELS = ROOT / "models"


def apply_light_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FAF9F6",
        "axes.edgecolor": "#1E293B",
        "axes.linewidth": 1.1,
        "axes.labelcolor": "#1E293B",
        "text.color": "#1E293B",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "grid.color": "#CBD5E1",
        "grid.linestyle": "-",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.75,
        "font.size": 9.5,
    })


def main() -> None:
    apply_light_style()
    s = json.loads((ARTIFACTS / "validation_summary.json").read_text(encoding="utf-8"))
    meta = json.loads((MODELS / "calibration.json").read_text(encoding="utf-8"))

    # --- Plot 1: Baselines (incl. real Check 2B gpt-oss-120b) + History Subgroups ---
    b2 = s["check_2b_llm_baseline"]
    sg = s["subgroups_by_history"]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.1))

    names = ["Zero-Shot LLM\n(gpt-oss-120b)", "Creator\nRecent Med-5", "Our LightGBM\n(Trained)"]
    maes = [
        b2["llm_zero_shot"]["mae_log"],
        b2["creator_recent_med5"]["mae_log"],
        b2["our_lgbm"]["mae_log"],
    ]
    colors = ["#FDE68A", "#CBD5E1", "#7DD3FC"]
    bars = axes[0].bar(names, maes, color=colors, edgecolor="#1E293B", linewidth=1.2, width=0.56, zorder=3)
    axes[0].set_title(f"Check 2: Same {b2['sample_size']} Future Posts — MAE (Lower is Better)", fontweight="bold", pad=10, color="#0F172A")
    axes[0].set_ylabel("MAE on log1p(views)")
    axes[0].grid(axis="y", zorder=0)
    for b, v in zip(bars, maes):
        axes[0].text(b.get_x() + b.get_width() / 2, v + max(maes) * 0.03, f"{v:.3f}", ha="center", fontweight="bold", color="#0F172A")
    axes[0].set_ylim(0, max(maes) * 1.24)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    sg_labels = ["0 prior\n(cold start)", "1–4 prior\nposts", "5–14 prior\nposts", "15+ prior\nposts"]
    sg_keys = ["cold_0", "low_1_4", "mid_5_14", "high_15_plus"]
    sg_lgb = [sg[k]["our_lgbm"]["mae_log"] for k in sg_keys]
    sg_med = [sg[k]["recent_med5"]["mae_log"] for k in sg_keys]
    x = np.arange(len(sg_labels))
    w = 0.36
    axes[1].bar(x - w / 2, sg_med, w, label="Recent Med-5", color="#CBD5E1", edgecolor="#1E293B", linewidth=1.0, zorder=3)
    axes[1].bar(x + w / 2, sg_lgb, w, label="Our LightGBM", color="#7DD3FC", edgecolor="#1E293B", linewidth=1.0, zorder=3)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(sg_labels)
    axes[1].set_title("Full Test Set (n=2,972): Where Model Helps & Struggles", fontweight="bold", pad=10, color="#0F172A")
    axes[1].set_ylabel("MAE on log1p(views)")
    axes[1].legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    axes[1].grid(axis="y", zorder=0)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "plot_baselines.png", dpi=170)
    plt.close()

    # --- Plot 2: 80% Confidence Calibration ---
    cal = s["check_3_calibration"]
    df = pd.read_parquet(ROOT / "data" / "processed" / "posts_features.parquet")
    df["category_id"] = pd.Categorical(df["category_id"].astype(int), categories=meta["category_categories"])
    test_df = df[df["split"] == "test"].copy()
    X_test = test_df[meta["feature_cols"]]
    m_q10 = pickle.loads((MODELS / "lgb_q10.pkl").read_bytes())
    m_q50 = pickle.loads((MODELS / "lgb_q50.pkl").read_bytes())
    m_q90 = pickle.loads((MODELS / "lgb_q90.pkl").read_bytes())
    q_hat = float(meta["q_hat_log"])
    t_mid = m_q50.predict(X_test)
    t_lo = np.minimum(m_q10.predict(X_test) - q_hat, t_mid)
    t_hi = np.maximum(m_q90.predict(X_test) + q_hat, t_mid)

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.1))
    cats = ["Overall\n(Raw)", "Overall\n(CQR)", "0 prior", "1–4 prior", "5–14 prior", "15+ prior"]
    vals = [
        cal["raw_coverage_pct"],
        cal["cqr_coverage_pct"],
        cal["by_history"]["cold_0"]["coverage_pct"],
        cal["by_history"]["low_1_4"]["coverage_pct"],
        cal["by_history"]["mid_5_14"]["coverage_pct"],
        cal["by_history"]["high_15_plus"]["coverage_pct"],
    ]
    bar_cols = ["#CBD5E1", "#86EFAC", "#BAE6FD", "#BAE6FD", "#BAE6FD", "#7DD3FC"]
    bars = axes[0].bar(cats, vals, color=bar_cols, edgecolor="#1E293B", linewidth=1.1, width=0.60, zorder=3)
    axes[0].axhline(80.0, color="#D97706", linestyle="--", linewidth=1.8, label="Target: 80%", zorder=4)
    axes[0].set_ylim(0, 104)
    axes[0].set_ylabel("Empirical Coverage (%)")
    axes[0].set_title("Check 3: 80% Prediction Interval Calibration", fontweight="bold", pad=10, color="#0F172A")
    axes[0].legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", loc="lower right")
    axes[0].grid(axis="y", zorder=0)
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", fontsize=8.3, fontweight="bold", color="#0F172A")
    axes[0].tick_params(axis="x", labelsize=8)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    rng = np.random.default_rng(7)
    sample_idx = rng.choice(len(test_df), size=min(40, len(test_df)), replace=False)
    sample_idx = sample_idx[np.argsort(t_mid[sample_idx])]
    y_actual = test_df["y_log_views"].to_numpy()[sample_idx]
    lo_s, mid_s, hi_s = t_lo[sample_idx], t_mid[sample_idx], t_hi[sample_idx]
    inside = (y_actual >= lo_s) & (y_actual <= hi_s)
    xs = np.arange(len(sample_idx))
    axes[1].fill_between(xs, lo_s, hi_s, color="#BAE6FD", alpha=0.55, edgecolor="#38BDF8", linewidth=0.7, label="Calibrated 80% band")
    axes[1].plot(xs, mid_s, color="#0369A1", linewidth=1.8, label="Predicted q50")
    axes[1].scatter(xs[inside], y_actual[inside], color="#16A34A", edgecolor="#1E293B", linewidth=0.6, s=26, zorder=5, label="Actual (inside)")
    axes[1].scatter(xs[~inside], y_actual[~inside], color="#DC2626", s=30, marker="x", linewidth=1.6, zorder=6, label="Actual (outside)")
    axes[1].set_title("40 Random Unseen Future Posts vs. 80% Band", fontweight="bold", pad=10, color="#0F172A")
    axes[1].set_xlabel("Posts sorted by predicted views")
    axes[1].set_ylabel("log1p(views)")
    axes[1].legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=7.8, loc="upper left")
    axes[1].grid(True, zorder=0)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "plot_calibration.png", dpi=170)
    plt.close()

    # --- Plot 3: ₹10L Backtest ---
    bt = s["check_4_backtest_main"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9))
    strats = ["Biggest Creators\n(Total Views Proxy)", "Spend It Right\n(LightGBM / Price)"]
    rv = [bt["naive_biggest"]["realized_views"] / 1e6, bt["our_model"]["realized_views"] / 1e6]
    cpms = [bt["naive_biggest"]["realized_cpm_inr"], bt["our_model"]["realized_cpm_inr"]]
    scols = ["#CBD5E1", "#86EFAC"]

    b1 = axes[0].bar(strats, rv, color=scols, edgecolor="#1E293B", linewidth=1.2, width=0.52, zorder=3)
    axes[0].set_title("Check 4: ₹10L Realized Views (Higher is Better)", fontweight="bold", pad=10, color="#0F172A")
    axes[0].set_ylabel("Total Actual Views (Millions)")
    axes[0].grid(axis="y", zorder=0)
    for b, v in zip(b1, rv):
        axes[0].text(b.get_x() + b.get_width() / 2, v + max(rv) * 0.035, f"{v:.1f}M", ha="center", fontweight="bold", color="#0F172A")
    axes[0].set_ylim(0, max(rv) * 1.24)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    b2 = axes[1].bar(strats, cpms, color=scols, edgecolor="#1E293B", linewidth=1.2, width=0.52, zorder=3)
    axes[1].set_title("Realized Cost per 1,000 Views (Lower is Better)", fontweight="bold", pad=10, color="#0F172A")
    axes[1].set_ylabel("Actual CPM (₹ INR, Simulated Fees)")
    axes[1].grid(axis="y", zorder=0)
    for b, v in zip(b2, cpms):
        axes[1].text(b.get_x() + b.get_width() / 2, v + max(cpms) * 0.035, f"₹{v:,.0f}", ha="center", fontweight="bold", color="#0F172A")
    axes[1].set_ylim(0, max(cpms) * 1.24)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "plot_backtest.png", dpi=170)
    plt.close()

    print("Regenerated all 3 plots in light balanced palette!")


if __name__ == "__main__":
    main()
