"""Train LightGBM Quantile + CQR (80% interval) model and run Validation Checks 1, 2A, 3, and 4.

Also exports a strictly leak-free 100-post test sample (artifacts/llm_baseline_sample_100.json)
for Check 2B (zero-shot LLM baseline) so no LLM numbers are ever fabricated or guessed.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from features import FEATURE_COLS

ROOT = Path(__file__).resolve().parents[1]
IN_FEATURES = ROOT / "data" / "processed" / "posts_features.parquet"
IN_PRICING = ROOT / "data" / "processed" / "creator_pricing_simulated.csv"
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"


def compute_metrics(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict[str, float]:
    y_true = np.expm1(np.maximum(0.0, y_true_log))
    y_pred = np.expm1(np.maximum(0.0, y_pred_log))
    mae_log = float(np.mean(np.abs(y_true_log - y_pred_log)))
    rmse_log = float(np.sqrt(np.mean((y_true_log - y_pred_log) ** 2)))
    mdape = float(np.median(np.abs(y_true - y_pred) / np.maximum(y_true, 1.0)) * 100.0)
    rho = float(spearmanr(y_true_log, y_pred_log).statistic) if len(y_true_log) > 2 else float("nan")
    ss_res = np.sum((y_true_log - y_pred_log) ** 2)
    ss_tot = np.sum((y_true_log - np.mean(y_true_log)) ** 2)
    r2_log = float(1.0 - ss_res / max(ss_tot, 1e-9))
    return {
        "n": int(len(y_true_log)),
        "mae_log": round(mae_log, 4),
        "rmse_log": round(rmse_log, 4),
        "mdape_pct": round(mdape, 2),
        "spearman_rho": round(rho, 4),
        "r2_log": round(r2_log, 4),
    }


def run_greedy_budget_backtest(
    df_candidates: pd.DataFrame,
    budget_inr: int,
    price_col: str,
    score_col: str,
    label: str,
) -> dict:
    """Greedily pick 1 post per creator (ranked by score_col) until budget is spent."""
    ranked = df_candidates.sort_values(score_col, ascending=False)
    spent = 0
    picked = []
    for row in ranked.itertuples(index=False):
        price = int(getattr(row, price_col))
        if spent + price <= budget_inr:
            spent += price
            picked.append(row)
    if not picked:
        return {"strategy": label, "creators_picked": 0, "spent_inr": 0, "realized_views": 0}
    pdf = pd.DataFrame(picked)
    realized_views = float(pdf["actual_next_post_views"].sum())
    realized_eng = float(pdf["actual_next_post_eng"].sum())
    pred_views = float(pdf["pred_mid_views"].sum())
    pred_lo = float(pdf["pred_lo_views"].sum())
    pred_hi = float(pdf["pred_hi_views"].sum())
    cpm = (spent / max(realized_views, 1.0)) * 1000.0
    return {
        "strategy": label,
        "creators_picked": int(len(pdf)),
        "spent_inr": int(spent),
        "utilization_pct": round(spent / budget_inr * 100.0, 1),
        "realized_views": int(round(realized_views)),
        "realized_engagements": int(round(realized_eng)),
        "realized_cpm_inr": round(cpm, 2),
        "predicted_views_mid": int(round(pred_views)),
        "predicted_views_80_lo": int(round(pred_lo)),
        "predicted_views_80_hi": int(round(pred_hi)),
        "sample_picks": [
            {
                "creator_id": r["creator_id"],
                "category": r["category_name"],
                "price_inr": int(r[price_col]),
                "pred_mid_views": int(round(r["pred_mid_views"])),
                "actual_views": int(round(r["actual_next_post_views"])),
            }
            for _, r in pdf.head(6).iterrows()
        ],
    }


def make_plots(
    metrics_overall: dict,
    subgroups: dict,
    cal_summary: dict,
    test_df: pd.DataFrame,
    t_lo: np.ndarray,
    t_mid: np.ndarray,
    t_hi: np.ndarray,
    bt_main: dict,
) -> None:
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

    # --- Plot 1: Baselines & Error by History Subgroup ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    names = ["Global\nMedian", "Creator\nRecent Med-5", "Creator\nRecent Mean-5", "Our LightGBM\n(Trained)"]
    maes = [
        metrics_overall["global_median"]["mae_log"],
        metrics_overall["creator_recent_med5"]["mae_log"],
        metrics_overall["creator_recent_mean5"]["mae_log"],
        metrics_overall["our_lgbm"]["mae_log"],
    ]
    colors = ["#64748b", "#94a3b8", "#94a3b8", "#38bdf8"]
    bars = axes[0].bar(names, maes, color=colors, width=0.6)
    axes[0].set_title("Check 2: Log-Views MAE (Lower is Better)", fontweight="bold", pad=10)
    axes[0].set_ylabel("MAE on log1p(views)")
    axes[0].grid(axis="y")
    for b, v in zip(bars, maes):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontweight="bold")
    axes[0].set_ylim(0, max(maes) * 1.22)

    sg_labels = ["0 prior\n(cold start)", "1–4 prior\nposts", "5–14 prior\nposts", "15+ prior\nposts"]
    sg_keys = ["cold_0", "low_1_4", "mid_5_14", "high_15_plus"]
    sg_lgb = [subgroups[k]["our_lgbm"]["mae_log"] for k in sg_keys]
    sg_med = [subgroups[k]["recent_med5"]["mae_log"] for k in sg_keys]
    x = np.arange(len(sg_labels))
    w = 0.36
    axes[1].bar(x - w / 2, sg_med, w, label="Recent Med-5", color="#94a3b8")
    axes[1].bar(x + w / 2, sg_lgb, w, label="Our LightGBM", color="#38bdf8")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(sg_labels)
    axes[1].set_title("Where the Model Helps (and Struggles)", fontweight="bold", pad=10)
    axes[1].set_ylabel("MAE on log1p(views)")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "plot_baselines.png", dpi=160)
    plt.close()

    # --- Plot 2: 80% Confidence Calibration ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    cats = ["Overall\n(Raw)", "Overall\n(CQR Calibrated)", "0 prior", "1–4 prior", "5–14 prior", "15+ prior"]
    vals = [
        cal_summary["raw_coverage_pct"],
        cal_summary["cqr_coverage_pct"],
        cal_summary["by_history"]["cold_0"]["coverage_pct"],
        cal_summary["by_history"]["low_1_4"]["coverage_pct"],
        cal_summary["by_history"]["mid_5_14"]["coverage_pct"],
        cal_summary["by_history"]["high_15_plus"]["coverage_pct"],
    ]
    bar_cols = ["#94a3b8", "#22c55e", "#38bdf8", "#38bdf8", "#38bdf8", "#38bdf8"]
    bars = axes[0].bar(cats, vals, color=bar_cols, width=0.62)
    axes[0].axhline(80.0, color="#f59e0b", linestyle="--", linewidth=1.8, label="Target: 80%")
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Empirical Coverage (%)")
    axes[0].set_title("Check 3: 80% Prediction Interval Calibration", fontweight="bold", pad=10)
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y")
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    axes[0].tick_params(axis="x", labelsize=8)

    # Interval visual on 40 random test posts sorted by predicted median
    rng = np.random.default_rng(7)
    sample_idx = rng.choice(len(test_df), size=min(40, len(test_df)), replace=False)
    sample_idx = sample_idx[np.argsort(t_mid[sample_idx])]
    y_actual = test_df["y_log_views"].to_numpy()[sample_idx]
    lo_s, mid_s, hi_s = t_lo[sample_idx], t_mid[sample_idx], t_hi[sample_idx]
    inside = (y_actual >= lo_s) & (y_actual <= hi_s)
    xs = np.arange(len(sample_idx))
    axes[1].fill_between(xs, lo_s, hi_s, color="#38bdf8", alpha=0.22, label="Calibrated 80% band")
    axes[1].plot(xs, mid_s, color="#38bdf8", linewidth=1.5, label="Predicted q50")
    axes[1].scatter(xs[inside], y_actual[inside], color="#22c55e", s=22, zorder=5, label="Actual (inside)")
    axes[1].scatter(xs[~inside], y_actual[~inside], color="#f43f5e", s=26, marker="x", zorder=6, label="Actual (outside)")
    axes[1].set_title("40 Random Unseen Future Posts vs. 80% Band", fontweight="bold", pad=10)
    axes[1].set_xlabel("Posts sorted by predicted views")
    axes[1].set_ylabel("log1p(views)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    axes[1].grid(True)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "plot_calibration.png", dpi=160)
    plt.close()

    # --- Plot 3: ₹10,00,000 Backtest ---
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    strats = ["Most-Viewed Proxy\n(Biggest Creators)", "Spend It Right\n(Our Model / ₹)"]
    rv = [bt_main["naive_biggest"]["realized_views"] / 1e6, bt_main["our_model"]["realized_views"] / 1e6]
    cpms = [bt_main["naive_biggest"]["realized_cpm_inr"], bt_main["our_model"]["realized_cpm_inr"]]
    scols = ["#94a3b8", "#22c55e"]

    b1 = axes[0].bar(strats, rv, color=scols, width=0.52)
    axes[0].set_title("Check 4: ₹10L Realized Views (Higher is Better)", fontweight="bold", pad=10)
    axes[0].set_ylabel("Total Actual Views (Millions)")
    axes[0].grid(axis="y")
    for b, v in zip(b1, rv):
        axes[0].text(b.get_x() + b.get_width() / 2, v + max(rv) * 0.03, f"{v:.1f}M", ha="center", fontweight="bold")
    axes[0].set_ylim(0, max(rv) * 1.22)

    b2 = axes[1].bar(strats, cpms, color=scols, width=0.52)
    axes[1].set_title("Realized Cost per 1,000 Views (Lower is Better)", fontweight="bold", pad=10)
    axes[1].set_ylabel("Actual CPM (₹ INR, Simulated Fees)")
    axes[1].grid(axis="y")
    for b, v in zip(b2, cpms):
        axes[1].text(b.get_x() + b.get_width() / 2, v + max(cpms) * 0.03, f"₹{v:,.0f}", ha="center", fontweight="bold")
    axes[1].set_ylim(0, max(cpms) * 1.22)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "plot_backtest.png", dpi=160)
    plt.close()


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(IN_FEATURES)
    pricing = pd.read_csv(IN_PRICING)

    # LightGBM native categorical handling
    df["category_id"] = df["category_id"].astype("category")
    train_df = df[df["split"] == "train"].copy()
    cal_df = df[df["split"] == "cal"].copy()
    test_df = df[df["split"] == "test"].copy()

    X_train, y_train = train_df[FEATURE_COLS], train_df["y_log_views"].to_numpy()
    X_cal, y_cal = cal_df[FEATURE_COLS], cal_df["y_log_views"].to_numpy()
    X_test, y_test = test_df[FEATURE_COLS], test_df["y_log_views"].to_numpy()

    # Train LightGBM quantile models (q10, q50, q90)
    models = {}
    for name, alpha in [("q10", 0.10), ("q50", 0.50), ("q90", 0.90)]:
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=600,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=25,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            verbose=-1,
        )
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_cal, y_cal)],
            categorical_feature=["category_id"],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        models[name] = model
        with (MODELS_DIR / f"lgb_{name}.pkl").open("wb") as f:
            pickle.dump(model, f)

    # Conformalized Quantile Regression (CQR) for guaranteed 80% coverage
    c_lo = models["q10"].predict(X_cal)
    c_hi = models["q90"].predict(X_cal)
    cal_scores = np.maximum(c_lo - y_cal, y_cal - c_hi)
    n_cal = len(cal_scores)
    q_level = min(1.0, float(np.ceil((n_cal + 1) * 0.80) / n_cal))
    q_hat = float(np.quantile(cal_scores, q_level))

    # Predict on strictly unseen future TEST split
    raw_lo = models["q10"].predict(X_test)
    t_mid = models["q50"].predict(X_test)
    raw_hi = models["q90"].predict(X_test)
    t_lo = np.minimum(raw_lo - q_hat, t_mid)
    t_hi = np.maximum(raw_hi + q_hat, t_mid)

    # Global fallback for cold-start rows in baselines
    train_global_med = float(np.median(y_train))
    base_med5 = test_df["hist_log_views_med_5"].fillna(train_global_med).to_numpy()
    base_mean5 = test_df["hist_log_views_mean_5"].fillna(train_global_med).to_numpy()
    base_global = np.full_like(y_test, train_global_med)

    # --- CHECK 1 & 2A: Temporal Metrics & Simple Baselines ---
    metrics_overall = {
        "global_median": compute_metrics(y_test, base_global),
        "creator_recent_med5": compute_metrics(y_test, base_med5),
        "creator_recent_mean5": compute_metrics(y_test, base_mean5),
        "our_lgbm": compute_metrics(y_test, t_mid),
    }

    # Subgroups by prior post count (honestly shows cold-start vs established!)
    ppc = test_df["prev_post_count"].to_numpy()
    masks = {
        "cold_0": ppc == 0,
        "low_1_4": (ppc >= 1) & (ppc <= 4),
        "mid_5_14": (ppc >= 5) & (ppc <= 14),
        "high_15_plus": ppc >= 15,
    }
    subgroups = {}
    for k, m in masks.items():
        subgroups[k] = {
            "n": int(m.sum()),
            "recent_med5": compute_metrics(y_test[m], base_med5[m]),
            "our_lgbm": compute_metrics(y_test[m], t_mid[m]),
        }

    # Top-category breakdown (honest failure inspection)
    cat_breakdown = {}
    for cname, grp in test_df.groupby("category_name"):
        if len(grp) >= 80:
            idx = grp.index
            pos = test_df.index.get_indexer(idx)
            cat_breakdown[str(cname)] = {
                "our_lgbm": compute_metrics(y_test[pos], t_mid[pos]),
                "recent_med5": compute_metrics(y_test[pos], base_med5[pos]),
            }

    # Feature importance
    fi = pd.DataFrame({
        "feature": FEATURE_COLS,
        "importance_gain": models["q50"].booster_.feature_importance(importance_type="gain"),
    }).sort_values("importance_gain", ascending=False)
    top_features = [
        {"feature": r["feature"], "gain_pct": round(float(r["importance_gain"] / max(fi["importance_gain"].sum(), 1e-9) * 100), 2)}
        for _, r in fi.head(12).iterrows()
    ]

    # --- CHECK 3: 80% Confidence Calibration ---
    raw_in = (y_test >= raw_lo) & (y_test <= raw_hi)
    cqr_in = (y_test >= t_lo) & (y_test <= t_hi)
    cal_by_hist = {}
    for k, m in masks.items():
        width_mult = np.median(np.expm1(t_hi[m]) / np.maximum(np.expm1(t_lo[m]), 1.0)) if m.sum() else 0.0
        cal_by_hist[k] = {
            "n": int(m.sum()),
            "coverage_pct": round(float(np.mean(cqr_in[m]) * 100.0), 2),
            "median_width_log": round(float(np.median((t_hi - t_lo)[m])), 3),
            "median_hi_to_lo_ratio": round(float(width_mult), 2),
        }
    cal_summary = {
        "target_coverage_pct": 80.0,
        "cqr_q_hat_log": round(q_hat, 4),
        "raw_coverage_pct": round(float(np.mean(raw_in) * 100.0), 2),
        "raw_median_width_log": round(float(np.median(raw_hi - raw_lo)), 3),
        "cqr_coverage_pct": round(float(np.mean(cqr_in) * 100.0), 2),
        "cqr_median_width_log": round(float(np.median(t_hi - t_lo)), 3),
        "by_history": cal_by_hist,
    }

    # --- CHECK 4: ₹10,00,000 Backtest (First unseen post per creator after T_today) ---
    test_pred_df = test_df.copy()
    test_pred_df["pred_lo_views"] = np.expm1(np.maximum(0.0, t_lo))
    test_pred_df["pred_mid_views"] = np.expm1(np.maximum(0.0, t_mid))
    test_pred_df["pred_hi_views"] = np.expm1(np.maximum(0.0, t_hi))
    test_pred_df["actual_next_post_eng"] = test_pred_df["likes"] + test_pred_df["comment_count"]

    first_future = (
        test_pred_df.sort_values("published_at")
        .drop_duplicates(subset=["creator_id"], keep="first")
        .rename(columns={"views": "actual_next_post_views"})
    )
    bt_df = first_future.merge(pricing, on="creator_id", how="inner")
    bt_df["model_views_per_inr"] = bt_df["pred_mid_views"] / bt_df["simulated_price_inr"]
    bt_df["model_flat_views_per_inr"] = bt_df["pred_mid_views"] / bt_df["simulated_flat_cpm_price_inr"]

    budget = 1_000_000
    bt_main = {
        "budget_inr": budget,
        "eligible_creators_with_future_post": int(len(bt_df)),
        "our_model": run_greedy_budget_backtest(bt_df, budget, "simulated_price_inr", "model_views_per_inr", "Spend It Right (LightGBM / Price)"),
        "naive_biggest": run_greedy_budget_backtest(bt_df, budget, "simulated_price_inr", "pre_total_views", "Biggest Creators (Pre-T_today Total Views)"),
        "naive_med_views": run_greedy_budget_backtest(bt_df, budget, "simulated_price_inr", "pre_med_views", "Highest Median Views Creators"),
    }
    bt_flat = {
        "budget_inr": budget,
        "our_model_flat_cpm": run_greedy_budget_backtest(bt_df, budget, "simulated_flat_cpm_price_inr", "model_flat_views_per_inr", "Spend It Right (Flat ₹220 CPM)"),
        "naive_biggest_flat_cpm": run_greedy_budget_backtest(bt_df, budget, "simulated_flat_cpm_price_inr", "pre_total_views", "Biggest Creators (Flat ₹220 CPM)"),
    }

    # Export fixed-seed 100-post sample for Check 2B (LLM baseline — run once free API key is attached!)
    rng = np.random.default_rng(42)
    sample_positions = rng.choice(len(test_df), size=min(100, len(test_df)), replace=False)
    llm_rows = []
    for p in sample_positions:
        r = test_df.iloc[p]
        llm_rows.append({
            "post_id": str(r["post_id"]),
            "creator_id": str(r["creator_id"]),
            "category_name": str(r["category_name"]),
            "title": str(r["title"])[:140],
            "prev_post_count": int(r["prev_post_count"]),
            "hist_median_views_5": int(round(np.expm1(r["hist_log_views_med_5"]))) if pd.notna(r["hist_log_views_med_5"]) else None,
            "hist_median_eng_rate_5": round(float(r["hist_eng_rate_med_5"]), 4) if pd.notna(r["hist_eng_rate_med_5"]) else None,
            "days_since_prev_post": round(float(r["days_since_prev_post"]), 1) if pd.notna(r["days_since_prev_post"]) else None,
            "pub_hour_utc": int(r["pub_hour"]),
            "pub_dow": int(r["pub_dow"]),
            "tag_count": int(r["tag_count"]),
            "is_tutorial_or_review": int(r["is_tutorial_or_review"]),
            "is_trailer_or_official": int(r["is_trailer_or_official"]),
            "actual_views": int(round(r["views"])),
            "model_pred_views_mid": int(round(np.expm1(max(0.0, t_mid[p])))),
            "recent_med5_views": int(round(np.expm1(max(0.0, base_med5[p])))),
        })
    with (ARTIFACTS_DIR / "llm_baseline_sample_100.json").open("w", encoding="utf-8") as f:
        json.dump(llm_rows, f, indent=2)

    # Save calibration & model metadata
    cal_meta = {
        "feature_cols": FEATURE_COLS,
        "q_hat_log": q_hat,
        "target": "y_log_views = log1p(views)",
        "train_global_median_log": train_global_med,
        "best_iterations": {k: int(v.best_iteration_) for k, v in models.items()},
        "category_categories": [int(c) for c in train_df["category_id"].cat.categories],
    }
    with (MODELS_DIR / "calibration.json").open("w", encoding="utf-8") as f:
        json.dump(cal_meta, f, indent=2)

    summary = {
        "check_1_temporal_split": metrics_overall["our_lgbm"],
        "check_2_baselines": metrics_overall,
        "check_2b_llm_baseline_status": "PENDING_API_KEY (100-post sample saved to artifacts/llm_baseline_sample_100.json)",
        "subgroups_by_history": subgroups,
        "category_breakdown": cat_breakdown,
        "top_features": top_features,
        "check_3_calibration": cal_summary,
        "check_4_backtest_main": bt_main,
        "check_4_backtest_sensitivity_flat_cpm": bt_flat,
    }
    with (ARTIFACTS_DIR / "validation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    make_plots(metrics_overall, subgroups, cal_summary, test_df, t_lo, t_mid, t_hi, bt_main)

    # Pretty console summary
    print("\n=== CHECK 1 & 2A: TEMPORAL TEST METRICS ===")
    for k, v in metrics_overall.items():
        print(f"  {k:22s}: MAE={v['mae_log']:.4f} | RMSE={v['rmse_log']:.4f} | MdAPE={v['mdape_pct']:5.1f}% | rho={v['spearman_rho']:.4f} | R2={v['r2_log']:.4f}")
    print("\n=== BY PRIOR POST COUNT ===")
    for k, v in subgroups.items():
        print(f"  {k:13s} (n={v['n']:4d}): RecentMed5 MAE={v['recent_med5']['mae_log']:.4f} vs LightGBM MAE={v['our_lgbm']['mae_log']:.4f} | rho={v['our_lgbm']['spearman_rho']:.4f}")
    print("\n=== CHECK 3: 80% CALIBRATION ===")
    print(f"  Raw coverage: {cal_summary['raw_coverage_pct']}% (med width {cal_summary['raw_median_width_log']} log)")
    print(f"  CQR coverage: {cal_summary['cqr_coverage_pct']}% (q_hat={q_hat:.4f}, med width {cal_summary['cqr_median_width_log']} log)")
    print("\n=== CHECK 4: ₹10,00,000 BACKTEST (SIMULATED FEES) ===")
    for k in ["our_model", "naive_biggest", "naive_med_views"]:
        b = bt_main[k]
        print(f"  {b['strategy']:44s}: {b['creators_picked']:2d} creators | ₹{b['spent_inr']:,} | {b['realized_views']:,} views | CPM ₹{b['realized_cpm_inr']}")
    print("\n=== SENSITIVITY: FLAT ₹220 CPM ===")
    for k in ["our_model_flat_cpm", "naive_biggest_flat_cpm"]:
        b = bt_flat[k]
        print(f"  {b['strategy']:44s}: {b['creators_picked']:2d} creators | ₹{b['spent_inr']:,} | {b['realized_views']:,} views | CPM ₹{b['realized_cpm_inr']}")
    print("\nTop 8 features:", [(f["feature"], f["gain_pct"]) for f in top_features[:8]])


if __name__ == "__main__":
    main()
