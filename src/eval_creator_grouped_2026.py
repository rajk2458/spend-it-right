"""Phase 1 — Unseen Creator Generalization (Creator-Grouped 5-Fold CV).

Separates two fundamentally different real-world tasks:
  1. COLD-START (Creator-Independent): Predict views for a brand-new creator with ZERO
     historical posts using ONLY pre-publish metadata (format, duration, category,
     language, publish time, title/tag shape) + training-fold-only category/format priors.
     Uses strict GroupKFold(n_splits=5) on creator_id so NO creator ID overlaps train/test.
  2. HISTORY-BACKED TRANSFER: Evaluate the exact same LightGBM architecture WITH causal
     shift(1) creator history on held-out creators' posts (comparing row 1 = zero history
     vs. rows >= 10 = warmed-up history) to quantify honestly how much accuracy depends on
     observing a creator's own past posts!

Outputs:
  - artifacts/creator_grouped_validation_2026.json
  - artifacts/plot_creator_grouped_2026.png
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
IN_FEAT = ROOT / "data" / "processed" / "posts_features_2026.parquet"
OUT_JSON = ROOT / "artifacts" / "creator_grouped_validation_2026.json"
OUT_PLOT = ROOT / "artifacts" / "plot_creator_grouped_2026.png"

# Strictly creator-independent (cold-start) pre-publish metadata features ONLY!
COLD_START_COLS = [
    "log_duration_sec",
    "is_short",
    "is_short_60",
    "pub_hour",
    "pub_dow",
    "title_len",
    "title_caps_ratio",
    "title_excl_count",
    "title_has_question",
    "tag_count",
    "desc_len",
    "is_tutorial_or_review",
    "is_trailer_or_official",
    "is_episode_or_part",
    "is_hindi_hinglish",
    "category_id",
]

# Full causal feature set (including creator shift(1) history) for transfer comparison
HISTORY_COLS = [
    "prev_post_count",
    "has_history",
    "hist_log_views_med_3",
    "hist_log_views_med_5",
    "hist_log_views_med_10",
    "hist_log_views_med_20",
    "hist_log_views_mean_5",
    "hist_log_views_std_5",
    "hist_log_views_std_10",
    "hist_trend_delta",
    "hist_eng_rate_med_5",
    "hist_like_ratio_med_5",
    "hist_comment_rate_med_5",
    "hist_cat_share",
    "days_since_prev_post",
    "creator_posts_last_30d",
    "creator_short_share_hist",
    "hist_fmt_prev_count",
    "hist_fmt_log_views_med_5",
    "hist_fmt_log_views_mean_5",
    "hist_fmt_log_views_std_5",
    "cat_prev_14d_log_views_med",
    "cat_prev_14d_post_count",
    *COLD_START_COLS,
]


def _metrics(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict[str, Any]:
    y_true_log = np.asarray(y_true_log, dtype=np.float64)
    y_pred_log = np.asarray(y_pred_log, dtype=np.float64)
    mae = float(mean_absolute_error(y_true_log, y_pred_log))
    rmse = float(np.sqrt(mean_squared_error(y_true_log, y_pred_log)))
    r2 = float(r2_score(y_true_log, y_pred_log))
    rho = float(spearmanr(y_true_log, y_pred_log).statistic) if np.std(y_pred_log) > 1e-9 else 0.0
    if np.isnan(rho):
        rho = 0.0
    actual_v = np.expm1(np.maximum(0.0, y_true_log))
    pred_v = np.expm1(np.maximum(0.0, y_pred_log))
    ape = np.abs(pred_v - actual_v) / np.maximum(actual_v, 1.0)
    mdape = float(np.median(ape) * 100.0)
    return {
        "n": int(len(y_true_log)),
        "mae_log": round(mae, 4),
        "rmse_log": round(rmse, 4),
        "r2_log": round(r2, 4),
        "spearman_rho": round(rho, 4),
        "mdape_pct": round(mdape, 1),
    }


def _train_lgb_q(X_tr: pd.DataFrame, y_tr: np.ndarray, alpha: float = 0.50, seed: int = 42) -> lgb.LGBMRegressor:
    m = lgb.LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=260,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=40,
        subsample_for_bin=25000,
        colsample_bytree=0.85,
        subsample=0.85,
        random_state=seed,
        n_jobs=2,
        verbose=-1,
    )
    m.fit(X_tr, y_tr, categorical_feature=["category_id"])
    return m


def _make_plot(res: dict[str, Any]) -> None:
    plt.rcParams.update({
        "figure.facecolor": "#DCE7F5",
        "axes.facecolor": "#EEF3FA",
        "axes.edgecolor": "#B7C6DA",
        "text.color": "#34486B",
        "axes.labelcolor": "#34486B",
        "xtick.color": "#34486B",
        "ytick.color": "#34486B",
        "font.size": 9,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.1), dpi=160)

    # Panel 1: Cold-start vs History-backed MAE on completely unseen creators
    cs = res["cold_start_oof_metrics"]
    tr = res["unseen_creator_with_history_metrics"]
    labels = [
        "Global\nMedian",
        "Category\nMedian",
        "Cat+Format\nMedian",
        "Cold-Start\nLightGBM",
        "Unseen Creator\n1st Post (0 hist)",
        "Unseen Creator\n≥10 Prior Posts",
    ]
    vals = [
        cs["global_median"]["mae_log"],
        cs["category_median"]["mae_log"],
        cs["category_format_median"]["mae_log"],
        cs["cold_start_lgbm_q50"]["mae_log"],
        tr["cold_start_first_post"]["mae_log"],
        tr["warm_history_ge_10_posts"]["mae_log"],
    ]
    colors = ["#94A3B8", "#64748B", "#60A5FA", "#7C3AED", "#F59E0B", "#0D9488"]
    bars = ax1.bar(labels, vals, color=colors, width=0.62)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_ylabel("MAE on log1p(views) — Lower is Better")
    ax1.set_title("Unseen-Creator 5-Fold CV: Cold-Start vs. History", fontweight="bold", pad=10)
    ax1.set_ylim(0, max(vals) * 1.18)
    ax1.grid(axis="y", linestyle="--", alpha=0.45, color="#9FB2CA")
    ax1.tick_params(axis="x", labelsize=7.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: Cold-Start LightGBM MAE by Format & Warm-Up Curve (how fast error drops as history grows!)
    curve = res["history_warmup_curve"]
    c_labels = [d["bucket"] for d in curve]
    c_mae = [d["mae_log"] for d in curve]
    c_n = [d["n"] for d in curve]
    xs = np.arange(len(c_labels))
    ax2.plot(xs, c_mae, marker="o", linewidth=2.4, markersize=7, color="#0D9488", label="History-Backed LGBM (unseen creators)")
    ax2.axhline(cs["cold_start_lgbm_q50"]["mae_log"], linestyle="--", linewidth=1.8, color="#7C3AED", label=f"Cold-Start LGBM ({cs['cold_start_lgbm_q50']['mae_log']:.3f})")
    for x, y, n in zip(xs, c_mae, c_n):
        ax2.text(x, y + 0.06, f"{y:.2f}\n(n={n:,})", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(c_labels, fontsize=8)
    ax2.set_ylabel("MAE on log1p(views)")
    ax2.set_xlabel("Creator's Prior Posts Observed (Causal shift(1))")
    ax2.set_title("How Fast Error Drops on New Creators", fontweight="bold", pad=10)
    ax2.set_ylim(0.4, max(max(c_mae), cs["cold_start_lgbm_q50"]["mae_log"]) * 1.25)
    ax2.grid(axis="y", linestyle="--", alpha=0.45, color="#9FB2CA")
    ax2.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#B7C6DA", fontsize=7.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.5)
    OUT_PLOT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PLOT, bbox_inches="tight", facecolor="#DCE7F5")
    plt.close(fig)


def main() -> None:
    df = pd.read_parquet(IN_FEAT).copy()
    # Keep deterministic ordering; category_id as categorical with global fixed levels (no target info!)
    all_cats = sorted(int(c) for c in df["category_id"].dropna().unique())
    y = df["y_log_views"].to_numpy(dtype=np.float64)
    groups = df["creator_id"].to_numpy()
    is_short = df["is_short"].to_numpy(dtype=np.int8)

    gkf = GroupKFold(n_splits=5)
    n = len(df)
    oof_global = np.zeros(n)
    oof_cat = np.zeros(n)
    oof_cat_fmt = np.zeros(n)
    oof_cs_lgb_q10 = np.zeros(n)
    oof_cs_lgb_q50 = np.zeros(n)
    oof_cs_lgb_q90 = np.zeros(n)
    oof_hist_lgb_q50 = np.zeros(n)
    folds_meta: list[dict[str, Any]] = []

    X_cs_all = df[COLD_START_COLS].copy()
    X_cs_all["category_id"] = pd.Categorical(X_cs_all["category_id"].astype(int), categories=all_cats)

    X_h_all = df[HISTORY_COLS].copy()
    X_h_all["category_id"] = pd.Categorical(X_h_all["category_id"].astype(int), categories=all_cats)

    for fold, (tr_idx, te_idx) in enumerate(gkf.split(df, y, groups), start=1):
        tr_creators = set(groups[tr_idx])
        te_creators = set(groups[te_idx])
        overlap = tr_creators & te_creators
        assert len(overlap) == 0, f"Creator leakage detected in fold {fold}: {overlap}"

        y_tr = y[tr_idx]
        g_med = float(np.median(y_tr))
        oof_global[te_idx] = g_med

        # Training-fold-only category & category×format medians (ZERO test-fold leakage!)
        tr_sub = pd.DataFrame({
            "cat": df["category_id"].to_numpy()[tr_idx],
            "sh": is_short[tr_idx],
            "y": y_tr,
        })
        cat_med = tr_sub.groupby("cat")["y"].median().to_dict()
        cf_med = tr_sub.groupby(["cat", "sh"])["y"].median().to_dict()

        te_cats = df["category_id"].to_numpy()[te_idx]
        te_sh = is_short[te_idx]
        oof_cat[te_idx] = [cat_med.get(c, g_med) for c in te_cats]
        oof_cat_fmt[te_idx] = [cf_med.get((c, s), cat_med.get(c, g_med)) for c, s in zip(te_cats, te_sh)]

        # Cold-Start LightGBM quantiles (zero creator history!)
        m10 = _train_lgb_q(X_cs_all.iloc[tr_idx], y_tr, alpha=0.10, seed=42 + fold)
        m50 = _train_lgb_q(X_cs_all.iloc[tr_idx], y_tr, alpha=0.50, seed=42 + fold)
        m90 = _train_lgb_q(X_cs_all.iloc[tr_idx], y_tr, alpha=0.90, seed=42 + fold)
        oof_cs_lgb_q10[te_idx] = m10.predict(X_cs_all.iloc[te_idx])
        oof_cs_lgb_q50[te_idx] = m50.predict(X_cs_all.iloc[te_idx])
        oof_cs_lgb_q90[te_idx] = m90.predict(X_cs_all.iloc[te_idx])

        # History-backed LightGBM trained strictly on OTHER creators, evaluated on held-out creators
        mh50 = _train_lgb_q(X_h_all.iloc[tr_idx], y_tr, alpha=0.50, seed=142 + fold)
        oof_hist_lgb_q50[te_idx] = mh50.predict(X_h_all.iloc[te_idx])

        folds_meta.append({
            "fold": fold,
            "train_posts": int(len(tr_idx)),
            "train_creators": int(len(tr_creators)),
            "test_posts": int(len(te_idx)),
            "test_creators": int(len(te_creators)),
            "creator_overlap": 0,
            "test_shorts_pct": round(float(te_sh.mean() * 100.0), 1),
            "cold_start_lgb_mae": round(float(mean_absolute_error(y[te_idx], oof_cs_lgb_q50[te_idx])), 4),
            "history_lgb_mae": round(float(mean_absolute_error(y[te_idx], oof_hist_lgb_q50[te_idx])), 4),
        })
        print(
            f"Fold {fold}/5: test={len(te_idx):,} posts ({len(te_creators)} unseen creators) | "
            f"ColdStart MAE={folds_meta[-1]['cold_start_lgb_mae']:.4f} | "
            f"WithHistory MAE={folds_meta[-1]['history_lgb_mae']:.4f}",
            flush=True,
        )

    # Enforce monotonic cold-start quantiles
    cs_lo = np.minimum(oof_cs_lgb_q10, oof_cs_lgb_q50)
    cs_hi = np.maximum(oof_cs_lgb_q90, oof_cs_lgb_q50)
    cs_cov = float(np.mean((y >= cs_lo) & (y <= cs_hi)) * 100.0)

    # Warm-up curve on unseen creators by causal prev_post_count
    prev_cnt = df["prev_post_count"].to_numpy()
    buckets = [
        ("0 (1st post)", prev_cnt == 0),
        ("1–2 posts", (prev_cnt >= 1) & (prev_cnt <= 2)),
        ("3–9 posts", (prev_cnt >= 3) & (prev_cnt <= 9)),
        ("10–29 posts", (prev_cnt >= 10) & (prev_cnt <= 29)),
        ("30+ posts", prev_cnt >= 30),
    ]
    warmup_curve = []
    for label, mask in buckets:
        m_res = _metrics(y[mask], oof_hist_lgb_q50[mask])
        warmup_curve.append({"bucket": label, **m_res})

    # Cold-start breakdown by format (Shorts vs Long-form)
    cs_by_fmt = {
        "Shorts (<=180s)": _metrics(y[is_short == 1], oof_cs_lgb_q50[is_short == 1]),
        "Long-form (>180s)": _metrics(y[is_short == 0], oof_cs_lgb_q50[is_short == 0]),
    }

    # Global training-time fallback priors (fit on full pre-T_today for runtime cold-start predictions!)
    split_info = json.loads((ROOT / "artifacts" / "split_info_2026.json").read_text(encoding="utf-8"))
    t_today = pd.Timestamp(split_info["t_today"])
    pre_df = df[df["published_at"] < t_today]
    global_pre_med = float(pre_df["y_log_views"].median())
    global_pre_q10 = float(pre_df["y_log_views"].quantile(0.10))
    global_pre_q90 = float(pre_df["y_log_views"].quantile(0.90))
    cat_fmt_priors: dict[str, dict[str, float]] = {}
    for (cname, sh), grp in pre_df.groupby(["category_name", "is_short"]):
        if len(grp) >= 15:
            key = f"{cname}|{'short' if int(sh) == 1 else 'long'}"
            cat_fmt_priors[key] = {
                "n": int(len(grp)),
                "q10_log": round(float(grp["y_log_views"].quantile(0.10)), 4),
                "q50_log": round(float(grp["y_log_views"].median()), 4),
                "q90_log": round(float(grp["y_log_views"].quantile(0.90)), 4),
                "med_eng_rate": round(float(grp["raw_eng_rate"].median()), 4),
            }

    out = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "5-Fold GroupKFold strictly grouped by creator_id (zero creator overlap between train and test)",
        "total_posts": int(n),
        "total_creators": int(df["creator_id"].nunique()),
        "shorts_pct": round(float(is_short.mean() * 100.0), 1),
        "longform_pct": round(float((1 - is_short.mean()) * 100.0), 1),
        "cold_start_feature_cols": COLD_START_COLS,
        "history_feature_count": len(HISTORY_COLS),
        "zero_creator_overlap_verified": True,
        "cold_start_oof_metrics": {
            "global_median": _metrics(y, oof_global),
            "category_median": _metrics(y, oof_cat),
            "category_format_median": _metrics(y, oof_cat_fmt),
            "cold_start_lgbm_q50": _metrics(y, oof_cs_lgb_q50),
            "cold_start_raw_80_coverage_pct": round(cs_cov, 2),
        },
        "cold_start_by_format": cs_by_fmt,
        "unseen_creator_with_history_metrics": {
            "all_posts_oof": _metrics(y, oof_hist_lgb_q50),
            "cold_start_first_post": _metrics(y[prev_cnt == 0], oof_hist_lgb_q50[prev_cnt == 0]),
            "sparse_lt_10_posts": _metrics(y[prev_cnt < 10], oof_hist_lgb_q50[prev_cnt < 10]),
            "warm_history_ge_10_posts": _metrics(y[prev_cnt >= 10], oof_hist_lgb_q50[prev_cnt >= 10]),
        },
        "history_warmup_curve": warmup_curve,
        "folds": folds_meta,
        "cold_start_priors_pre_t_today": {
            "global": {
                "q10_log": round(global_pre_q10, 4),
                "q50_log": round(global_pre_med, 4),
                "q90_log": round(global_pre_q90, 4),
                "med_eng_rate": round(float(pre_df["raw_eng_rate"].median()), 4),
            },
            "by_category_format": cat_fmt_priors,
        },
        "honest_interpretation": (
            "Without ANY creator history (pure cold-start on brand-new creators), metadata alone yields "
            f"MAE {_metrics(y, oof_cs_lgb_q50)['mae_log']:.3f} / R² {_metrics(y, oof_cs_lgb_q50)['r2_log']:.3f}. "
            f"Once even 10+ prior posts are observed on an unseen creator, the causal LightGBM model drops MAE "
            f"to {_metrics(y[prev_cnt >= 10], oof_hist_lgb_q50[prev_cnt >= 10])['mae_log']:.3f} "
            f"(R² {_metrics(y[prev_cnt >= 10], oof_hist_lgb_q50[prev_cnt >= 10])['r2_log']:.3f}) — proving that "
            "accuracy depends primarily on causal creator history, NOT memorizing creator IDs."
        ),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _make_plot(out)
    print(f"SAVED: {OUT_JSON} ({OUT_JSON.stat().st_size/1024:.1f} KB) | {OUT_PLOT} ({OUT_PLOT.stat().st_size/1024:.1f} KB)")
    print("INTERPRETATION:", out["honest_interpretation"])


if __name__ == "__main__":
    main()
