"""Train LightGBM + HistGBM Quantile Ensemble & Mondrian CQR (80%) on 2024–2026 Indian YouTube + Shorts.

Evaluates on 6,231 strictly unseen future posts (>= 2026-11-13):
- Check 1 & 2A: Global Median, Recent Med-5, Format-Aware Med-5, Recent Mean-5,
  LightGBM q50, HistGBM q50, and Cal-tuned Ensemble q50.
- Check 3: Raw vs. Global CQR vs. Mondrian (Subgroup-Conditional) CQR across Shorts,
  Long-form, and History-depth subgroups.
- Check 4: ₹10L Real-Outcome Backtest (uncapped + flat ₹220 CPM) + Jensen's inequality audit.
- Exports fixed-seed 100-post sample (artifacts/llm_baseline_sample_100_2026.json) for Check 2B!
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
from sklearn.ensemble import HistGradientBoostingRegressor

from features_2026 import FEATURE_COLS_2026

ROOT = Path(__file__).resolve().parents[1]
IN_FEATURES = ROOT / "data" / "processed" / "posts_features_2026.parquet"
IN_PRICING = ROOT / "data" / "processed" / "creator_pricing_simulated_2026.csv"
MODELS_DIR = ROOT / "models_2026"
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


def _mondrian_group(df: pd.DataFrame) -> np.ndarray:
    """Subgroup key for Mondrian CQR: (short vs long) x (established vs newer history)."""
    is_s = df["is_short"].to_numpy()
    ppc = df["hist_fmt_prev_count"].to_numpy()
    groups = np.empty(len(df), dtype=object)
    for i in range(len(df)):
        fmt = "short" if is_s[i] == 1 else "long"
        depth = "low" if ppc[i] < 10 else ("mid" if ppc[i] < 40 else "high")
        groups[i] = f"{fmt}_{depth}"
    return groups


def _run_greedy_bt(df_c: pd.DataFrame, budget_inr: int, price_col: str, score_col: str, label: str) -> dict:
    ranked = df_c.sort_values(score_col, ascending=False)
    spent = 0
    picked = []
    for row in ranked.itertuples(index=False):
        p = int(getattr(row, price_col))
        if spent + p <= budget_inr:
            spent += p
            picked.append(row)
    if not picked:
        return {"strategy": label, "creators_picked": 0, "spent_inr": 0, "realized_views": 0}
    pdf = pd.DataFrame(picked)
    rv = float(pdf["actual_next_post_views"].sum())
    re_ = float(pdf["actual_next_post_eng"].sum())
    pm = float(pdf["pred_mid_views"].sum())
    return {
        "strategy": label,
        "creators_picked": int(len(pdf)),
        "spent_inr": int(spent),
        "utilization_pct": round(spent / budget_inr * 100.0, 1),
        "realized_views": int(round(rv)),
        "realized_engagements": int(round(re_)),
        "realized_cpm_inr": round(spent / max(rv, 1.0) * 1000.0, 2),
        "predicted_views_mid": int(round(pm)),
        "pred_to_realized_ratio": round(pm / max(rv, 1.0), 3),
        "shorts_picked": int(pdf["is_short"].sum()),
    }


def _make_plots(
    metrics_overall: dict,
    by_format: dict,
    cal_summary: dict,
    test_df: pd.DataFrame,
    m_lo: np.ndarray,
    m_mid: np.ndarray,
    m_hi: np.ndarray,
    bt_main: dict,
) -> None:
    plt.rcParams.update({
        "figure.facecolor": "#FFFDF8",
        "axes.facecolor": "#FFFDF8",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 1.3,
        "font.size": 9,
    })

    # --- Plot 1: Baselines + Ensemble + Format Breakdown ---
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))
    labels = ["Global\nMedian", "Recent\nMed-5", "Format\nMed-5", "LightGBM\nq50", "HistGBM\nq50", "Ensemble\n(Blend)"]
    vals = [
        metrics_overall["global_median"]["mae_log"],
        metrics_overall["creator_recent_med5"]["mae_log"],
        metrics_overall["creator_format_med5"]["mae_log"],
        metrics_overall["lgbm_q50"]["mae_log"],
        metrics_overall["hgbr_q50"]["mae_log"],
        metrics_overall["ensemble_q50"]["mae_log"],
    ]
    cols = ["#94A3B8", "#64748B", "#93C5FD", "#60A5FA", "#818CF8", "#10B981"]
    bars = axes[0].bar(labels, vals, color=cols, edgecolor="#334155", linewidth=1.2, width=0.62)
    axes[0].set_title("2026 Check 2: Log-Views MAE (Lower = Better, n=6,231)", fontweight="bold", pad=10)
    axes[0].set_ylabel("MAE on log1p(views)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_ylim(0, max(vals) * 1.24)
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.025, f"{v:.3f}", ha="center", fontweight="bold", fontsize=8)
    axes[0].tick_params(axis="x", labelsize=7.5)

    fl = ["Shorts (≤180s)", "Long-form (>180s)"]
    x = np.arange(2)
    w = 0.25
    axes[1].bar(x - w, [by_format["short"]["recent_med5"]["mae_log"], by_format["long"]["recent_med5"]["mae_log"]], w, label="Recent Med-5", color="#94A3B8", edgecolor="#334155")
    axes[1].bar(x, [by_format["short"]["format_med5"]["mae_log"], by_format["long"]["format_med5"]["mae_log"]], w, label="Format Med-5", color="#60A5FA", edgecolor="#334155")
    axes[1].bar(x + w, [by_format["short"]["ensemble_q50"]["mae_log"], by_format["long"]["ensemble_q50"]["mae_log"]], w, label="Our Ensemble", color="#10B981", edgecolor="#334155")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(fl)
    axes[1].set_ylabel("MAE on log1p(views)")
    axes[1].set_title("Why Format-Awareness Matters (Shorts vs. Long-form)", fontweight="bold", pad=10)
    axes[1].legend(frameon=True, facecolor="#FFFDF8", edgecolor="#334155", fontsize=8)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "plot_baselines_2026.png", dpi=170)
    plt.close()

    # --- Plot 2: Raw vs Global CQR vs Mondrian CQR ---
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))
    m_keys = list(cal_summary["mondrian_by_group"].keys())
    m_labels = ["Overall\n(Raw)", "Overall\n(Global CQR)", "Overall\n(Mondrian)"] + [k.replace("_", "\n") for k in m_keys]
    m_vals = [
        cal_summary["raw_coverage_pct"],
        cal_summary["global_cqr_coverage_pct"],
        cal_summary["mondrian_cqr_coverage_pct"],
    ] + [cal_summary["mondrian_by_group"][k]["mondrian_coverage_pct"] for k in m_keys]
    m_cols = ["#CBD5E1", "#60A5FA", "#10B981"] + ["#7DD3FC" if "short" in k else "#C4B5FD" for k in m_keys]
    bars = axes[0].bar(m_labels, m_vals, color=m_cols, edgecolor="#334155", linewidth=1.1, width=0.66)
    axes[0].axhline(80.0, color="#BE123C", linestyle="--", linewidth=1.5, label="Target: 80%")
    axes[0].set_ylim(0, 106)
    axes[0].set_ylabel("Empirical Coverage (%)")
    axes[0].set_title("2026 Check 3: Global vs. Mondrian 80% CQR", fontweight="bold", pad=10)
    axes[0].legend(frameon=True, facecolor="#FFFDF8", edgecolor="#334155", fontsize=7.8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(bars, m_vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=6.9, fontweight="bold")
    axes[0].tick_params(axis="x", labelsize=6.8)

    rng = np.random.default_rng(2026)
    sidx = rng.choice(len(test_df), size=min(45, len(test_df)), replace=False)
    sidx = sidx[np.argsort(m_mid[sidx])]
    y_act = test_df["y_log_views"].to_numpy()[sidx]
    xs = np.arange(len(sidx))
    inside = (y_act >= m_lo[sidx]) & (y_act <= m_hi[sidx])
    axes[1].fill_between(xs, m_lo[sidx], m_hi[sidx], color="#38BDF8", alpha=0.22, label="Mondrian 80% band")
    axes[1].plot(xs, m_mid[sidx], color="#0369A1", linewidth=1.5, label="Ensemble q50")
    axes[1].scatter(xs[inside], y_act[inside], color="#059669", s=20, zorder=5, label="Actual (inside)")
    axes[1].scatter(xs[~inside], y_act[~inside], color="#BE123C", s=24, marker="x", zorder=6, label="Actual (outside)")
    axes[1].set_title("45 Random Unseen 2026 Posts vs. Mondrian Band", fontweight="bold", pad=10)
    axes[1].set_xlabel("Posts sorted by predicted views")
    axes[1].set_ylabel("log1p(views)")
    axes[1].legend(frameon=True, facecolor="#FFFDF8", edgecolor="#334155", fontsize=7.5, loc="upper left")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "plot_calibration_2026.png", dpi=170)
    plt.close()

    # --- Plot 3: 2026 ₹10L Backtest ---
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    sn = ["Biggest Creators\n(Total Views)", "Recent Med-5\n/ Price", "Our Ensemble\n/ Price"]
    rv = [
        bt_main["naive_biggest"]["realized_views"] / 1e6,
        bt_main["recent_med5_per_inr"]["realized_views"] / 1e6,
        bt_main["our_ensemble"]["realized_views"] / 1e6,
    ]
    cp = [
        bt_main["naive_biggest"]["realized_cpm_inr"],
        bt_main["recent_med5_per_inr"]["realized_cpm_inr"],
        bt_main["our_ensemble"]["realized_cpm_inr"],
    ]
    cs = ["#94A3B8", "#60A5FA", "#10B981"]
    b1 = axes[0].bar(sn, rv, color=cs, edgecolor="#334155", linewidth=1.2, width=0.55)
    axes[0].set_title("2026 Check 4: ₹10L Realized Views (Higher = Better)", fontweight="bold", pad=10)
    axes[0].set_ylabel("Actual Unseen Views (Millions)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_ylim(0, max(rv) * 1.24)
    for b, v in zip(b1, rv):
        axes[0].text(b.get_x() + b.get_width() / 2, v + max(rv) * 0.03, f"{v:.1f}M", ha="center", fontweight="bold")

    b2 = axes[1].bar(sn, cp, color=cs, edgecolor="#334155", linewidth=1.2, width=0.55)
    axes[1].set_title("2026 Check 4: Realized CPM (Lower = Better)", fontweight="bold", pad=10)
    axes[1].set_ylabel("Actual CPM (₹ INR, Simulated Fees)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].set_ylim(0, max(cp) * 1.24)
    for b, v in zip(b2, cp):
        axes[1].text(b.get_x() + b.get_width() / 2, v + max(cp) * 0.03, f"₹{v:,.0f}", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "plot_backtest_2026.png", dpi=170)
    plt.close()


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(IN_FEATURES)
    pricing = pd.read_csv(IN_PRICING)

    # LightGBM categorical; HGBR numeric copy
    df_lgb = df.copy()
    df_lgb["category_id"] = df_lgb["category_id"].astype("category")
    train_l = df_lgb[df_lgb["split"] == "train"].copy()
    cal_l = df_lgb[df_lgb["split"] == "cal"].copy()
    test_l = df_lgb[df_lgb["split"] == "test"].copy()

    cat_cats = [int(c) for c in train_l["category_id"].cat.categories]
    X_tr_l, y_tr = train_l[FEATURE_COLS_2026], train_l["y_log_views"].to_numpy()
    X_ca_l, y_ca = cal_l[FEATURE_COLS_2026], cal_l["y_log_views"].to_numpy()
    X_te_l, y_te = test_l[FEATURE_COLS_2026], test_l["y_log_views"].to_numpy()

    X_tr_h = df.loc[train_l.index, FEATURE_COLS_2026].to_numpy(dtype=np.float32)
    X_ca_h = df.loc[cal_l.index, FEATURE_COLS_2026].to_numpy(dtype=np.float32)
    X_te_h = df.loc[test_l.index, FEATURE_COLS_2026].to_numpy(dtype=np.float32)

    lgb_models, hgbr_models = {}, {}
    for name, alpha in [("q10", 0.10), ("q50", 0.50), ("q90", 0.90)]:
        m_l = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=700,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            verbose=-1,
        )
        m_l.fit(
            X_tr_l, y_tr,
            eval_set=[(X_ca_l, y_ca)],
            categorical_feature=["category_id"],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        lgb_models[name] = m_l
        with (MODELS_DIR / f"lgb_{name}.pkl").open("wb") as f:
            pickle.dump(m_l, f)

        m_h = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=alpha,
            max_iter=450,
            learning_rate=0.04,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.12,
            random_state=42,
        )
        m_h.fit(X_tr_h, y_tr)
        hgbr_models[name] = m_h
        with (MODELS_DIR / f"hgbr_{name}.pkl").open("wb") as f:
            pickle.dump(m_h, f)

    # Tune blend weight w (LightGBM vs HistGBM) strictly on CAL split!
    c_l_q50 = lgb_models["q50"].predict(X_ca_l)
    c_h_q50 = hgbr_models["q50"].predict(X_ca_h)
    best_w, best_mae = 0.5, 1e9
    for w in (0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0):
        pred = w * c_l_q50 + (1.0 - w) * c_h_q50
        mae = float(np.mean(np.abs(y_ca - pred)))
        if mae < best_mae:
            best_mae, best_w = mae, w

    def _blend(q: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lp = lgb_models[q].predict(X_te_l)
        hp = hgbr_models[q].predict(X_te_h)
        cl = lgb_models[q].predict(X_ca_l)
        ch = hgbr_models[q].predict(X_ca_h)
        return (
            best_w * cl + (1.0 - best_w) * ch,
            lp,
            best_w * lp + (1.0 - best_w) * hp,
        )

    c_lo, t_l_lo, raw_lo = _blend("q10")
    c_mid, t_l_mid, t_mid = _blend("q50")
    c_hi, t_l_hi, raw_hi = _blend("q90")
    t_h_mid = hgbr_models["q50"].predict(X_te_h)

    # --- CHECK 3: Global CQR vs Mondrian (Subgroup-Conditional) CQR ---
    cal_scores = np.maximum(c_lo - y_ca, y_ca - c_hi)
    n_cal = len(cal_scores)
    q_level = min(1.0, float(np.ceil((n_cal + 1) * 0.80) / n_cal))
    q_hat_global = float(np.quantile(cal_scores, q_level))

    cal_groups = _mondrian_group(cal_l)
    test_groups = _mondrian_group(test_l)
    mondrian_q: dict[str, float] = {}
    for gname in sorted(np.unique(cal_groups)):
        sc_g = cal_scores[cal_groups == gname]
        if len(sc_g) >= 25:
            ql = min(1.0, float(np.ceil((len(sc_g) + 1) * 0.80) / len(sc_g)))
            mondrian_q[str(gname)] = round(float(np.quantile(sc_g, ql)), 4)
        else:
            mondrian_q[str(gname)] = round(q_hat_global, 4)

    g_lo = np.minimum(raw_lo - q_hat_global, t_mid)
    g_hi = np.maximum(raw_hi + q_hat_global, t_mid)

    t_q_vec = np.array([mondrian_q.get(str(g), q_hat_global) for g in test_groups])
    m_lo = np.minimum(raw_lo - t_q_vec, t_mid)
    m_hi = np.maximum(raw_hi + t_q_vec, t_mid)

    # Baselines strictly causal
    train_gmed = float(np.median(y_tr))
    base_global = np.full_like(y_te, train_gmed)
    base_med5 = test_l["hist_log_views_med_5"].fillna(train_gmed).to_numpy()
    base_fmt_med5 = test_l["hist_fmt_log_views_med_5"].fillna(test_l["hist_log_views_med_5"]).fillna(train_gmed).to_numpy()
    base_mean5 = test_l["hist_log_views_mean_5"].fillna(train_gmed).to_numpy()

    metrics_overall = {
        "global_median": compute_metrics(y_te, base_global),
        "creator_recent_med5": compute_metrics(y_te, base_med5),
        "creator_format_med5": compute_metrics(y_te, base_fmt_med5),
        "creator_recent_mean5": compute_metrics(y_te, base_mean5),
        "lgbm_q50": compute_metrics(y_te, t_l_mid),
        "hgbr_q50": compute_metrics(y_te, t_h_mid),
        "ensemble_q50": compute_metrics(y_te, t_mid),
    }

    # Format breakdown (Shorts vs Long-form)
    is_s_te = test_l["is_short"].to_numpy()
    by_format = {}
    for fname, mask in [("short", is_s_te == 1), ("long", is_s_te == 0)]:
        by_format[fname] = {
            "n": int(mask.sum()),
            "recent_med5": compute_metrics(y_te[mask], base_med5[mask]),
            "format_med5": compute_metrics(y_te[mask], base_fmt_med5[mask]),
            "ensemble_q50": compute_metrics(y_te[mask], t_mid[mask]),
            "mondrian_coverage_pct": round(float(np.mean((y_te[mask] >= m_lo[mask]) & (y_te[mask] <= m_hi[mask])) * 100.0), 2),
        }

    # Category breakdown
    cat_bd = {}
    for cname, grp in test_l.groupby("category_name"):
        if len(grp) >= 120:
            pos = test_l.index.get_indexer(grp.index)
            cat_bd[str(cname)] = {
                "n": int(len(pos)),
                "ensemble_q50": compute_metrics(y_te[pos], t_mid[pos]),
                "format_med5": compute_metrics(y_te[pos], base_fmt_med5[pos]),
            }

    # Calibration summary (Raw vs Global CQR vs Mondrian CQR)
    raw_in = (y_te >= raw_lo) & (y_te <= raw_hi)
    glob_in = (y_te >= g_lo) & (y_te <= g_hi)
    mon_in = (y_te >= m_lo) & (y_te <= m_hi)
    mon_by_grp = {}
    for gname in sorted(np.unique(test_groups)):
        mk = test_groups == gname
        mon_by_grp[str(gname)] = {
            "n": int(mk.sum()),
            "q_hat": mondrian_q.get(str(gname), round(q_hat_global, 4)),
            "global_cqr_coverage_pct": round(float(np.mean(glob_in[mk]) * 100.0), 2),
            "mondrian_coverage_pct": round(float(np.mean(mon_in[mk]) * 100.0), 2),
            "median_width_log": round(float(np.median((m_hi - m_lo)[mk])), 3),
        }
    cal_summary = {
        "target_coverage_pct": 80.0,
        "global_q_hat_log": round(q_hat_global, 4),
        "raw_coverage_pct": round(float(np.mean(raw_in) * 100.0), 2),
        "global_cqr_coverage_pct": round(float(np.mean(glob_in) * 100.0), 2),
        "mondrian_cqr_coverage_pct": round(float(np.mean(mon_in) * 100.0), 2),
        "mondrian_median_width_log": round(float(np.median(m_hi - m_lo)), 3),
        "mondrian_by_group": mon_by_grp,
    }

    # Feature importance
    fi = pd.DataFrame({
        "feature": FEATURE_COLS_2026,
        "gain": lgb_models["q50"].booster_.feature_importance(importance_type="gain"),
    }).sort_values("gain", ascending=False)
    top_features = [
        {"feature": str(r["feature"]), "gain_pct": round(float(r["gain"] / max(fi["gain"].sum(), 1e-9) * 100.0), 2)}
        for _, r in fi.head(12).iterrows()
    ]

    # --- CHECK 4: ₹10L Real-Outcome Backtest (first unseen post per creator >= T_today) ---
    bt_src = test_l.copy()
    bt_src["pred_lo_views"] = np.expm1(np.maximum(0.0, m_lo))
    bt_src["pred_mid_views"] = np.expm1(np.maximum(0.0, t_mid))
    bt_src["pred_hi_views"] = np.expm1(np.maximum(0.0, m_hi))
    bt_src["recent_med5_views"] = np.expm1(np.maximum(0.0, base_med5))
    bt_src["actual_next_post_eng"] = bt_src["likes"] + bt_src["comment_count"]
    first_fut = (
        bt_src.sort_values("published_at")
        .drop_duplicates("creator_id", keep="first")
        .rename(columns={"views": "actual_next_post_views"})
    )
    bt_df = first_fut.merge(pricing, on="creator_id", how="inner")
    bt_df["ens_views_per_inr"] = bt_df["pred_mid_views"] / bt_df["simulated_price_inr"]
    bt_df["med5_views_per_inr"] = bt_df["recent_med5_views"] / bt_df["simulated_price_inr"]
    bt_df["ens_flat_views_per_inr"] = bt_df["pred_mid_views"] / bt_df["simulated_flat_cpm_price_inr"]

    budget = 1_000_000
    bt_main = {
        "budget_inr": budget,
        "eligible_creators": int(len(bt_df)),
        "our_ensemble": _run_greedy_bt(bt_df, budget, "simulated_price_inr", "ens_views_per_inr", "Spend It Right 2026 (Ensemble / Price)"),
        "recent_med5_per_inr": _run_greedy_bt(bt_df, budget, "simulated_price_inr", "med5_views_per_inr", "Recent Med-5 / Price (No ML)"),
        "naive_biggest": _run_greedy_bt(bt_df, budget, "simulated_price_inr", "pre_total_views", "Biggest Creators (Total Views Proxy)"),
    }
    bt_flat = {
        "our_ensemble_flat": _run_greedy_bt(bt_df, budget, "simulated_flat_cpm_price_inr", "ens_flat_views_per_inr", "Ensemble (Flat ₹220 CPM)"),
        "naive_biggest_flat": _run_greedy_bt(bt_df, budget, "simulated_flat_cpm_price_inr", "pre_total_views", "Biggest Creators (Flat ₹220 CPM)"),
    }

    # Jensen's inequality / Duan smearing audit
    y_act_bt = bt_df["actual_next_post_views"].to_numpy()
    y_pred_bt = bt_df["pred_mid_views"].to_numpy()
    log_res = np.log1p(y_act_bt) - np.log1p(y_pred_bt)
    bias_audit = {
        "n_creators": int(len(bt_df)),
        "median_log_residual": round(float(np.median(log_res)), 4),
        "duan_smearing_factor": round(float(np.mean(np.exp(log_res))), 3),
        "q50_sum_over_actual_ratio": round(float(np.sum(y_pred_bt) / max(np.sum(y_act_bt), 1.0)), 3),
    }

    # Export fixed-seed 100-post sample for fresh Check 2B (zero-shot gpt-oss-120b)
    rng = np.random.default_rng(2026)
    spos = rng.choice(len(test_l), size=min(100, len(test_l)), replace=False)
    llm_rows = []
    for p in spos:
        r = test_l.iloc[p]
        llm_rows.append({
            "post_id": str(r["post_id"]),
            "creator_id": str(r["creator_id"]),
            "category_name": str(r["category_name"]),
            "is_short": int(r["is_short"]),
            "duration_sec": int(r["duration_sec"]),
            "title": str(r["title"])[:140],
            "prev_post_count": int(r["prev_post_count"]),
            "hist_median_views_5": int(round(np.expm1(r["hist_log_views_med_5"]))) if pd.notna(r["hist_log_views_med_5"]) else None,
            "hist_fmt_median_views_5": int(round(np.expm1(r["hist_fmt_log_views_med_5"]))) if pd.notna(r["hist_fmt_log_views_med_5"]) else None,
            "hist_median_eng_rate_5": round(float(r["hist_eng_rate_med_5"]), 4) if pd.notna(r["hist_eng_rate_med_5"]) else None,
            "days_since_prev_post": round(float(r["days_since_prev_post"]), 1) if pd.notna(r["days_since_prev_post"]) else None,
            "actual_views": int(round(r["views"])),
            "model_pred_views_mid": int(round(np.expm1(max(0.0, t_mid[p])))),
            "recent_med5_views": int(round(np.expm1(max(0.0, base_med5[p])))),
        })
    (ARTIFACTS_DIR / "llm_baseline_sample_100_2026.json").write_text(json.dumps(llm_rows, indent=2), encoding="utf-8")

    # Save calibration meta
    cal_meta = {
        "feature_cols": FEATURE_COLS_2026,
        "ensemble_lgb_weight": float(best_w),
        "global_q_hat_log": q_hat_global,
        "mondrian_q_hat_log": mondrian_q,
        "category_categories": cat_cats,
        "train_global_median_log": train_gmed,
    }
    (MODELS_DIR / "calibration_2026.json").write_text(json.dumps(cal_meta, indent=2), encoding="utf-8")

    # Cross-era summary if 2018 artifact exists
    cross_era = {}
    old_val_path = ARTIFACTS_DIR / "validation_summary.json"
    if old_val_path.exists():
        ov = json.loads(old_val_path.read_text(encoding="utf-8"))
        cross_era = {
            "era_2017_2018_trending": {
                "posts": 14858,
                "creators": 690,
                "test_n": ov["check_2_baselines"]["our_lgbm"]["n"],
                "best_model": "LightGBM q50",
                "mae_log": ov["check_2_baselines"]["our_lgbm"]["mae_log"],
                "rmse_log": ov["check_2_baselines"]["our_lgbm"]["rmse_log"],
                "spearman_rho": ov["check_2_baselines"]["our_lgbm"]["spearman_rho"],
                "r2_log": ov["check_2_baselines"]["our_lgbm"]["r2_log"],
                "cqr_coverage_pct": ov["check_3_calibration"]["cqr_coverage_pct"],
            },
            "era_2024_2026_all_uploads_shorts": {
                "posts": int(len(df)),
                "creators": int(df["creator_id"].nunique()),
                "test_n": metrics_overall["ensemble_q50"]["n"],
                "best_model": f"LGBM+HistGBM Ensemble (w={best_w})",
                "mae_log": metrics_overall["ensemble_q50"]["mae_log"],
                "rmse_log": metrics_overall["ensemble_q50"]["rmse_log"],
                "spearman_rho": metrics_overall["ensemble_q50"]["spearman_rho"],
                "r2_log": metrics_overall["ensemble_q50"]["r2_log"],
                "cqr_coverage_pct": cal_summary["mondrian_cqr_coverage_pct"],
            },
        }

    summary = {
        "ensemble_lgb_weight_tuned_on_cal": float(best_w),
        "check_1_temporal_split": metrics_overall["ensemble_q50"],
        "check_2_baselines": metrics_overall,
        "by_format": by_format,
        "category_breakdown": cat_bd,
        "top_features": top_features,
        "check_3_calibration": cal_summary,
        "check_4_backtest_main": bt_main,
        "check_4_backtest_flat_cpm": bt_flat,
        "mean_vs_median_bias_audit": bias_audit,
        "cross_era_comparison": cross_era,
    }
    (ARTIFACTS_DIR / "validation_summary_2026.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _make_plots(metrics_overall, by_format, cal_summary, test_l, m_lo, t_mid, m_hi, bt_main)

    print(f"\n=== 2024–2026 ENSEMBLE (w_lgb={best_w}, n_test={len(y_te):,}) ===")
    for k, v in metrics_overall.items():
        print(f"  {k:22s}: MAE={v['mae_log']:.4f} | RMSE={v['rmse_log']:.4f} | MdAPE={v['mdape_pct']:5.1f}% | rho={v['spearman_rho']:.4f} | R2={v['r2_log']:.4f}")
    print("\n=== SHORTS VS LONG-FORM ===")
    for k, v in by_format.items():
        print(f"  {k:5s} (n={v['n']:4d}): Med5={v['recent_med5']['mae_log']:.4f} | FmtMed5={v['format_med5']['mae_log']:.4f} | Ens={v['ensemble_q50']['mae_log']:.4f} | MondrianCov={v['mondrian_coverage_pct']}%")
    print("\n=== CHECK 3: RAW vs GLOBAL CQR vs MONDRIAN CQR (80% TARGET) ===")
    print(f"  Raw={cal_summary['raw_coverage_pct']}% | Global CQR={cal_summary['global_cqr_coverage_pct']}% | Mondrian CQR={cal_summary['mondrian_cqr_coverage_pct']}%")
    for k, v in mon_by_grp.items():
        print(f"    {k:11s} (n={v['n']:4d}, q̂={v['q_hat']:.3f}): Global={v['global_cqr_coverage_pct']:5.1f}% -> Mondrian={v['mondrian_coverage_pct']:5.1f}%")
    print("\n=== CHECK 4: ₹10L BACKTEST (2026 REAL UNSEEN POSTS) ===")
    for k in ("our_ensemble", "recent_med5_per_inr", "naive_biggest"):
        b = bt_main[k]
        print(f"  {b['strategy']:40s}: n={b['creators_picked']:2d} | ₹{b['spent_inr']:,} | {b['realized_views']:,} views | CPM=₹{b['realized_cpm_inr']}")
    print("\n=== TOP 8 FEATURES ===")
    print([(f["feature"], f["gain_pct"]) for f in top_features[:8]])
    print("\n=== BIAS AUDIT ===")
    print(bias_audit)


if __name__ == "__main__":
    main()
