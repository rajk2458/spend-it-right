"""Phase 4 — Creator & Category Performance Drift Detection (Non-Accusatory).

Monitors statistical shifts strictly using real public post history and model errors:
  1. Creator-level sudden drops & unexplained spikes (Mann-Whitney U + log-median shift,
     comparing recent 6 posts vs. prior baseline on same creator).
  2. Creator format shifts (Short <=180s share jumping >= 30 percentage points).
  3. Insufficient history (<10 prior posts) & stale statistics (>45 days since last upload).
  4. Category & format distribution drift between Train and Unseen Test (PSI + KS test).
  5. Model prediction error drift (Calibration-window MAE vs. Test-window MAE overall,
     by format, and by category using our real trained LightGBM q50 model).

Never labels any creator fraudulent — flags reliability changes for human review.
"""

from __future__ import annotations

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, mannwhitneyu
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[2]
IN_FEAT = ROOT / "data" / "processed" / "posts_features_2026.parquet"
SPLIT_FILE = ROOT / "artifacts" / "split_info_2026.json"
MODELS_DIR = ROOT / "models_2026"
OUT_JSON = ROOT / "artifacts" / "drift_report_2026.json"
OUT_PLOT = ROOT / "artifacts" / "plot_drift_2026.png"


def _psi(expected: np.ndarray, actual: np.ndarray, bins: int = 8) -> float:
    """Population Stability Index (PSI). <0.10 stable, 0.10–0.25 moderate, >=0.25 major shift."""
    expected = np.asarray(expected, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    if len(expected) < 10 or len(actual) < 10:
        return 0.0
    qs = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(expected, qs))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    e_cnt, _ = np.histogram(expected, bins=edges)
    a_cnt, _ = np.histogram(actual, bins=edges)
    e_p = np.clip(e_cnt / max(e_cnt.sum(), 1), 1e-4, 1.0)
    a_p = np.clip(a_cnt / max(a_cnt.sum(), 1), 1e-4, 1.0)
    return float(np.sum((a_p - e_p) * np.log(a_p / e_p)))


def _severity_from_score(score: float, med_thr: float, high_thr: float) -> str:
    if score >= high_thr:
        return "High"
    if score >= med_thr:
        return "Medium"
    if score > 0:
        return "Low"
    return "None"


def compute_creator_drift_map(pre_df: pd.DataFrame, t_today: pd.Timestamp) -> dict[str, dict[str, Any]]:
    """Fast runtime creator drift profiles strictly using pre-T_today history."""
    out: dict[str, dict[str, Any]] = {}
    has_fmt = "is_short" in pre_df.columns
    detect_date = t_today.strftime("%Y-%m-%d")

    for cid, grp in pre_df.sort_values("published_at").groupby("creator_id"):
        n = len(grp)
        y = grp["y_log_views"].to_numpy(dtype=np.float64)
        last_ts = grp["published_at"].max()
        days_stale = float((t_today - last_ts).total_seconds() / 86400.0)
        flags: list[str] = []
        severity_rank = 0
        drift_type = "Stable"
        evidence_parts: list[str] = []
        suggested = "No action needed — historical reach pattern is stable."
        log_shift = 0.0
        p_val = 1.0
        fmt_shift_pp = 0.0

        # 1. Stale creator check
        if days_stale > 45.0:
            flags.append(f"Stale history ({days_stale:.0f} days since last observed upload)")
            severity_rank = max(severity_rank, 1)
            drift_type = "Stale Statistics"
            suggested = "Confirm creator is still posting actively before booking."

        # 2. Insufficient history
        if n < 10:
            flags.append(f"Insufficient observations ({n} prior posts < 10)")
            severity_rank = max(severity_rank, 2 if n < 6 else 1)
            if drift_type == "Stable":
                drift_type = "Insufficient History"
            suggested = "Use cold-start priors or cap to 1 small pilot post until 10+ posts exist."

        # 3. Sudden performance drop or unexplained spike (recent 6 vs. prior baseline)
        if n >= 14:
            recent = y[-6:]
            prior = y[:-6][-24:]  # cap baseline window to keep responsive
            rec_med = float(np.median(recent))
            pri_med = float(np.median(prior))
            log_shift = rec_med - pri_med
            ratio = float(np.exp(np.clip(log_shift, -5.0, 5.0)))
            try:
                p_val = float(mannwhitneyu(recent, prior, alternative="two-sided").pvalue)
            except Exception:
                p_val = 1.0

            if log_shift <= -0.85 and p_val < 0.05:
                flags.append(f"Recent 6 posts dropped {(1.0 - ratio)*100:.0f}% vs. prior baseline (p={p_val:.3f})")
                severity_rank = max(severity_rank, 3 if log_shift <= -1.35 else 2)
                drift_type = "Performance Drop"
                evidence_parts.append(f"log-shift {log_shift:+.2f} (Mann-Whitney p={p_val:.3f})")
                suggested = "Anchor planning to recent 6 posts rather than older highs; review creative change."
            elif log_shift >= 0.90 and p_val < 0.05:
                flags.append(f"Recent 6 posts jumped {ratio:.2f}× vs. prior baseline (p={p_val:.3f})")
                severity_rank = max(severity_rank, 2)
                drift_type = "Unexplained Spike"
                evidence_parts.append(f"log-shift {log_shift:+.2f} (Mann-Whitney p={p_val:.3f})")
                suggested = "Check whether surge is organic format breakout or one-off viral event before scaling spend."

        # 4. Format shift (Shorts vs Long-form)
        if has_fmt and n >= 16:
            sh = grp["is_short"].to_numpy(dtype=np.float64)
            rec_sh = float(np.mean(sh[-8:]))
            pri_sh = float(np.mean(sh[:-8][-24:]))
            fmt_shift_pp = (rec_sh - pri_sh) * 100.0
            if abs(fmt_shift_pp) >= 30.0:
                dir_txt = "toward Shorts" if fmt_shift_pp > 0 else "toward Long-form"
                flags.append(f"Format mix shifted {fmt_shift_pp:+.0f}pp {dir_txt} ({pri_sh*100:.0f}%→{rec_sh*100:.0f}% Shorts)")
                severity_rank = max(severity_rank, 2)
                if drift_type == "Stable":
                    drift_type = "Format Shift"
                suggested = "Use format-matched history (Short→Short or Long→Long) and specify deliverable format in brief."

        sev_map = {0: "None", 1: "Low", 2: "Medium", 3: "High"}
        severity = sev_map[severity_rank]
        warning = (
            None
            if severity == "None"
            else f"{severity} reliability warning ({drift_type}): {flags[0]}"
        )
        out[str(cid)] = {
            "creator_id": str(cid),
            "drift_type": drift_type,
            "severity": severity,
            "detection_date": detect_date,
            "days_since_last_post": round(days_stale, 1),
            "prior_posts": int(n),
            "recent_log_shift": round(float(log_shift), 3),
            "mann_whitney_p": round(float(p_val), 4),
            "format_shift_pp": round(float(fmt_shift_pp), 1),
            "evidence": "; ".join(flags) if flags else "No statistically significant shift vs. historical baseline.",
            "suggested_response": suggested,
            "reliability_warning": warning,
        }
    return out


def _make_plot(report: dict[str, Any]) -> None:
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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.0), dpi=160)

    # Panel 1: Category Distribution Drift (PSI: Train vs Test)
    cats = sorted(report["category_drift"].values(), key=lambda r: r["psi"])
    labels = [c["category_name"].replace("Science & Technology", "Sci & Tech") for c in cats]
    psis = [c["psi"] for c in cats]
    colors = ["#D946EF" if v >= 0.25 else ("#F59E0B" if v >= 0.10 else "#0D9488") for v in psis]
    ax1.barh(labels, psis, color=colors, height=0.6)
    ax1.axvline(0.10, linestyle="--", color="#B45309", linewidth=1.3, label="Moderate (0.10)")
    ax1.axvline(0.25, linestyle="--", color="#BE185D", linewidth=1.3, label="Major (0.25)")
    ax1.set_xlabel("Population Stability Index (PSI: Train vs. Test)")
    ax1.set_title("Category View-Distribution Drift (PSI)", fontweight="bold", pad=10)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#B7C6DA", fontsize=7.6)
    ax1.grid(axis="x", linestyle="--", alpha=0.45, color="#9FB2CA")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: Model Error Drift (Calibration MAE vs Unseen Future Test MAE)
    err_cats = sorted(report["model_error_drift"]["by_category"], key=lambda r: r["delta_mae"])
    e_labels = [c["category_name"].replace("Science & Technology", "Sci & Tech") for c in err_cats]
    y = np.arange(len(e_labels))
    h = 0.36
    ax2.barh(y - h / 2, [c["cal_mae"] for c in err_cats], height=h, color="#60A5FA", label="Cal Window MAE")
    ax2.barh(y + h / 2, [c["test_mae"] for c in err_cats], height=h, color="#7C3AED", label="Unseen Test MAE")
    ax2.set_yticks(y)
    ax2.set_yticklabels(e_labels, fontsize=8.3)
    ax2.set_xlabel("MAE on log1p(views)")
    ax2.set_title("Model Error Drift: Cal vs. Future Test", fontweight="bold", pad=10)
    ax2.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#B7C6DA", fontsize=7.6)
    ax2.grid(axis="x", linestyle="--", alpha=0.45, color="#9FB2CA")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.5)
    OUT_PLOT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PLOT, bbox_inches="tight", facecolor="#DCE7F5")
    plt.close(fig)


def generate_drift_report() -> dict[str, Any]:
    df = pd.read_parquet(IN_FEAT).copy()
    sp = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    t_cal = pd.Timestamp(sp["t_cal"])
    t_today = pd.Timestamp(sp["t_today"])

    train = df[df["published_at"] < t_cal]
    cal = df[(df["published_at"] >= t_cal) & (df["published_at"] < t_today)]
    test = df[df["published_at"] >= t_today]
    pre = df[df["published_at"] < t_today]

    # 1. Creator-level drift profiles
    cmap = compute_creator_drift_map(pre, t_today)
    counts_by_type: dict[str, int] = {}
    counts_by_sev: dict[str, int] = {}
    for rec in cmap.values():
        counts_by_type[rec["drift_type"]] = counts_by_type.get(rec["drift_type"], 0) + 1
        counts_by_sev[rec["severity"]] = counts_by_sev.get(rec["severity"], 0) + 1

    top_flagged = sorted(
        [r for r in cmap.values() if r["severity"] in ("High", "Medium")],
        key=lambda r: (0 if r["severity"] == "High" else 1, -abs(r["recent_log_shift"]), -abs(r["format_shift_pp"])),
    )[:12]

    # 2. Format-level drift (Shorts vs Long-form)
    format_drift: dict[str, Any] = {}
    for label, val in [("Shorts (<=180s)", 1), ("Long-form (>180s)", 0)]:
        tr_y = train.loc[train["is_short"] == val, "y_log_views"].to_numpy()
        te_y = test.loc[test["is_short"] == val, "y_log_views"].to_numpy()
        psi_val = _psi(tr_y, te_y)
        ks_res = ks_2samp(tr_y, te_y)
        format_drift[label] = {
            "train_n": int(len(tr_y)),
            "test_n": int(len(te_y)),
            "train_med_views": int(round(np.expm1(np.median(tr_y)))),
            "test_med_views": int(round(np.expm1(np.median(te_y)))),
            "psi": round(psi_val, 4),
            "ks_stat": round(float(ks_res.statistic), 4),
            "ks_p_value": round(float(ks_res.pvalue), 5),
            "severity": _severity_from_score(psi_val, 0.10, 0.25),
        }

    # 3. Category-level drift (Train vs Test, categories with >= 60 test posts)
    category_drift: dict[str, dict[str, Any]] = {}
    for cname in sorted(test["category_name"].dropna().unique()):
        tr_y = train.loc[train["category_name"] == cname, "y_log_views"].to_numpy()
        te_y = test.loc[test["category_name"] == cname, "y_log_views"].to_numpy()
        if len(tr_y) < 50 or len(te_y) < 60:
            continue
        psi_val = _psi(tr_y, te_y)
        ks_res = ks_2samp(tr_y, te_y)
        category_drift[str(cname)] = {
            "category_name": str(cname),
            "train_n": int(len(tr_y)),
            "test_n": int(len(te_y)),
            "psi": round(psi_val, 4),
            "ks_stat": round(float(ks_res.statistic), 4),
            "ks_p_value": round(float(ks_res.pvalue), 5),
            "severity": _severity_from_score(psi_val, 0.10, 0.25),
            "med_views_change_pct": round(float((np.expm1(np.median(te_y)) / max(np.expm1(np.median(tr_y)), 1.0) - 1.0) * 100.0), 1),
        }

    # 4. Model prediction error drift (Cal vs Test using trained LightGBM q50)
    meta = json.loads((MODELS_DIR / "calibration_2026.json").read_text(encoding="utf-8"))
    fcols = meta["feature_cols"]
    cat_levels = [int(c) for c in meta["category_categories"]]
    with (MODELS_DIR / "lgb_q50.pkl").open("rb") as f:
        m50 = pickle.load(f)

    def _predict_mae(sub: pd.DataFrame) -> np.ndarray:
        X = sub[fcols].copy()
        X["category_id"] = pd.Categorical(X["category_id"].astype(int), categories=cat_levels)
        return m50.predict(X)

    cal_pred = _predict_mae(cal)
    test_pred = _predict_mae(test)
    cal_mae_all = float(mean_absolute_error(cal["y_log_views"], cal_pred))
    test_mae_all = float(mean_absolute_error(test["y_log_views"], test_pred))

    err_by_cat = []
    for cname in sorted(category_drift.keys()):
        cm = (cal["category_name"] == cname).to_numpy()
        tm = (test["category_name"] == cname).to_numpy()
        if cm.sum() >= 30 and tm.sum() >= 30:
            c_m = float(mean_absolute_error(cal.loc[cm, "y_log_views"], cal_pred[cm]))
            t_m = float(mean_absolute_error(test.loc[tm, "y_log_views"], test_pred[tm]))
            err_by_cat.append({
                "category_name": cname,
                "cal_n": int(cm.sum()),
                "test_n": int(tm.sum()),
                "cal_mae": round(c_m, 4),
                "test_mae": round(t_m, 4),
                "delta_mae": round(t_m - c_m, 4),
                "status": "Degraded" if (t_m - c_m) >= 0.12 else ("Improved" if (t_m - c_m) <= -0.05 else "Stable"),
            })

    # Residuals for error distribution histogram on Research Dashboard
    test_res = test["y_log_views"].to_numpy() - test_pred
    hist_counts, hist_edges = np.histogram(np.clip(test_res, -4.0, 4.0), bins=16, range=(-4.0, 4.0))

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "detection_date": t_today.strftime("%Y-%m-%d"),
        "methods": {
            "creator_shift": "Two-sided Mann-Whitney U test (p < 0.05) + log-median shift (recent 6 vs prior 24 posts)",
            "format_shift": "Absolute change >= 30pp in Short (<=180s) upload share (recent 8 vs prior 24 posts)",
            "distribution_drift": "Population Stability Index (PSI: <0.10 stable, 0.10–0.25 moderate, >=0.25 major) + two-sample KS test",
            "error_drift": "LightGBM q50 MAE(log1p) on calibration window vs unseen future test window",
        },
        "non_accusatory_note": (
            "Drift flags indicate changed audience behavior, format shifts, or stale history — "
            "NOT creator fraud. Review analytics before scaling spend."
        ),
        "creator_summary": {
            "total_creators_monitored": len(cmap),
            "by_type": counts_by_type,
            "by_severity": counts_by_sev,
            "high_or_medium_flagged_count": sum(1 for r in cmap.values() if r["severity"] in ("High", "Medium")),
        },
        "top_flagged_creators": top_flagged,
        "format_drift": format_drift,
        "category_drift": category_drift,
        "model_error_drift": {
            "cal_n": int(len(cal)),
            "test_n": int(len(test)),
            "overall_cal_mae": round(cal_mae_all, 4),
            "overall_test_mae": round(test_mae_all, 4),
            "overall_delta_mae": round(test_mae_all - cal_mae_all, 4),
            "overall_status": "Degraded" if (test_mae_all - cal_mae_all) >= 0.08 else "Stable",
            "by_category": err_by_cat,
        },
        "test_residual_distribution": {
            "bin_edges": [round(float(x), 2) for x in hist_edges],
            "counts": [int(c) for c in hist_counts],
            "median_residual": round(float(np.median(test_res)), 4),
            "iqr_residual": round(float(np.percentile(test_res, 75) - np.percentile(test_res, 25)), 4),
            "within_1_log_pct": round(float(np.mean(np.abs(test_res) <= 1.0) * 100.0), 1),
        },
        "shorts_regime_shift": sp.get("shorts_regime_shift_check", {}),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _make_plot(report)
    print(
        f"SAVED DRIFT: {OUT_JSON} ({OUT_JSON.stat().st_size/1024:.1f} KB) | "
        f"Cal MAE={cal_mae_all:.4f} -> Test MAE={test_mae_all:.4f} | "
        f"Flagged creators={report['creator_summary']['high_or_medium_flagged_count']}/{len(cmap)}"
    )
    return report


if __name__ == "__main__":
    generate_drift_report()
