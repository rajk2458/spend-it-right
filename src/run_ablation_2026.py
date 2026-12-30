"""Controlled 6-Way Agent Ablation (+ Popularity Context) on 2024–2026 Indian YouTube + Shorts.

Evaluates every variant on the exact same unseen future window (>= 2026-11-13, n=230 eligible creators)
under the same ₹10L budget & practical campaign cap (max 15 creators).
Saves artifacts/ablation_summary_2026.json and artifacts/plot_ablation_2026.png.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agents.campaign_auditor import CampaignAuditor
from agents.influencer_intel import InfluencerIntel
from agents.trend_scout import TrendScout, extract_topic_tags
from engine.conflict_resolver import resolve_creator

ARTIFACTS_DIR = ROOT / "artifacts"
IN_FEATURES = ROOT / "data" / "processed" / "posts_features_2026.parquet"
IN_PRICING = ROOT / "data" / "processed" / "creator_pricing_simulated_2026.csv"
SPLIT_INFO = ARTIFACTS_DIR / "split_info_2026.json"

DEFAULT_BRIEF = "We are launching a sunscreen for college students and we have ₹10 lakh."


def _sim(
    df: pd.DataFrame,
    budget_inr: int,
    price_col: str,
    score_col: str,
    label: str,
    role_note: str,
    max_creators: int = 15,
    enforce_review_cap: bool = False,
    max_review_share: float = 0.15,
    max_single_share: float = 0.35,
    exclude_col: str | None = None,
) -> tuple[dict[str, Any], set[str]]:
    ranked = df.sort_values(score_col, ascending=False)
    spent = 0
    rev_spent = 0
    picked = []
    for row in ranked.itertuples(index=False):
        if exclude_col and bool(getattr(row, exclude_col)):
            continue
        if len(picked) >= max_creators:
            break
        price = int(getattr(row, price_col))
        if spent + price > budget_inr:
            continue
        is_rev = getattr(row, "audit_status") == "Needs Review"
        if enforce_review_cap and is_rev:
            if rev_spent + price > budget_inr * max_review_share or price > budget_inr * 0.12:
                continue
        elif price > budget_inr * max_single_share and len(picked) > 0:
            continue
        spent += price
        if is_rev:
            rev_spent += price
        picked.append(row)

    pdf = pd.DataFrame(picked)
    picked_ids = set(pdf["creator_id"].astype(str).tolist()) if not pdf.empty else set()
    rv = float(pdf["actual_next_post_views"].sum())
    pm = float(pdf["pred_views_mid"].sum())
    rev_sum = float(pdf.loc[pdf["audit_status"] == "Needs Review", price_col].sum())
    core_adj = float(pdf.loc[pdf["category_fit_tier"].isin(["Core", "Adjacent"]), price_col].sum() / max(spent, 1) * 100.0)
    return (
        {
            "strategy": label,
            "role_note": role_note,
            "creators_picked": int(len(pdf)),
            "spent_inr": int(spent),
            "budget_utilization_pct": round(spent / max(budget_inr, 1) * 100.0, 1),
            "predicted_views": int(round(pm)),
            "realized_views": int(round(rv)),
            "realized_cpm_inr": round(spent / max(rv, 1.0) * 1000.0, 2),
            "pred_to_realized_ratio": round(pm / max(rv, 1.0), 3),
            "needs_review_spend_pct": round(rev_sum / max(spent, 1) * 100.0, 1),
            "needs_review_budget_pct": round(rev_sum / max(budget_inr, 1) * 100.0, 1),
            "core_adj_fit_spend_pct": round(core_adj, 1),
            "selected_ids": sorted(picked_ids),
        },
        picked_ids,
    )


def main() -> None:
    split = json.loads(SPLIT_INFO.read_text(encoding="utf-8"))
    t_today = pd.Timestamp(split["t_today"])
    df = pd.read_parquet(IN_FEATURES)
    pricing = pd.read_csv(IN_PRICING)

    pre_df = df[df["published_at"] < t_today].copy()
    test_df = df[df["split"] == "test"].copy()
    first_fut = (
        test_df.sort_values("published_at")
        .drop_duplicates("creator_id", keep="first")
        [["creator_id", "views", "likes", "comment_count", "is_short"]]
        .rename(columns={"views": "actual_next_post_views"})
    )

    scout = TrendScout(pre_df, t_today)
    intel_agent = InfluencerIntel(pre_df, t_today)
    auditor = CampaignAuditor(pre_df)

    goal_topics = extract_topic_tags(DEFAULT_BRIEF)
    intel_map = intel_agent.predict_all()
    audit_map = auditor.audit_all(DEFAULT_BRIEF)
    cat_map = dict(zip(pricing["creator_id"], pricing["primary_category_name"].astype(str)))
    price_map = dict(zip(pricing["creator_id"], pricing["simulated_price_inr"].astype(int)))
    tot_map = dict(zip(pricing["creator_id"], pricing["pre_total_views"].astype(float)))

    budget = 1_000_000
    rows = []
    for fut in first_fut.itertuples(index=False):
        cid = str(fut.creator_id)
        if cid not in intel_map or cid not in audit_map or cid not in price_map:
            continue
        intel = intel_map[cid]
        audit = audit_map[cid]
        price = price_map[cid]
        cat = cat_map[cid]
        trend = scout.score_creator(cid, cat, goal_topics=goal_topics)
        policy = resolve_creator(intel, trend, audit, price, budget, risk_mode="balanced")
        t_mult = float(policy["effective_trend_multiplier"])
        fit = float(audit["brand_fit_score"])
        fit_w = max(0.05, fit ** 1.45)
        apen = float(audit["audit_penalty"])
        upen = float(policy["uncertainty_penalty"])
        raw_mid = float(intel["pred_views_mid"])
        raw_eng = float(intel["pred_engagements_mid"])
        rm5 = max(float(intel["recent_5_views_median"]), 1.0)

        rows.append({
            "creator_id": cid,
            "simulated_price_inr": price,
            "actual_next_post_views": float(fut.actual_next_post_views),
            "pre_total_views": tot_map[cid],
            "pred_views_mid": raw_mid,
            "audit_status": audit["status"],
            "category_fit_tier": audit["category_fit_tier"],
            "excluded_by_policy": bool(policy["excluded"]),
            "score_rm5": rm5 / max(price, 1),
            "score_ml": raw_mid / max(price, 1),
            "score_no_brandfit": (raw_mid * t_mult * apen * upen) / max(price, 1),
            "score_no_trend": ((0.65 * raw_mid + 0.35 * raw_eng * 25.0) * fit_w * apen * upen) / max(price, 1),
            "score_no_auditor": ((0.65 * raw_mid * t_mult + 0.35 * raw_eng * t_mult * 25.0) * fit_w * upen) / max(price, 1),
            "score_full_pipeline": ((0.65 * raw_mid * t_mult + 0.35 * raw_eng * t_mult * 25.0) * fit_w * apen * upen) / max(price, 1),
        })

    cand = pd.DataFrame(rows)

    configs = [
        ("full", "score_full_pipeline", "Full Pipeline", "ML + Trend + Auditor + Brand-Fit + caps", True, "excluded_by_policy", 0.35),
        ("no_trend", "score_no_trend", "Without Trend Scout", "Tests impact of removing trend velocity multiplier", True, "excluded_by_policy", 0.35),
        ("no_auditor", "score_no_auditor", "Without Campaign Auditor", "Tests impact of removing anomaly penalty & 15% review cap", False, None, 0.35),
        ("no_brandfit", "score_no_brandfit", "Without Brand-Fit", "Pure reach-efficiency with Trend + Auditor (no brief fit)", True, "excluded_by_policy", 0.35),
        ("ml_only", "score_ml", "ML Prediction Only", "Raw LightGBM q50 / simulated price", False, None, 0.35),
        ("median", "score_rm5", "Recent Med-5 Baseline", "No ML: recent 5-post median / simulated price", False, None, 0.35),
        ("biggest", "pre_total_views", "Biggest Creators (Ref)", "Naive reach heuristic by lifetime views", False, None, 0.50),
    ]

    res = []
    id_map: dict[str, set[str]] = {}
    for key, col, label, note, rev_cap, excl, max_s in configs:
        entry, ids = _sim(
            cand, budget, "simulated_price_inr", col, label, note,
            max_creators=15, enforce_review_cap=rev_cap, max_single_share=max_s, exclude_col=excl,
        )
        entry["variant_key"] = key
        id_map[key] = ids
        res.append(entry)

    full_ids = id_map["full"]
    for entry in res:
        cur_ids = id_map[entry["variant_key"]]
        union = full_ids | cur_ids
        entry["jaccard_vs_full"] = round(len(full_ids & cur_ids) / max(len(union), 1), 2)
        del entry["selected_ids"]

    y_act = cand["actual_next_post_views"].to_numpy()
    y_prd = cand["pred_views_mid"].to_numpy()
    lres = np.log1p(y_act) - np.log1p(y_prd)
    bias = {
        "n_creators": int(len(cand)),
        "median_log_residual": round(float(np.median(lres)), 4),
        "duan_smearing_mean_multiplier": round(float(np.mean(np.exp(lres))), 3),
        "q50_sum_over_actual_ratio": round(float(np.sum(y_prd) / max(np.sum(y_act), 1.0)), 3),
    }

    out = {
        "dataset": "2024-2026 Indian YouTube + Shorts",
        "t_today": t_today.strftime("%Y-%m-%d"),
        "brief_evaluated": DEFAULT_BRIEF,
        "budget_inr": budget,
        "max_creators_cap": 15,
        "n_eligible_creators_with_future_post": int(len(cand)),
        "portfolio_capped_ablation": res,
        "mean_vs_median_bias_audit": bias,
        "roi_disclaimer": (
            "Higher predicted or realized views do NOT guarantee higher real-world ROI or conversions. "
            "Removing brand-fit lowers CPM by picking cheaper off-topic creators — a deliberate precision vs. reach trade-off."
        ),
    }
    (ARTIFACTS_DIR / "ablation_summary_2026.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Crisp 3-panel comparative chart
    plt.rcParams.update({
        "figure.facecolor": "#FFFDF8", "axes.facecolor": "#FFFDF8",
        "axes.edgecolor": "#334155", "axes.linewidth": 1.2, "font.size": 8.5,
    })
    short_labels = ["Full\nPipeline", "w/o\nTrend", "w/o\nAuditor", "w/o\nBrand-Fit", "ML\nOnly", "Med-5\nBaseline", "Biggest\n(Ref)"]
    cpms = [r["realized_cpm_inr"] for r in res]
    fits = [r["core_adj_fit_spend_pct"] for r in res]
    revs = [r["needs_review_budget_pct"] for r in res]
    jacc = [r["jaccard_vs_full"] for r in res]

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.3))
    cols = ["#D946EF", "#818CF8", "#FB7185", "#0EA5E9", "#60A5FA", "#64748B", "#94A3B8"]

    # Panel 1: Realized CPM
    bars = axes[0].bar(short_labels, cpms, color=cols, edgecolor="#334155", linewidth=1.0, width=0.62)
    axes[0].set_title("Realized CPM (₹ / 1K Views, Lower = Cheaper)", fontweight="bold", pad=8)
    axes[0].set_ylabel("Actual CPM (₹ INR)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_ylim(0, max(cpms) * 1.25)
    for b, v in zip(bars, cpms):
        axes[0].text(b.get_x() + b.get_width() / 2, v + max(cpms) * 0.025, f"₹{v:.0f}", ha="center", fontweight="bold", fontsize=7.5)
    axes[0].tick_params(axis="x", labelsize=7.2)

    # Panel 2: Brand-Fit vs Flagged Exposure
    x = np.arange(len(short_labels))
    w = 0.36
    axes[1].bar(x - w / 2, fits, w, label="Core/Adj Fit (% spent)", color="#34D399", edgecolor="#334155", linewidth=0.9)
    axes[1].bar(x + w / 2, revs, w, label="Needs Review (% budget)", color="#FB7185", edgecolor="#334155", linewidth=0.9)
    axes[1].axhline(15.0, color="#BE123C", linestyle="--", linewidth=1.3, label="15% Budget Cap")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_labels, fontsize=7.2)
    axes[1].set_ylim(0, 114)
    axes[1].set_ylabel("Share (%)")
    axes[1].set_title("Brand-Fit Discipline vs. Flagged Exposure", fontweight="bold", pad=8)
    axes[1].legend(frameon=True, facecolor="#FFFDF8", edgecolor="#334155", fontsize=7.2, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 3: Recommendation Stability (Jaccard vs Full)
    jbars = axes[2].bar(short_labels, jacc, color=cols, edgecolor="#334155", linewidth=1.0, width=0.62)
    axes[2].set_title("Selection Overlap vs. Full Pipeline (Jaccard)", fontweight="bold", pad=8)
    axes[2].set_ylabel("Jaccard Similarity (0–1)")
    axes[2].set_ylim(0, 1.18)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(jbars, jacc):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", fontweight="bold", fontsize=7.5)
    axes[2].tick_params(axis="x", labelsize=7.2)

    fig.subplots_adjust(left=0.055, right=0.985, top=0.88, bottom=0.23, wspace=0.25)
    plt.savefig(ARTIFACTS_DIR / "plot_ablation_2026.png", dpi=165)
    plt.close()

    print("=== 2026 CONTROLLED 6-WAY ABLATION + REF (MAX 15 CREATORS, ₹10L) ===")
    for r in res:
        print(
            f"  {r['strategy']:24s} | n={r['creators_picked']:2d} | util={r['budget_utilization_pct']:5.1f}% "
            f"| pred={r['predicted_views']:>9,} | real={r['realized_views']:>9,} | CPM=₹{r['realized_cpm_inr']:6.1f} "
            f"| fit={r['core_adj_fit_spend_pct']:5.1f}% | rev={r['needs_review_budget_pct']:4.1f}% | J={r['jaccard_vs_full']:.2f}"
        )
    print("BIAS:", bias)


if __name__ == "__main__":
    main()
