"""Automated verification suite for Spend It Right.

Covers:
1. Strict temporal split & zero-leakage feature sanity
2. Creator anonymization check (C-XXXX only)
3. LLM numeric hallucination guardrail (exact vs fuzzy matching)
4. Conflict Resolver deterministic policy rules (all canonical cases)
5. Portfolio guardrails (Needs Review <=15% balanced / 0% conservative, brand fit, lift cap)
6. FastAPI endpoint smoke tests
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from engine.conflict_resolver import resolve_creator
from engine.optimizer import CampaignPlanner
from llm.number_guard import verify_numbers

FEATURES_PATH = ROOT / "data" / "processed" / "posts_features.parquet"
PRICING_PATH = ROOT / "data" / "processed" / "creator_pricing_simulated.csv"
SPLIT_PATH = ROOT / "artifacts" / "split_info.json"


def _load_planner() -> CampaignPlanner:
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    return CampaignPlanner(str(FEATURES_PATH), str(PRICING_PATH), pd.Timestamp(split["t_today"]))


def test_temporal_split_and_no_leakage():
    df = pd.read_parquet(FEATURES_PATH)
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    t_cal = pd.Timestamp(split["t_cal"])
    t_today = pd.Timestamp(split["t_today"])

    assert (df.loc[df["split"] == "train", "published_at"] < t_cal).all()
    assert (df.loc[df["split"] == "cal", "published_at"] >= t_cal).all()
    assert (df.loc[df["split"] == "cal", "published_at"] < t_today).all()
    assert (df.loc[df["split"] == "test", "published_at"] >= t_today).all()

    # Verify shift(1) causal rolling median on a high-history creator
    sample_cid = df["creator_id"].value_counts().index[0]
    g = df[df["creator_id"] == sample_cid].sort_values("published_at").reset_index(drop=True)
    assert int(g.loc[0, "prev_post_count"]) == 0
    assert pd.isna(g.loc[0, "hist_log_views_med_5"])
    for i in (1, 5, 10):
        if i < len(g):
            expected = float(np.median(g.loc[max(0, i - 5) : i - 1, "y_log_views"]))
            actual = float(g.loc[i, "hist_log_views_med_5"])
            assert abs(expected - actual) < 1e-6, f"Leakage mismatch at row {i}"


def test_creator_ids_anonymized():
    df = pd.read_parquet(FEATURES_PATH)
    pat = re.compile(r"^C-\d{4}$")
    bad = [c for c in df["creator_id"].unique() if not pat.match(str(c))]
    assert not bad, f"Found non-anonymized creator IDs: {bad[:5]}"


def test_number_guard_catches_hallucinations():
    payload = {"spent_inr": 970_000, "blended_cpm_inr": 121.5, "expected_views_mid": 7_980_690}
    ok_good, bad_good = verify_numbers("Spend ₹9,70,000 for about 79.8L views at ₹122 CPM.", payload)
    assert ok_good and not bad_good

    ok_bad, caught = verify_numbers("Spend ₹5,00,000 for a 99.9% guaranteed ROI.", payload)
    assert not ok_bad
    assert "99.9" in caught
    assert "5,00,000" in caught


def test_conflict_resolver_policies():
    base_intel = {
        "pred_views_mid": 500_000,
        "expected_lift_ratio": 1.25,
        "expected_lift_pct": 25.0,
        "confidence": "High",
        "prev_post_count": 20,
        "interval_width_log": 1.4,
        "interval_hi_to_lo_ratio": 3.0,
        "is_tutorial_creator": True,
    }
    rising = {"status": "Rising", "driver": "skincare", "trend_multiplier": 1.08}
    cooling = {"status": "Cooling", "driver": "skincare", "trend_multiplier": 0.92}
    flagged = {"status": "Needs Review", "brand_fit_score": 0.65, "checks": ["Like ratio 3.2σ above peers"]}
    verified_poor = {"status": "Verified", "brand_fit_score": 0.15, "checks": ["OK"]}
    verified_good = {"status": "Verified", "brand_fit_score": 0.70, "checks": ["OK"]}

    # Case 1: Rising vs Audit Flag -> Pilot cap (balanced), Exclude (conservative)
    r_bal = resolve_creator(base_intel, rising, flagged, 50_000, 1_000_000, risk_mode="balanced")
    assert not r_bal["excluded"] and r_bal["max_posts"] == 1 and r_bal["max_spend_share"] <= 0.12
    assert r_bal["conflict"]["type"] == "RISING_TREND_VS_AUDIT_FLAG"

    r_con = resolve_creator(base_intel, rising, flagged, 50_000, 1_000_000, risk_mode="conservative")
    assert r_con["excluded"] and r_con["max_posts"] == 0

    # Case 2: Strong model vs Cooling trend -> Discount & cap 1 evergreen post
    r_cool = resolve_creator(base_intel, cooling, verified_good, 50_000, 1_000_000)
    assert r_cool["max_posts"] == 1 and r_cool["effective_trend_multiplier"] <= 0.94
    assert r_cool["conflict"]["type"] == "STRONG_MODEL_VS_COOLING_TREND"

    # Case 3: High uncertainty vs high fit -> 1 test slot
    low_conf = {**base_intel, "confidence": "Low", "interval_hi_to_lo_ratio": 7.5, "prev_post_count": 4}
    r_unc = resolve_creator(low_conf, {"status": "Stable", "driver": "skincare", "trend_multiplier": 1.0}, verified_good, 50_000, 1_000_000)
    assert r_unc["max_posts"] == 1 and r_unc["conflict"]["type"] == "HIGH_UNCERTAINTY_VS_HIGH_FIT"

    # Case 4: Rising trend vs Poor fit -> Excluded
    r_fit = resolve_creator(base_intel, rising, verified_poor, 50_000, 1_000_000)
    assert r_fit["excluded"] and r_fit["conflict"]["type"] == "TREND_RISING_VS_POOR_FIT"


def test_portfolio_guardrails_and_brand_fit():
    planner = _load_planner()
    brief = "We are launching a sunscreen for college students and we have ₹10 lakh."

    plan_bal = planner.build_plan(brief, budget_inr=1_000_000, risk_mode="balanced")
    sb = plan_bal["summary"]
    assert sb["spent_inr"] <= 1_000_000
    assert sb["review_spend_inr"] <= 150_000, f"Needs Review exceeded 15% of ₹10L budget: {sb['review_spend_inr']}"
    assert sb["core_fit_share_pct"] >= 50.0, f"Core/Adjacent fit too low: {sb['core_fit_share_pct']}%"
    assert all(c["expected_lift_pct"] <= 120.0 for c in plan_bal["selected"]), "Extreme un-shrunk lift leaked into plan"

    # TV-serial channel C-0683 should not be selected in sunscreen campaign
    picked_ids = {c["creator_id"] for c in plan_bal["selected"]}
    assert "C-0683" not in picked_ids

    # Conservative mode must allocate ₹0 to Needs Review creators
    plan_con = planner.build_plan(brief, budget_inr=1_000_000, risk_mode="conservative")
    assert plan_con["summary"]["review_spend_inr"] == 0

    # ₹6L cut strictly respects budget & 15% review cap (₹90,000)
    plan_6l = planner.build_plan(brief, budget_inr=600_000, risk_mode="balanced")
    assert plan_6l["summary"]["spent_inr"] <= 600_000
    assert plan_6l["summary"]["review_spend_inr"] <= 90_000

    # Counterfactual check
    cf = planner.explain_why_not(plan_bal, "C-0556")
    assert cf["status"] == "counterfactual" and "8.5σ" in cf["message"]


def test_2026_dataset_and_shorts_zero_leakage():
    p26 = ROOT / "data" / "processed" / "posts_features_2026.parquet"
    sp26 = ROOT / "artifacts" / "split_info_2026.json"
    if not p26.exists():
        return
    df = pd.read_parquet(p26)
    split = json.loads(sp26.read_text(encoding="utf-8"))
    t_cal = pd.Timestamp(split["t_cal"])
    t_today = pd.Timestamp(split["t_today"])
    assert len(df) >= 20_000
    assert (df.loc[df["split"] == "train", "published_at"] < t_cal).all()
    assert (df.loc[df["split"] == "cal", "published_at"] < t_today).all()
    assert (df.loc[df["split"] == "test", "published_at"] >= t_today).all()
    # Confirm zero raw PII columns saved
    for bad_col in ("channel_title", "channel_id", "raw_channel_id", "video_id", "subscriber_count", "subscriberCount"):
        assert bad_col not in df.columns, f"Forbidden raw column leaked: {bad_col}"
    # Anonymized C-XXXX IDs only
    pat = re.compile(r"^C-\d{4}$")
    assert all(pat.match(str(c)) for c in df["creator_id"].unique())
    # Verify video_age_days is NOT in model feature list
    for banned in ("video_age_days", "snapshot_age_days", "subscriberCount", "views", "likes"):
        assert banned not in split["feature_cols"], f"Leaky feature in model: {banned}"


def test_2026_portfolio_guardrails_and_format_audit():
    p26 = ROOT / "data" / "processed" / "posts_features_2026.parquet"
    pr26 = ROOT / "data" / "processed" / "creator_pricing_simulated_2026.csv"
    sp26 = ROOT / "artifacts" / "split_info_2026.json"
    if not p26.exists():
        return
    split = json.loads(sp26.read_text(encoding="utf-8"))
    planner = CampaignPlanner(str(p26), str(pr26), pd.Timestamp(split["t_today"]))
    brief = "We are launching a sunscreen for college students and we have ₹10 lakh."
    plan = planner.build_plan(brief, budget_inr=1_000_000, risk_mode="balanced")
    s = plan["summary"]
    assert s["spent_inr"] <= 1_000_000
    assert s["review_spend_inr"] <= 150_000
    assert s["core_fit_share_pct"] >= 80.0
    assert any(c.get("primary_format", "").startswith("Short") for c in plan["selected"])
    cf = planner.explain_why_not(plan, "C-0064")
    assert cf["status"] == "counterfactual" and "Shorts" in cf["message"]


def test_comment_audit_zero_pii_and_schema():
    ca_path = ROOT / "artifacts" / "comment_audit_2026.json"
    pq_path = ROOT / "data" / "processed" / "comments_summary_2026.parquet"
    if not ca_path.exists() or not pq_path.exists():
        return
    ca = json.loads(ca_path.read_text(encoding="utf-8"))
    assert ca["privacy_guarantees"]["raw_author_names_dropped"] is True
    assert ca["privacy_guarantees"]["raw_comment_text_saved"] is False
    assert ca["overall"]["total_comments_analyzed"] >= 5000
    assert ca["overall"]["lang_mix_pct"]["Hinglish"] > 0

    df = pd.read_parquet(pq_path)
    banned_cols = {"authorDisplayName", "authorChannelId", "authorChannelUrl", "videoId", "channelId", "commentId", "text", "textDisplay", "raw_text"}
    assert not (banned_cols & set(df.columns)), f"PII/raw col leaked: {banned_cols & set(df.columns)}"
    assert df["anon_video_id"].str.match(r"^CV-\d{4}$").all()


def test_fastapi_routes():
    from fastapi.testclient import TestClient
    import api.main as api_main

    client = TestClient(api_main.app)
    r_h = client.get("/api/health")
    assert r_h.status_code == 200 and r_h.json()["status"] == "ok"

    r_p = client.post(
        "/api/plan",
        json={"brief": "We are launching a sunscreen for college students and we have ₹10 lakh.", "budget_inr": 1_000_000},
    )
    assert r_p.status_code == 200
    data = r_p.json()
    assert data["summary"]["review_spend_inr"] <= 150_000
    assert data["summary"]["core_fit_share_pct"] >= 50.0

    r_v = client.get("/api/validation")
    assert r_v.status_code == 200
    v_data = r_v.json()
    assert "check_3_calibration" in v_data["validation"]
    assert v_data["ablation"] is not None
    if v_data.get("dataset") == "2026":
        assert v_data.get("comment_audit") is not None
        assert client.get("/api/plots/plot_comments_2026.png").status_code == 200

    plot_name = "plot_ablation_2026.png" if v_data.get("dataset") == "2026" else "plot_ablation.png"
    r_plot = client.get(f"/api/plots/{plot_name}")
    assert r_plot.status_code == 200


if __name__ == "__main__":
    test_fns = [(n, fn) for n, fn in list(globals().items()) if n.startswith("test_") and callable(fn)]
    for name, fn in test_fns:
        fn()
        print(f"PASS: {name}")
    print(f"\nALL {len(test_fns)} TEST SUITES PASSED!")
