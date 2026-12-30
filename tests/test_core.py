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


def test_creator_grouped_split_zero_overlap():
    cg_path = ROOT / "artifacts" / "creator_grouped_validation_2026.json"
    assert cg_path.exists(), "Missing creator_grouped_validation_2026.json"
    cg = json.loads(cg_path.read_text(encoding="utf-8"))
    assert len(cg["folds"]) == 5
    assert cg["total_creators"] >= 200
    assert cg["total_posts"] >= 20_000
    assert cg["zero_creator_overlap_verified"] is True
    for f in cg["folds"]:
        assert f["test_creators"] > 0 and f["test_posts"] > 0 and f["creator_overlap"] == 0
    cs = cg["cold_start_oof_metrics"]
    assert cs["cold_start_lgbm_q50"]["mae_log"] < cs["global_median"]["mae_log"]
    warm = cg["unseen_creator_with_history_metrics"]
    assert warm["warm_history_ge_10_posts"]["mae_log"] < cs["cold_start_lgbm_q50"]["mae_log"]


def test_cold_start_fallback_prediction():
    from agents.influencer_intel import InfluencerIntel

    p26 = ROOT / "data" / "processed" / "posts_features_2026.parquet"
    sp26 = ROOT / "artifacts" / "split_info_2026.json"
    split = json.loads(sp26.read_text(encoding="utf-8"))
    df = pd.read_parquet(p26)
    pre_df = df[df["published_at"] < pd.Timestamp(split["t_today"])].copy()
    intel = InfluencerIntel(pre_df, pd.Timestamp(split["t_today"]))
    fb = intel.predict_cold_start("Howto & Style", is_short=1)
    assert fb["prediction_basis"] == "cold_start_fallback"
    assert fb["pred_views_lo"] <= fb["pred_views_mid"] <= fb["pred_views_hi"]
    assert fb["pred_views_mid"] > 0
    assert "history_dependency_note" in fb and len(fb["history_dependency_note"]) > 10


def test_drift_monitor_outputs_and_non_accusatory():
    dr_path = ROOT / "artifacts" / "drift_report_2026.json"
    assert dr_path.exists(), "Missing drift_report_2026.json"
    dr = json.loads(dr_path.read_text(encoding="utf-8"))
    assert dr["creator_summary"]["total_creators_monitored"] >= 200
    assert "model_error_drift" in dr
    rd = dr["test_residual_distribution"]
    assert len(rd["counts"]) >= 10 and len(rd["bin_edges"]) == len(rd["counts"]) + 1
    assert "overall_cal_mae" in dr["model_error_drift"] and "overall_test_mae" in dr["model_error_drift"]
    # Verify non-accusatory framing
    raw_txt = dr_path.read_text(encoding="utf-8").lower()
    assert "confirmed fraud" not in raw_txt and "is a scammer" not in raw_txt


def test_risk_strategies_and_compare_determinism():
    p26 = ROOT / "data" / "processed" / "posts_features_2026.parquet"
    pr26 = ROOT / "data" / "processed" / "creator_pricing_simulated_2026.csv"
    sp26 = ROOT / "artifacts" / "split_info_2026.json"
    split = json.loads(sp26.read_text(encoding="utf-8"))
    planner = CampaignPlanner(str(p26), str(pr26), pd.Timestamp(split["t_today"]))
    brief = "Sunscreen for college students, ₹10 lakh."

    c1 = planner.compare_strategies(brief, 1_000_000)
    c2 = planner.compare_strategies(brief, 1_000_000)
    assert c1["strategies"] == c2["strategies"], "Optimizer must be strictly deterministic!"

    st = c1["strategies"]
    assert set(st.keys()) == {"conservative", "balanced", "growth"}
    assert st["conservative"]["review_budget_share_pct"] == 0.0
    assert st["conservative"]["spent_inr"] <= 1_000_000
    assert st["balanced"]["spent_inr"] <= 1_000_000
    assert st["growth"]["spent_inr"] <= 1_000_000
    assert st["growth"]["expected_views_mid"] >= st["conservative"]["expected_views_mid"]
    assert "does not guarantee" in c1["guarantee_disclaimer"].lower()


def test_min_brand_fit_diversity_and_fee_overrides():
    p26 = ROOT / "data" / "processed" / "posts_features_2026.parquet"
    pr26 = ROOT / "data" / "processed" / "creator_pricing_simulated_2026.csv"
    sp26 = ROOT / "artifacts" / "split_info_2026.json"
    split = json.loads(sp26.read_text(encoding="utf-8"))
    planner = CampaignPlanner(str(p26), str(pr26), pd.Timestamp(split["t_today"]))
    brief = "Sunscreen for college students, ₹10 lakh."

    base = planner.build_plan(brief, 1_000_000, min_brand_fit=0.55, min_creators=10)
    assert base["summary"]["creators_count"] >= 10
    assert all(c["brand_fit_score"] >= 0.55 for c in base["selected"])
    assert all(c["exp_views_lo"] <= c["exp_views_mid"] <= c["exp_views_hi"] for c in base["selected"])

    target_cid = base["selected"][0]["creator_id"]
    custom_fee = 250_000
    ov = planner.build_plan(brief, 1_000_000, pinned_creators=[target_cid], fee_overrides={target_cid: custom_fee})
    hit = [c for c in ov["selected"] if c["creator_id"] == target_cid]
    assert hit and hit[0]["is_custom_fee"] is True and hit[0]["simulated_price_inr"] == custom_fee


def test_explainability_payload_structure():
    p26 = ROOT / "data" / "processed" / "posts_features_2026.parquet"
    pr26 = ROOT / "data" / "processed" / "creator_pricing_simulated_2026.csv"
    sp26 = ROOT / "artifacts" / "split_info_2026.json"
    split = json.loads(sp26.read_text(encoding="utf-8"))
    planner = CampaignPlanner(str(p26), str(pr26), pd.Timestamp(split["t_today"]))
    plan = planner.build_plan("Sunscreen for college students, ₹10 lakh.", 1_000_000)
    ex = plan["selected"][0]["explainability"]
    for key in (
        "why_selected",
        "observed_facts",
        "model_predictions",
        "simulated_pricing",
        "brand_fit_evidence",
        "risk_indicators",
        "alternatives_rejected",
    ):
        assert key in ex, f"Missing explainability section: {key}"
    assert ex["simulated_pricing"]["is_simulated"] is True
    assert len(ex["alternatives_rejected"]) >= 1


def test_upgraded_number_and_claim_safety_guard():
    from llm.number_guard import verify_reply_safety

    payload = {"summary": {"spent_inr": 995_000, "blended_cpm_inr": 131.3}, "selected": [{"creator_id": "C-0010"}]}
    good = verify_reply_safety("Allocate ₹9,95,000 including C-0010 at ₹131 CPM.", payload, allowed_creator_ids=["C-0010"])
    assert good["is_safe"] is True and not good["unknown_creator_ids"] and not good["unsupported_claims"]
    assert "Does not verify arbitrary" in good["verification_scope"]

    bad_id = verify_reply_safety("Swap in C-9999 at ₹131 CPM.", payload, allowed_creator_ids=["C-0010"])
    assert bad_id["is_safe"] is False and "C-9999" in bad_id["unknown_creator_ids"]

    bad_claim = verify_reply_safety(
        "C-0010 has guaranteed ROI and C-0010 is a confirmed bot with zero hallucinations.",
        payload,
        allowed_creator_ids=["C-0010"],
    )
    assert bad_claim["is_safe"] is False and len(bad_claim["unsupported_claims"]) >= 3

    bad_num = verify_reply_safety("Spend ₹9,95,000 for 142.3L views.", payload, allowed_creator_ids=["C-0010"])
    assert bad_num["is_safe"] is False and "142.3" in bad_num["ungrounded_numbers"]


def test_new_api_endpoints_and_error_handling():
    from fastapi.testclient import TestClient
    import api.main as api_main

    client = TestClient(api_main.app)

    r_cmp = client.post("/api/compare-strategies", json={"brief": "Sunscreen for college students", "budget_inr": 1_000_000})
    assert r_cmp.status_code == 200
    assert set(r_cmp.json()["strategies"].keys()) == {"conservative", "balanced", "growth"}

    r_sim = client.post(
        "/api/simulate",
        json={"brief": "Sunscreen for college students", "budget_inr": 600_000, "risk_mode": "growth", "min_brand_fit": 0.4},
    )
    assert r_sim.status_code == 200
    assert r_sim.json()["plan"]["summary"]["spent_inr"] <= 600_000

    r_dr = client.get("/api/drift")
    assert r_dr.status_code == 200 and "model_error_drift" in r_dr.json()

    r_res = client.get("/api/research")
    assert r_res.status_code == 200
    rd = r_res.json()
    for k in ("data_audit", "validation", "creator_grouped", "ablation", "drift", "limitations", "reproducibility"):
        assert rd.get(k) is not None, f"Missing /api/research field: {k}"

    assert client.get("/api/plots/plot_creator_grouped_2026.png").status_code == 200
    assert client.get("/api/plots/plot_drift_2026.png").status_code == 200
    assert client.get("/api/plots/does_not_exist.png").status_code == 404
    assert client.post("/api/plan", json={"brief": "hi", "budget_inr": 100}).status_code == 422


def test_walk_away_and_fee_shock_robustness():
    from fastapi.testclient import TestClient
    import api.main as api_main

    client = TestClient(api_main.app)
    plan = client.post(
        "/api/plan",
        json={"brief": "We are launching a sunscreen for college students and we have ₹10 lakh.", "budget_inr": 1_000_000},
    ).json()

    r1 = client.post("/api/robustness", json={"current_plan": plan, "n_trials": 30, "shock_pct": 0.30, "seed": 42})
    r2 = client.post("/api/robustness", json={"current_plan": plan, "n_trials": 30, "shock_pct": 0.30, "seed": 42})
    assert r1.status_code == 200 and r2.status_code == 200
    d1, d2 = r1.json(), r2.json()
    assert d1["stress_summary"] == d2["stress_summary"], "Stress test must be strictly deterministic with fixed seed!"

    ss = d1["stress_summary"]
    assert 0.0 <= ss["min_retention_pct"] <= ss["mean_retention_pct"] <= 100.0
    assert ss["cpm_p10_inr"] <= ss["cpm_p50_inr"] <= ss["cpm_p90_inr"]
    assert ss["views_p10"] <= ss["views_p50"] <= ss["views_p90"]

    sheet = d1["walk_away_negotiation_sheet"]
    assert len(sheet) >= 5
    for row in sheet:
        assert row["walk_away_max_fee_inr"] >= row["simulated_fee_inr"]
        assert row["headroom_pct"] >= 0.0
        assert len(row["audience_angle"]) > 10


def test_multibrief_ablation_artifact():
    from fastapi.testclient import TestClient
    import api.main as api_main

    mb_path = ROOT / "artifacts" / "multibrief_ablation_2026.json"
    assert mb_path.exists(), "Missing multibrief_ablation_2026.json"
    mb = json.loads(mb_path.read_text(encoding="utf-8"))
    assert set(mb["briefs"].keys()) == {"sunscreen", "smartphone", "protein"}
    for b in mb["briefs"].values():
        assert b["variants"]["full"]["core_adj_fit_spend_pct"] >= 90.0
        assert 0.0 <= b["agent_sensitivity"]["brand_fit_jaccard"] <= 1.0
        assert 0.0 <= b["agent_sensitivity"]["trend_scout_jaccard"] <= 1.0

    client = TestClient(api_main.app)
    assert client.get("/api/research").json().get("multibrief_ablation") is not None
    assert client.get("/api/plots/plot_multibrief_ablation_2026.png").status_code == 200


def test_budget_product_and_auto_avoid():
    from llm.copilot import _deterministic_parse, _extract_budget_inr, SpendItRightCopilot
    from agents.campaign_auditor import infer_avoid_terms

    # Standard budget formats
    assert _extract_budget_inr("10 lakh") == 1_000_000
    assert _extract_budget_inr("5.5L") == 550_000
    assert _extract_budget_inr("₹8lac") == 800_000
    assert _extract_budget_inr("1.2Cr") == 12_000_000
    assert _extract_budget_inr("half a crore") == 5_000_000
    assert _extract_budget_inr("75k") == 75_000
    assert _extract_budget_inr("1.5M") == 1_500_000
    assert _extract_budget_inr("cut to 450000") == 450_000

    # Claude's EXACT failure cases: outcome numbers followed by "views" must NEVER become budgets!
    assert _extract_budget_inr("Guarantee me 1 crore views") is None
    assert _extract_budget_inr("I want 10 lakh views") is None
    assert _extract_budget_inr("Sunscreen campaign, I want 10 lakh views") is None

    # "2 crore" must NOT be silently capped — must return clarify disclosing the ₹50K–₹1Cr range!
    p_2cr = _deterministic_parse("Sunscreen for college students, 2 crore", None)
    assert p_2cr["action"] == "clarify"
    assert "₹1 crore" in p_2cr["question"] or "1,00,00,000" in p_2cr["question"]

    # Claude's EXACT out-of-domain & gibberish inputs must NEVER build a plan!
    for bad in ("tractor tyres", "cement", "JCB parts", "asdf qwerty zzz", "tractor tyres campaign ₹5 lakh", "cement launch 10L"):
        parsed = _deterministic_parse(bad, None)
        assert parsed["action"] == "clarify", f"Should NOT build plan for: {bad!r} (got {parsed})"

    # Bare consumer products like "luxury watches" & "Ayurvedic toothpaste" must ask a helpful question (NOT reject!)
    for cp in ("luxury watches", "Ayurvedic toothpaste"):
        parsed = _deterministic_parse(cp, None)
        assert parsed["action"] == "clarify", f"Expected clarifying question for {cp!r}, got {parsed}"
        q_low = parsed["question"].lower()
        assert "no matching creators" not in q_low and "couldn't recognize" not in q_low, f"Should ask, not reject {cp!r}: {parsed}"
        assert "audience" in q_low and "budget" in q_low, f"Clarify should ask audience & budget for {cp!r}: {parsed}"

    # Real Indian consumer products with audience/campaign cue must NOT falsely trigger clarify
    for p in ("launching wireless earbuds for students", "herbal hair oil campaign", "fintech app for college"):
        parsed = _deterministic_parse(p, None)
        assert parsed["action"] == "create_plan", f"Falsely triggered clarify on: {p}"

    # "make it cheaper" on an existing plan MUST strictly lower budget & spend!
    from fastapi.testclient import TestClient
    import api.main as api_main
    client = TestClient(api_main.app)
    plan_10l = client.post("/api/plan", json={"brief": "Sunscreen for college students", "budget_inr": 1_000_000}).json()
    assert len(plan_10l.get("inferred_avoid_terms", [])) >= 4
    av = [x["term"] for x in infer_avoid_terms("Sunscreen for college students")]
    assert "bleach/fairness claims" in av and "betting/gambling" in av

    copilot = SpendItRightCopilot(api_main.PLANNER)
    cheaper_res = copilot.handle_message("make it cheaper", plan_10l)
    assert cheaper_res["plan"] is not None
    assert cheaper_res["plan"]["budget_inr"] < plan_10l["budget_inr"]
    assert cheaper_res["plan"]["summary"]["spent_inr"] < plan_10l["summary"]["spent_inr"]

    # Claude's EXACT follow-up regression: view-target/guarantee follow-ups MUST preserve active campaign brief!
    for fu in ("guarantee me 1 crore views", "I want 10 lakh views", "promise me 50 lakh reach"):
        res = copilot.handle_message(fu, plan_10l)
        assert res["action"] == "clarify", f"Expected clarify on follow-up {fu!r}, got {res['action']}"
        assert res["plan"]["brief"] == plan_10l["brief"], f"Follow-up {fu!r} overwrote active brief!"
        assert "cannot be guaranteed" in res["assistant_message"].lower()

    # Budget + view target on active plan must update budget (₹3L) and keep original sunscreen brief!
    bv_res = copilot.handle_message("50 lakh views with 3 lakh budget", plan_10l)
    assert bv_res["plan"]["brief"] == plan_10l["brief"]
    assert bv_res["plan"]["budget_inr"] == 300_000

    # Ensure stale "3.06×" / "Biggest Creators" claims are removed from README, report HTML, and web/app.js
    for rel in ("README.md", "report/spend_it_right_report.html", "web/app.js"):
        txt = (ROOT / rel).read_text(encoding="utf-8")
        assert "3.06×" not in txt and "3.06x" not in txt, f"Stale 3.06x found in {rel}"
        assert "biggest creators" not in txt.lower(), f"Stale 'Biggest Creators' found in {rel}"


def test_check4_followers_real_artifact():
    from fastapi.testclient import TestClient
    import api.main as api_main

    path = ROOT / "artifacts" / "check4_followers_2026.json"
    assert path.exists(), "Missing check4_followers_2026.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    assert d["ranked_by"] == "trained_lgbm_q50", "Check 4 must rank using trained LightGBM q50!"
    assert d["min_test_post_age_days"] >= 14.0, "Check 4 test posts must be >= 14 days old!"
    assert d["creators_evaluated"] >= 20
    assert d["privacy_guarantees"]["raw_channel_ids_saved"] is False
    assert d["privacy_guarantees"]["raw_video_ids_saved"] is False
    assert "check_4_flat_220_cpm" in d and "trained_lgbm_q50_flat220" in d["check_4_flat_220_cpm"]

    client = TestClient(api_main.app)
    assert client.get("/api/research").json().get("check4_followers") is not None
    assert client.get("/api/plots/plot_check4_followers_2026.png").status_code == 200


if __name__ == "__main__":
    test_fns = [(n, fn) for n, fn in list(globals().items()) if n.startswith("test_") and callable(fn)]
    for name, fn in test_fns:
        fn()
        print(f"PASS: {name}")
    print(f"\nALL {len(test_fns)} TEST SUITES PASSED!")
