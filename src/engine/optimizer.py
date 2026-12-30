"""Deterministic Budget Optimizer, Trade-off Analyzer, Counterfactuals & Plan Diff.

Uses outputs from all 3 agents + Conflict Resolver.
Zero LLM math — every rupee, view count, 80% range, CPM, and delta is computed here.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from agents.campaign_auditor import CampaignAuditor, infer_avoid_terms
from agents.drift_monitor import compute_creator_drift_map
from agents.influencer_intel import InfluencerIntel
from agents.trend_scout import TrendScout, extract_topic_tags
from engine.conflict_resolver import resolve_creator

# Diminishing reach factor for multiple sponsored posts with the same creator
MULTI_POST_DECAY = {1: 1.00, 2: 0.88, 3: 0.78}

# Strategy risk-aversion weights on downside spread (q50 - q10)
STRATEGY_DOWNSIDE_LAMBDA = {
    "conservative": 0.55,
    "balanced": 0.25,
    "experimental": 0.05,
    "growth": 0.00,
}

STRATEGY_MAX_REVIEW_SHARE = {
    "conservative": 0.0,
    "balanced": 0.15,
    "experimental": 0.25,
    "growth": 0.20,
}


def _short_num(n: float | int) -> str:
    v = float(n)
    if v >= 1e7:
        return f"{v / 1e7:.2f}Cr"
    if v >= 1e5:
        return f"{v / 1e5:.1f}L"
    if v >= 1e3:
        return f"{v / 1e3:.0f}K"
    return f"{int(round(v))}"


def _format_inr(amount: int) -> str:
    s = str(int(round(amount)))
    if len(s) <= 3:
        return f"₹{s}"
    last3 = s[-3:]
    rest = s[:-3]
    parts = []
    while len(rest) > 2:
        parts.insert(0, rest[-2:])
        rest = rest[:-2]
    if rest:
        parts.insert(0, rest)
    return "₹" + ",".join(parts + [last3])


def _build_creator_rationale(c: dict[str, Any]) -> str:
    posts = c["posts"]
    lift = c["expected_lift_pct"]
    lift_txt = f"about {lift:+.0f}% vs. recent 5 posts" if abs(lift) >= 3 else "in line with recent 5 posts"
    if c.get("lift_capped"):
        lift_txt += " (capped from higher raw model spike)"
    tier = c.get("category_fit_tier", "Broad")
    t_txt = f"{tier.lower()} fit; topic is {c['trend_status'].lower()} ({c['trend_driver']})"
    conf_note = (
        f"Lower reach confidence ({c['prev_post_count']} prior posts; wide 80% band)."
        if c["confidence"] == "Low"
        else f"Backed by {c['prev_post_count']} prior posts ({c['confidence'].lower()} confidence)."
    )
    if c["conflict"]:
        return (
            f"Back for {posts} post{'s' if posts > 1 else ''} ({c['recommended_format']}). "
            f"Forecast {lift_txt}; {t_txt}. {c['conflict']['resolution']}"
        )
    return (
        f"Back for {posts} post{'s' if posts > 1 else ''}. "
        f"Forecast {lift_txt}; {t_txt}. {conf_note}"
    )


class CampaignPlanner:
    def __init__(self, features_path: str, pricing_path: str, t_today: pd.Timestamp) -> None:
        df = pd.read_parquet(features_path)
        self.t_today = t_today
        self.pre_df = df[df["published_at"] < t_today].copy()
        self.pricing_df = pd.read_csv(pricing_path)
        self.price_map: dict[str, int] = dict(
            zip(self.pricing_df["creator_id"], self.pricing_df["simulated_price_inr"].astype(int))
        )
        self.cat_map: dict[str, str] = dict(
            zip(self.pricing_df["creator_id"], self.pricing_df["primary_category_name"].astype(str))
        )

        # Initialize all 3 specialist agents + drift monitor strictly on pre-T_today history
        self.trend_scout = TrendScout(self.pre_df, t_today)
        self.influencer_intel = InfluencerIntel(self.pre_df, t_today)
        self.campaign_auditor = CampaignAuditor(self.pre_df)
        self.drift_map = compute_creator_drift_map(self.pre_df, t_today)

    def _score_universe(
        self,
        brief: str,
        budget_inr: int,
        objective: str = "balanced",
        risk_mode: str = "balanced",
        avoid_terms: list[str] | None = None,
        prefer_tutorial: bool = False,
        excluded_creators: list[str] | None = None,
        min_brand_fit: float = 0.24,
        fee_overrides: dict[str, int] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        goal_topics = extract_topic_tags(brief)
        intel_map = self.influencer_intel.predict_all(prefer_tutorial=prefer_tutorial)
        audit_map = self.campaign_auditor.audit_all(brief, avoid_terms=avoid_terms)
        excl_set = set(excluded_creators or [])
        overrides = {str(k).upper().strip(): max(1_000, int(v)) for k, v in (fee_overrides or {}).items()}
        lam = STRATEGY_DOWNSIDE_LAMBDA.get(risk_mode, 0.25)

        eligible: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []

        for cid, base_price in self.price_map.items():
            if cid not in intel_map or cid not in audit_map:
                continue
            price = overrides.get(cid, base_price)
            is_custom_fee = cid in overrides
            intel = intel_map[cid]
            audit = audit_map[cid]
            cat = self.cat_map[cid]
            drift = self.drift_map.get(cid, {
                "drift_type": "Stable", "severity": "None", "detection_date": self.t_today.strftime("%Y-%m-%d"),
                "evidence": "No significant drift detected.", "suggested_response": "No action needed.", "reliability_warning": None,
            })
            trend = self.trend_scout.score_creator(cid, cat, goal_topics=goal_topics)
            policy = resolve_creator(intel, trend, audit, price, budget_inr, risk_mode=risk_mode)

            # Effective single-post predictions adjusted by trend multiplier + conservative lift shrinkage
            # (Validation metrics in artifacts/ remain raw & un-shrunk; shrinkage is a planning safety rail.)
            t_mult = policy["effective_trend_multiplier"]
            recent_anchor = float(max(intel.get("recent_5_views_median", intel["usual_views_median"]), 1.0))
            raw_mid_t = float(intel["pred_views_mid"] * t_mult)
            cap_anchor = 1.65 * recent_anchor
            if raw_mid_t > cap_anchor:
                shrunk_mid = cap_anchor + 0.25 * (raw_mid_t - cap_anchor)
                shrink_factor = shrunk_mid / max(raw_mid_t, 1.0)
                lift_capped = True
            else:
                shrunk_mid = raw_mid_t
                shrink_factor = 1.0
                lift_capped = False

            adj_lo = int(round(intel["pred_views_lo"] * t_mult * shrink_factor))
            adj_mid = int(round(shrunk_mid))
            adj_hi = int(round(intel["pred_views_hi"] * t_mult * shrink_factor))
            adj_eng = int(round(intel["pred_engagements_mid"] * t_mult * shrink_factor))
            lift_vs_recent5_pct = round((adj_mid / recent_anchor - 1.0) * 100.0, 1)

            # Explicit risk-adjusted reach score: penalizes downside uncertainty (q50 - q10) by strategy lambda
            risk_adj_views = float(max(adj_lo, adj_mid - lam * max(0, adj_mid - adj_lo)))
            if risk_mode == "conservative":
                # Conservative mode explicitly rewards lower-bound reliability
                base_views_metric = 0.45 * adj_lo + 0.55 * risk_adj_views
            elif risk_mode == "growth":
                # Growth mode emphasizes high predicted upside reach (still subject to audit & exposure caps)
                base_views_metric = 0.85 * adj_mid + 0.15 * adj_hi
            else:
                base_views_metric = risk_adj_views

            # Utility score depends on manager's objective with stronger brand-fit discipline
            fit = audit["brand_fit_score"]
            audit_pen = audit["audit_penalty"]
            unc_pen = policy["uncertainty_penalty"]
            drift_pen = 0.88 if drift["severity"] == "High" else (0.95 if drift["severity"] == "Medium" else 1.0)
            tut_bonus = 1.15 if (prefer_tutorial and intel["is_tutorial_creator"]) else 1.0

            if objective == "reach":
                outcome = base_views_metric
                fit_weight = 0.25 + 0.75 * (fit ** 1.2)
            elif objective == "engagement":
                outcome = adj_eng * 25.0  # put on comparable scale
                fit_weight = max(0.05, fit ** 1.5)
            else:  # balanced
                outcome = 0.65 * base_views_metric + 0.35 * (adj_eng * 25.0)
                fit_weight = max(0.05, fit ** 1.45)

            # Risk-adjusted expected utility per rupee
            utility_per_inr = (outcome * fit_weight * audit_pen * unc_pen * drift_pen * tut_bonus) / max(price, 1)

            exp_cpm_expected = round(price / max(adj_mid, 1.0) * 1000.0, 1)
            exp_cpm_conservative = round(price / max(adj_lo, 1.0) * 1000.0, 1)

            rec = {
                "creator_id": cid,
                "category_name": cat,
                "simulated_price_inr": int(price),
                "base_simulated_price_inr": int(base_price),
                "is_simulated_price": True,
                "is_custom_fee": bool(is_custom_fee),
                "pred_views_lo": adj_lo,
                "pred_views_mid": adj_mid,
                "pred_views_hi": adj_hi,
                "conservative_views": adj_lo,
                "risk_adjusted_views": int(round(risk_adj_views)),
                "exp_cpm_expected_inr": exp_cpm_expected,
                "exp_cpm_conservative_inr": exp_cpm_conservative,
                "raw_model_pred_mid": intel["pred_views_mid"],
                "usual_views_median": intel["usual_views_median"],
                "recent_5_views_median": int(round(recent_anchor)),
                "expected_lift_pct": lift_vs_recent5_pct,
                "expected_lift_vs_alltime_pct": intel["expected_lift_pct"],
                "lift_capped": lift_capped,
                "expected_engagements": adj_eng,
                "pred_eng_rate": intel["pred_eng_rate"],
                "interval_width_log": intel["interval_width_log"],
                "interval_hi_to_lo_ratio": intel["interval_hi_to_lo_ratio"],
                "confidence": intel["confidence"],
                "prev_post_count": intel["prev_post_count"],
                "prediction_basis": intel.get("prediction_basis", "history_backed"),
                "history_dependency_note": intel.get(
                    "history_dependency_note",
                    f"Forecast uses {intel['prev_post_count']} prior observed posts for {cid}.",
                ),
                "tutorial_post_count": intel["tutorial_post_count"],
                "is_tutorial_creator": intel["is_tutorial_creator"],
                "primary_format": intel.get("primary_format", "Long-form"),
                "short_share_pct": intel.get("short_share_pct", 0.0),
                "mondrian_group": intel.get("mondrian_group", "global"),
                "q_hat_applied": intel.get("q_hat_applied", 0.0),
                "trend_status": trend["status"],
                "trend_multiplier": t_mult,
                "trend_driver": trend["driver"],
                "trend_velocity_pct_4w": trend["velocity_pct_4w"],
                "audit_status": audit["status"],
                "audit_penalty": audit_pen,
                "audit_checks": audit["checks"],
                "drift": drift,
                "drift_severity": drift["severity"],
                "drift_penalty": drift_pen,
                "brand_fit_score": fit,
                "category_fit_tier": audit.get("category_fit_tier", "Broad"),
                "like_z": audit["like_z"],
                "comment_z": audit["comment_z"],
                "max_view_spike_x": audit["max_view_spike_x"],
                "utility_per_inr": float(utility_per_inr),
                "single_post_utility": float(outcome * fit_weight * audit_pen * unc_pen * drift_pen * tut_bonus),
                "max_posts": policy["max_posts"],
                "max_spend_share": policy["max_spend_share"],
                "recommended_format": policy["recommended_format"],
                "conflict": policy["conflict"],
                "excluded": policy["excluded"] or (cid in excl_set),
                "exclude_reason": "Excluded by your instruction." if cid in excl_set else policy["exclude_reason"],
            }

            if rec["excluded"] or fit < float(min_brand_fit):
                if not rec["exclude_reason"]:
                    rec["exclude_reason"] = (
                        f"Brand fit {fit:.2f} is below minimum constraint ({float(min_brand_fit):.2f}) for this brief."
                    )
                skipped.append(rec)
            else:
                eligible.append(rec)

        eligible.sort(key=lambda r: r["utility_per_inr"], reverse=True)
        skipped.sort(key=lambda r: (r["conflict"] is not None, r["pred_views_mid"]), reverse=True)
        return eligible, skipped

    def _allocate(
        self,
        eligible: list[dict[str, Any]],
        budget_inr: int,
        pinned: list[str] | None = None,
        max_creators: int | None = None,
        min_creators: int = 0,
        risk_mode: str = "balanced",
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if max_creators is None:
            # Practical campaign size: scales naturally with budget (e.g., 11 at ₹10L, 7 at ₹6L)
            max_creators = int(np.clip(round(budget_inr / 90_000), 6, 12))
        max_creators = max(max_creators, int(min_creators or 0))

        # Portfolio-level cap on total spend allocated to 'Needs Review' creators
        max_review_share = STRATEGY_MAX_REVIEW_SHARE.get(risk_mode, 0.15)
        max_review_inr = budget_inr * max_review_share

        by_id = {r["creator_id"]: r for r in eligible}
        chosen_posts: dict[str, int] = {}
        spent = 0
        review_spent = 0

        # 1) Honor pinned creators first (at least 1 post if affordable)
        for pid in (pinned or []):
            r = by_id.get(pid)
            if r and r["simulated_price_inr"] <= budget_inr - spent:
                chosen_posts[pid] = 1
                spent += r["simulated_price_inr"]
                if r["audit_status"] == "Needs Review":
                    review_spent += r["simulated_price_inr"]

        # 2) Two-pass greedy allocation:
        #    Pass A respects strict diversification caps (max_creators, max_spend_share, and portfolio review cap).
        #    When min_creators > len(chosen_posts), prefer adding distinct creators before doubling up.
        #    Pass B deploys leftover budget (>8% remaining) into non-flagged creators only.
        def _greedy_fill(allow_relaxed: bool) -> None:
            nonlocal spent, review_spent
            while True:
                best_cid = None
                best_marg_per_inr = 0.0
                need_diversity = (not allow_relaxed) and len(chosen_posts) < int(min_creators or 0)
                for r in eligible:
                    cid = r["creator_id"]
                    price = r["simulated_price_inr"]
                    if price > (budget_inr - spent):
                        continue
                    cur_p = chosen_posts.get(cid, 0)
                    if need_diversity and cur_p > 0:
                        # Skip repeat posts until diversity target is met (if affordable distinct creators exist)
                        has_new_candidate = any(
                            cand["creator_id"] not in chosen_posts
                            and cand["simulated_price_inr"] <= (budget_inr - spent)
                            and (
                                cand["audit_status"] != "Needs Review"
                                or cand["creator_id"] in (pinned or [])
                                or (review_spent + cand["simulated_price_inr"] <= max_review_inr)
                            )
                            for cand in eligible
                        )
                        if has_new_candidate:
                            continue
                    max_p = r["max_posts"]
                    if allow_relaxed and r["audit_status"] != "Needs Review":
                        if r["audit_status"] == "Verified" and max_p >= 2:
                            if r.get("primary_format", "").startswith("Short") and price <= budget_inr * 0.08:
                                max_p = max(max_p, 4)
                            else:
                                max_p = max(max_p, 3)
                        elif r["audit_status"] == "Minor Check" and max_p >= 2:
                            max_p = max(max_p, 2)
                    if cur_p >= max_p:
                        continue
                    cap_limit = max_creators + (20 if allow_relaxed else 0)
                    if cur_p == 0 and len(chosen_posts) >= cap_limit:
                        continue

                    # Strict portfolio AND single-creator pilot caps on Needs Review creators
                    is_pilot_capped = r["audit_status"] == "Needs Review"
                    if is_pilot_capped and cid not in (pinned or []):
                        if review_spent + price > max_review_inr:
                            continue
                        share_cap = min(r["max_spend_share"], 0.12)
                    elif cid in (pinned or []):
                        share_cap = 0.50
                    else:
                        share_cap = 0.42 if allow_relaxed else max(r["max_spend_share"], 0.34)

                    if (cur_p + 1) * price > budget_inr * share_cap and not (cid in (pinned or []) and cur_p == 0):
                        continue

                    decay = MULTI_POST_DECAY.get(cur_p + 1, 0.72)
                    marg_per_inr = r["utility_per_inr"] * decay
                    if cur_p > 0:
                        marg_per_inr *= 0.94
                    if price < budget_inr * 0.025 and len(eligible) > 15 and not allow_relaxed:
                        marg_per_inr *= 0.85

                    if marg_per_inr > best_marg_per_inr:
                        best_marg_per_inr = marg_per_inr
                        best_cid = cid

                if best_cid is None:
                    break
                chosen_posts[best_cid] = chosen_posts.get(best_cid, 0) + 1
                price_add = by_id[best_cid]["simulated_price_inr"]
                spent += price_add
                if by_id[best_cid]["audit_status"] == "Needs Review":
                    review_spent += price_add

        _greedy_fill(allow_relaxed=False)
        if (budget_inr - spent) > budget_inr * 0.08:
            _greedy_fill(allow_relaxed=True)

        runners_up = [r for r in eligible if r["creator_id"] not in chosen_posts][:5]

        # Build selected list with exact diminishing-returns math + Phase 5 structured explainability
        selected: list[dict[str, Any]] = []
        for cid, posts in chosen_posts.items():
            r = by_id[cid]
            total_mult = sum(MULTI_POST_DECAY.get(k, 0.72) for k in range(1, posts + 1))
            total_spend = posts * r["simulated_price_inr"]
            exp_lo = int(round(r["pred_views_lo"] * total_mult))
            exp_mid = int(round(r["pred_views_mid"] * total_mult))
            exp_hi = int(round(r["pred_views_hi"] * total_mult))
            exp_risk_adj = int(round(r["risk_adjusted_views"] * total_mult))
            exp_eng = int(round(r["expected_engagements"] * total_mult))
            exp_cpm = round(total_spend / max(exp_mid, 1.0) * 1000.0, 1)
            exp_cpm_cons = round(total_spend / max(exp_lo, 1.0) * 1000.0, 1)

            item = {
                **r,
                "posts": posts,
                "spend_inr": int(total_spend),
                "spend_share_pct": round(total_spend / max(budget_inr, 1) * 100.0, 1),
                "exp_views_lo": exp_lo,
                "exp_views_mid": exp_mid,
                "exp_views_hi": exp_hi,
                "conservative_views": exp_lo,
                "risk_adjusted_views": exp_risk_adj,
                "exp_engagements": exp_eng,
                "exp_cpm_inr": exp_cpm,
                "exp_cpm_expected_inr": exp_cpm,
                "exp_cpm_conservative_inr": exp_cpm_cons,
                "pinned": cid in (pinned or []),
            }
            item["rationale"] = _build_creator_rationale(item)

            alt_rejected = []
            for alt in runners_up[:2]:
                reason = (
                    f"Lower risk-adjusted utility/₹ than {cid} under {risk_mode} mode"
                    if alt["audit_status"] == "Verified"
                    else f"Audit status '{alt['audit_status']}': {alt['audit_checks'][0]}"
                )
                alt_rejected.append({
                    "creator_id": alt["creator_id"],
                    "category_name": alt["category_name"],
                    "simulated_price_inr": alt["simulated_price_inr"],
                    "pred_views_mid": alt["pred_views_mid"],
                    "brand_fit_score": alt["brand_fit_score"],
                    "audit_status": alt["audit_status"],
                    "why_rejected": reason,
                })

            drift_info = r.get("drift") or {}
            risk_items = list(r["audit_checks"][:2])
            if drift_info.get("severity") in ("Medium", "High"):
                risk_items.append(f"Drift ({drift_info['severity']}): {drift_info.get('evidence', '')}")
            if r["confidence"] == "Low":
                risk_items.append(f"Wide 80% prediction band ({r['interval_hi_to_lo_ratio']}x hi/lo ratio).")

            item["explainability"] = {
                "why_selected": item["rationale"],
                "observed_facts": {
                    "prev_post_count": r["prev_post_count"],
                    "usual_views_median": r["usual_views_median"],
                    "recent_5_views_median": r["recent_5_views_median"],
                    "primary_format": r.get("primary_format", "Long-form"),
                    "short_share_pct": r.get("short_share_pct", 0.0),
                    "tutorial_post_count": r["tutorial_post_count"],
                    "trend_velocity_pct_4w": r["trend_velocity_pct_4w"],
                    "source": "2024–2026 anonymized YouTube API archive (pre-cutoff)",
                },
                "model_predictions": {
                    "single_post_lo": r["pred_views_lo"],
                    "single_post_mid": r["pred_views_mid"],
                    "single_post_hi": r["pred_views_hi"],
                    "total_lo": exp_lo,
                    "total_mid": exp_mid,
                    "total_hi": exp_hi,
                    "risk_adjusted_total": exp_risk_adj,
                    "lift_capped": bool(r.get("lift_capped")),
                    "prediction_basis": r.get("prediction_basis", "history_backed"),
                    "history_dependency_note": r.get("history_dependency_note", ""),
                    "mondrian_group": r.get("mondrian_group", "global"),
                    "source": "LightGBM q50 + calibrated 80% Mondrian conformal band",
                },
                "simulated_pricing": {
                    "fee_per_post_inr": r["simulated_price_inr"],
                    "base_simulated_fee_inr": r.get("base_simulated_price_inr", r["simulated_price_inr"]),
                    "total_spend_inr": int(total_spend),
                    "spend_share_pct": item["spend_share_pct"],
                    "is_simulated": True,
                    "is_custom_override": bool(r.get("is_custom_fee", False)),
                    "cpm_expected_inr": exp_cpm,
                    "cpm_conservative_inr": exp_cpm_cons,
                    "note": (
                        "User-supplied fee override used for simulation."
                        if r.get("is_custom_fee")
                        else "Simulated market fee derived from pre-cutoff median views — not an actual quote."
                    ),
                },
                "brand_fit_evidence": {
                    "score": r["brand_fit_score"],
                    "tier": r.get("category_fit_tier", "Broad"),
                    "category_name": r["category_name"],
                    "trend_status": r["trend_status"],
                    "trend_driver": r["trend_driver"],
                },
                "risk_indicators": {
                    "audit_status": r["audit_status"],
                    "confidence": r["confidence"],
                    "drift_severity": drift_info.get("severity", "None"),
                    "drift_type": drift_info.get("drift_type", "Stable"),
                    "drift_warning": drift_info.get("reliability_warning"),
                    "notes": risk_items,
                    "disclaimer": "Statistical flags indicate variance or distribution shifts — never accusations of fraud.",
                },
                "alternatives_rejected": alt_rejected,
            }
            selected.append(item)

        selected.sort(key=lambda x: x["spend_inr"], reverse=True)
        return selected, runners_up

    def build_plan(
        self,
        brief: str,
        budget_inr: int = 1_000_000,
        objective: str = "balanced",
        risk_mode: str = "balanced",
        avoid_terms: list[str] | None = None,
        prefer_tutorial: bool = False,
        pinned_creators: list[str] | None = None,
        excluded_creators: list[str] | None = None,
        min_brand_fit: float = 0.24,
        min_creators: int = 0,
        fee_overrides: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        eligible, skipped = self._score_universe(
            brief=brief,
            budget_inr=budget_inr,
            objective=objective,
            risk_mode=risk_mode,
            avoid_terms=avoid_terms,
            prefer_tutorial=prefer_tutorial,
            excluded_creators=excluded_creators,
            min_brand_fit=min_brand_fit,
            fee_overrides=fee_overrides,
        )
        selected, runners_up = self._allocate(
            eligible,
            budget_inr,
            pinned=pinned_creators,
            min_creators=min_creators,
            risk_mode=risk_mode,
        )

        spent = sum(c["spend_inr"] for c in selected)
        tot_lo = sum(c["exp_views_lo"] for c in selected)
        tot_mid = sum(c["exp_views_mid"] for c in selected)
        tot_hi = sum(c["exp_views_hi"] for c in selected)
        tot_risk_adj = sum(c.get("risk_adjusted_views", c["exp_views_mid"]) for c in selected)
        tot_eng = sum(c["exp_engagements"] for c in selected)
        tot_posts = sum(c["posts"] for c in selected)
        blended_cpm = round(spent / max(tot_mid, 1.0) * 1000.0, 1) if tot_mid else 0.0
        blended_cpm_cons = round(spent / max(tot_lo, 1.0) * 1000.0, 1) if tot_lo else 0.0

        verified_spend = sum(c["spend_inr"] for c in selected if c["audit_status"] == "Verified")
        review_spend = sum(c["spend_inr"] for c in selected if c["audit_status"] == "Needs Review")
        core_fit_spend = sum(c["spend_inr"] for c in selected if c.get("category_fit_tier") in ("Core", "Adjacent"))
        review_share_pct = round(review_spend / max(spent, 1) * 100.0, 1)
        review_budget_share_pct = round(review_spend / max(budget_inr, 1) * 100.0, 1)
        core_fit_share_pct = round(core_fit_spend / max(spent, 1) * 100.0, 1)
        capped_lifts_count = sum(1 for c in selected if c.get("lift_capped"))
        drift_flagged_count = sum(1 for c in selected if c.get("drift_severity") in ("Medium", "High"))
        low_conf_spend = sum(c["spend_inr"] for c in selected if c["confidence"] == "Low")
        rising_count = sum(1 for c in selected if c["trend_status"] == "Rising")
        max_rev_cap_pct = int(round(STRATEGY_MAX_REVIEW_SHARE.get(risk_mode, 0.15) * 100))
        guarantee_disclaimer = (
            "Conservative lower-bound uses calibrated 80% Mondrian q10 — it reduces downside exposure "
            "but does not guarantee campaign outcomes."
        )
        conflicts_resolved = [
            {"creator_id": c["creator_id"], **c["conflict"]}
            for c in selected
            if c["conflict"] is not None
        ]
        portfolio_guardrails = [
            f"Needs Review spend capped at ≤{max_rev_cap_pct}% of total budget ({_format_inr(review_spend)}, {review_budget_share_pct:.1f}% of budget).",
            "Single-creator pilot cap strictly ≤12% of budget for flagged accounts (even during leftover-budget pass).",
            f"Minimum brand-fit floor enforced at ≥{float(min_brand_fit):.2f} ({len(skipped)} skipped/excluded).",
            f"Planning-time lift shrinkage applied when model exceeds 1.65× recent-5 median ({capped_lifts_count} pick(s) capped).",
            "Episodic TV-serial/trailer clip channels discounted on consumer product briefs.",
        ]

        # Quantitative "What could prove it wrong" failure conditions
        cooling_share = sum(c["spend_inr"] for c in selected if c["trend_status"] in ("Cooling", "Peaking")) / max(spent, 1)
        what_could_prove_wrong = [
            f"If trend momentum cools by 15% before content goes live, expected reach drops by ~{_short_num(tot_mid * 0.15)} views.",
            f"About {low_conf_spend / max(spent, 1) * 100:.0f}% of spend sits with low-confidence creators (wide 80% bands), which drives portfolio variance ({_short_num(tot_lo)}–{_short_num(tot_hi)}).",
        ]
        if review_spend > 0:
            what_could_prove_wrong.append(
                f"{_format_inr(review_spend)} ({review_budget_share_pct:.1f}% of budget, capped ≤{max_rev_cap_pct}%) is in pilot test(s) flagged by Campaign Auditor; verify audience analytics before scaling."
            )
        if drift_flagged_count > 0:
            what_could_prove_wrong.append(
                f"{drift_flagged_count} selected creator(s) show statistical performance/format drift; treat historical baselines with added caution."
            )
        if cooling_share > 0.15:
            what_could_prove_wrong.append(
                f"{cooling_share * 100:.0f}% of budget sits in cooling/peaking categories — shift to evergreen tutorial hooks."
            )
        what_could_prove_wrong.append(
            "Creator fees are SIMULATED from pre-cutoff median views; actual quoted fees above +25% would reshuffle optimal picks."
        )

        # Trade-offs ("What was given up")
        what_given_up = [
            {
                "creator_id": r["creator_id"],
                "category_name": r["category_name"],
                "simulated_price_inr": r["simulated_price_inr"],
                "pred_views_mid": r["pred_views_mid"],
                "reason": (
                    f"Strong raw reach ({_short_num(r['pred_views_mid'])}), but lower risk-adjusted return per rupee or portfolio cap reached."
                    if r["audit_status"] == "Verified"
                    else f"Held back due to {r['audit_status'].lower()} flag: {r['audit_checks'][0]}"
                ),
            }
            for r in runners_up[:3]
        ]

        # Notable skipped creators with conflicts (for transparency!)
        skipped_highlights = [
            {
                "creator_id": s["creator_id"],
                "category_name": s["category_name"],
                "simulated_price_inr": s["simulated_price_inr"],
                "pred_views_mid": s["pred_views_mid"],
                "trend_status": s["trend_status"],
                "audit_status": s["audit_status"],
                "brand_fit_score": s["brand_fit_score"],
                "reason": s["exclude_reason"],
                "conflict": s["conflict"],
            }
            for s in skipped[:5]
        ]

        # Portfolio thesis (strictly grounded numbers!)
        thesis = (
            f"Allocated {_format_inr(spent)} of {_format_inr(budget_inr)} across {len(selected)} anonymized creators "
            f"({tot_posts} total posts) for an expected {_short_num(tot_mid)} views (80% range: {_short_num(tot_lo)}–{_short_num(tot_hi)}) "
            f"at ₹{blended_cpm:.0f} expected CPM / ₹{blended_cpm_cons:.0f} conservative CPM (simulated fees). "
            f"{core_fit_share_pct:.0f}% of spend is Core/Adjacent fit, {review_budget_share_pct:.1f}% of budget is Needs Review (capped ≤{max_rev_cap_pct}%), "
            f"and {len(conflicts_resolved)} agent disagreement(s) settled."
        )

        inferred_avoid_list = [
            {"term": x["term"], "reason": x["reason"]} for x in infer_avoid_terms(brief)
        ]
        clean_overrides = {str(k).upper().strip(): int(v) for k, v in (fee_overrides or {}).items()}
        return {
            "brief": brief,
            "budget_inr": int(budget_inr),
            "objective": objective,
            "risk_mode": risk_mode,
            "avoid_terms": avoid_terms or [],
            "inferred_avoid_terms": inferred_avoid_list,
            "prefer_tutorial": prefer_tutorial,
            "pinned_creators": pinned_creators or [],
            "excluded_creators": excluded_creators or [],
            "min_brand_fit": float(min_brand_fit),
            "min_creators": int(min_creators or 0),
            "fee_overrides": clean_overrides,
            "t_today": self.t_today.strftime("%Y-%m-%d"),
            "is_simulated_pricing": True,
            "guarantee_disclaimer": guarantee_disclaimer,
            "summary": {
                "spent_inr": int(spent),
                "remaining_inr": int(budget_inr - spent),
                "utilization_pct": round(spent / max(budget_inr, 1) * 100.0, 1),
                "creators_count": len(selected),
                "total_posts": int(tot_posts),
                "expected_views_lo": int(tot_lo),
                "expected_views_mid": int(tot_mid),
                "expected_views_hi": int(tot_hi),
                "conservative_views_total": int(tot_lo),
                "risk_adjusted_views_total": int(tot_risk_adj),
                "expected_engagements_mid": int(tot_eng),
                "blended_cpm_inr": blended_cpm,
                "blended_cpm_expected_inr": blended_cpm,
                "blended_cpm_conservative_inr": blended_cpm_cons,
                "verified_spend_inr": int(verified_spend),
                "review_spend_inr": int(review_spend),
                "review_share_pct": review_share_pct,
                "review_budget_share_pct": review_budget_share_pct,
                "core_fit_spend_inr": int(core_fit_spend),
                "core_fit_share_pct": core_fit_share_pct,
                "capped_lifts_count": int(capped_lifts_count),
                "drift_flagged_creators_count": int(drift_flagged_count),
                "max_review_cap_pct": max_rev_cap_pct,
                "min_brand_fit_applied": round(float(min_brand_fit), 2),
                "min_creators_requested": int(min_creators or 0),
                "fee_overrides_count": len(clean_overrides),
                "rising_creators_count": int(rising_count),
                "conflicts_count": len(conflicts_resolved),
                "guarantee_disclaimer": guarantee_disclaimer,
            },
            "portfolio_guardrails": portfolio_guardrails,
            "thesis": thesis,
            "selected": selected,
            "conflicts_resolved": conflicts_resolved,
            "what_was_given_up": what_given_up,
            "what_could_prove_it_wrong": what_could_prove_wrong,
            "considered_and_skipped": skipped_highlights,
        }

    def compare_strategies(
        self,
        brief: str,
        budget_inr: int = 1_000_000,
        objective: str = "balanced",
        avoid_terms: list[str] | None = None,
        prefer_tutorial: bool = False,
        excluded_creators: list[str] | None = None,
        min_brand_fit: float = 0.24,
        min_creators: int = 0,
        fee_overrides: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """Compare Conservative, Balanced, and Growth strategies under identical constraints."""
        modes = [
            ("conservative", "Conservative", "Prioritizes lower-bound q10 reliability and 0% Needs Review spend."),
            ("balanced", "Balanced", "Balances expected reach, brand fit, uncertainty penalty, and simulated CPM."),
            ("growth", "Growth", "Prioritizes higher predicted reach (q50/q90 blend) while disclosing downside variance."),
        ]
        results: dict[str, Any] = {}
        id_sets: dict[str, set[str]] = {}
        for mode, label, desc in modes:
            p = self.build_plan(
                brief=brief,
                budget_inr=budget_inr,
                objective=objective,
                risk_mode=mode,
                avoid_terms=avoid_terms,
                prefer_tutorial=prefer_tutorial,
                excluded_creators=excluded_creators,
                min_brand_fit=min_brand_fit,
                min_creators=min_creators,
                fee_overrides=fee_overrides,
            )
            s = p["summary"]
            cids = [c["creator_id"] for c in p["selected"]]
            id_sets[mode] = set(cids)
            results[mode] = {
                "risk_mode": mode,
                "label": label,
                "description": desc,
                "downside_lambda": STRATEGY_DOWNSIDE_LAMBDA[mode],
                "max_review_cap_pct": s["max_review_cap_pct"],
                "creators_count": s["creators_count"],
                "total_posts": s["total_posts"],
                "spent_inr": s["spent_inr"],
                "utilization_pct": s["utilization_pct"],
                "expected_views_mid": s["expected_views_mid"],
                "conservative_views_total": s["conservative_views_total"],
                "expected_views_hi": s["expected_views_hi"],
                "risk_adjusted_views_total": s["risk_adjusted_views_total"],
                "blended_cpm_expected_inr": s["blended_cpm_expected_inr"],
                "blended_cpm_conservative_inr": s["blended_cpm_conservative_inr"],
                "core_fit_share_pct": s["core_fit_share_pct"],
                "review_budget_share_pct": s["review_budget_share_pct"],
                "drift_flagged_creators_count": s["drift_flagged_creators_count"],
                "selected_ids": cids,
            }

        def _jaccard(a: str, b: str) -> float:
            u = id_sets[a] | id_sets[b]
            return round(len(id_sets[a] & id_sets[b]) / max(len(u), 1), 2)

        return {
            "brief": brief,
            "budget_inr": int(budget_inr),
            "objective": objective,
            "min_brand_fit": float(min_brand_fit),
            "min_creators": int(min_creators or 0),
            "strategies": results,
            "overlap_jaccard": {
                "conservative_vs_balanced": _jaccard("conservative", "balanced"),
                "balanced_vs_growth": _jaccard("balanced", "growth"),
                "conservative_vs_growth": _jaccard("conservative", "growth"),
            },
            "guarantee_disclaimer": (
                "All three strategies share identical budget, exclusions, fees, and brand-fit constraints. "
                "Conservative mode uses calibrated 80% Mondrian q10 — it reduces downside exposure but does not guarantee outcomes."
            ),
        }

    def explain_why_not(self, current_plan: dict[str, Any], target_creator_id: str) -> dict[str, Any]:
        cid = target_creator_id.upper().strip()
        if not cid.startswith("C-"):
            digits = "".join(ch for ch in cid if ch.isdigit())
            if digits:
                cid = f"C-{int(digits):04d}"

        # Already in plan?
        for s in current_plan["selected"]:
            if s["creator_id"] == cid:
                return {
                    "creator_id": cid,
                    "status": "already_selected",
                    "message": (
                        f"{cid} is already in your plan for {s['posts']} post(s) ({_format_inr(s['spend_inr'])}), "
                        f"projected at {_short_num(s['exp_views_mid'])} views (80% range: {_short_num(s['exp_views_lo'])}–{_short_num(s['exp_views_hi'])})."
                    ),
                    "creator": s,
                }

        eligible, skipped = self._score_universe(
            brief=current_plan["brief"],
            budget_inr=current_plan["budget_inr"],
            objective=current_plan["objective"],
            risk_mode=current_plan["risk_mode"],
            avoid_terms=current_plan["avoid_terms"],
            prefer_tutorial=current_plan["prefer_tutorial"],
            excluded_creators=current_plan["excluded_creators"],
            min_brand_fit=current_plan.get("min_brand_fit", 0.24),
            fee_overrides=current_plan.get("fee_overrides"),
        )
        all_map = {r["creator_id"]: r for r in eligible + skipped}
        target = all_map.get(cid)
        if target is None:
            return {
                "creator_id": cid,
                "status": "not_found",
                "message": f"{cid} was not found in the pre-{current_plan['t_today']} creator archive.",
            }

        # Counterfactual: force-pin target into the exact same budget & compare!
        cf_eligible = [r for r in eligible]
        if cid not in {r["creator_id"] for r in eligible}:
            forced = dict(target)
            forced["excluded"] = False
            forced["max_posts"] = 1
            forced["max_spend_share"] = max(forced["max_spend_share"], forced["simulated_price_inr"] / max(current_plan["budget_inr"], 1))
            cf_eligible.append(forced)
        cf_selected, _ = self._allocate(
            cf_eligible,
            current_plan["budget_inr"],
            pinned=list(current_plan["pinned_creators"]) + [cid],
            min_creators=current_plan.get("min_creators", 0),
            risk_mode=current_plan["risk_mode"],
        )

        old_mid = current_plan["summary"]["expected_views_mid"]
        new_mid = sum(c["exp_views_mid"] for c in cf_selected)
        old_cpm = current_plan["summary"]["blended_cpm_inr"]
        new_spent = sum(c["spend_inr"] for c in cf_selected)
        new_cpm = round(new_spent / max(new_mid, 1.0) * 1000.0, 1) if new_mid else 0.0
        delta_views = new_mid - old_mid
        delta_pct = (delta_views / max(old_mid, 1.0)) * 100.0

        reasons = []
        if target["excluded"]:
            reasons.append(target["exclude_reason"] or "Excluded by policy.")
        if target["brand_fit_score"] < 0.35:
            reasons.append(f"Low brand fit ({target['brand_fit_score']:.2f}/1.00) vs. selected picks.")
        if target["audit_status"] == "Needs Review":
            reasons.append(f"Campaign Auditor flagged: {target['audit_checks'][0]}")
        if target.get("drift_severity") in ("Medium", "High"):
            reasons.append(f"Drift monitor ({target['drift_severity']}): {target['drift'].get('evidence', '')}")
        if target["simulated_price_inr"] > current_plan["budget_inr"] * 0.35:
            reasons.append(f"High simulated fee ({_format_inr(target['simulated_price_inr'])}) crowds out diversified picks.")
        if not reasons:
            reasons.append(
                f"Lower risk-adjusted return per rupee than selected creators (fee {_format_inr(target['simulated_price_inr'])}, projected {_short_num(target['pred_views_mid'])} views)."
            )

        old_ids = {c["creator_id"] for c in current_plan["selected"]}
        new_ids = {c["creator_id"] for c in cf_selected}
        dropped = sorted(old_ids - new_ids)

        reason_text = " ".join(r if r.endswith(".") else r + "." for r in reasons)
        msg = (
            f"Why not {cid}? {reason_text} "
            f"If we force-swapped {cid} in (1 post, {_format_inr(target['simulated_price_inr'])}), "
            f"we'd drop {', '.join(dropped) if dropped else 'post slots'}, shifting expected reach by "
            f"{delta_views:+,} ({delta_pct:+.1f}%) and moving CPM from ₹{old_cpm:.0f} to ₹{new_cpm:.0f}."
        )
        return {
            "creator_id": cid,
            "status": "counterfactual",
            "message": msg,
            "target": target,
            "dropped_if_swapped": dropped,
            "delta_views_mid": int(delta_views),
            "delta_views_pct": round(delta_pct, 1),
            "old_cpm_inr": old_cpm,
            "new_cpm_inr": new_cpm,
        }

    def analyze_robustness(
        self,
        current_plan: dict[str, Any],
        n_trials: int = 50,
        shock_pct: float = 0.30,
        seed: int = 42,
        comment_audit_by_cat: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compute exact Walk-Away Max Fees + ±30% Fee-Shock Monte Carlo Stress Test.

        Reuses a single _score_universe() pass so 50 perturbed allocations + binary-search
        walk-away thresholds execute in well under 1 second with strict determinism.
        """
        budget_inr = int(current_plan["budget_inr"])
        risk_mode = str(current_plan["risk_mode"])
        pinned = list(current_plan.get("pinned_creators", []))
        min_creators = int(current_plan.get("min_creators", 0))

        eligible, _ = self._score_universe(
            brief=current_plan["brief"],
            budget_inr=budget_inr,
            objective=current_plan["objective"],
            risk_mode=risk_mode,
            avoid_terms=current_plan.get("avoid_terms", []),
            prefer_tutorial=bool(current_plan.get("prefer_tutorial", False)),
            excluded_creators=current_plan.get("excluded_creators", []),
            min_brand_fit=float(current_plan.get("min_brand_fit", 0.24)),
            fee_overrides=current_plan.get("fee_overrides"),
        )
        base_sel, _ = self._allocate(eligible, budget_inr, pinned=pinned, min_creators=min_creators, risk_mode=risk_mode)
        base_ids = [c["creator_id"] for c in base_sel]
        base_id_set = set(base_ids)

        def _alloc_with_prices(price_overrides: dict[str, int]) -> list[dict[str, Any]]:
            mod = []
            for r in eligible:
                cid = r["creator_id"]
                if cid in price_overrides:
                    new_p = max(1_000, int(price_overrides[cid]))
                    old_p = max(int(r["simulated_price_inr"]), 1)
                    rc = dict(r)
                    rc["simulated_price_inr"] = new_p
                    rc["utility_per_inr"] = float(r["utility_per_inr"]) * (old_p / new_p)
                    rc["exp_cpm_expected_inr"] = round(new_p / max(r["pred_views_mid"], 1.0) * 1000.0, 1)
                    rc["exp_cpm_conservative_inr"] = round(new_p / max(r["pred_views_lo"], 1.0) * 1000.0, 1)
                    mod.append(rc)
                else:
                    mod.append(r)
            mod.sort(key=lambda x: x["utility_per_inr"], reverse=True)
            sel, _ = self._allocate(mod, budget_inr, pinned=pinned, min_creators=min_creators, risk_mode=risk_mode)
            return sel

        # 1) Deterministic Walk-Away Max Fee per creator (binary search on [base_fee, 3.0x base_fee])
        cat_notes = comment_audit_by_cat or {}
        walk_away_rows: list[dict[str, Any]] = []
        for c in base_sel[:15]:
            cid = c["creator_id"]
            base_fee = int(c["simulated_price_inr"])
            hi_cap = int(min(budget_inr, max(base_fee * 3, base_fee + 25_000)))
            lo, hi = base_fee, hi_cap
            # Verify whether creator drops at hi_cap
            sel_hi = _alloc_with_prices({cid: hi_cap})
            ids_hi = {x["creator_id"] for x in sel_hi}
            if cid in ids_hi:
                max_fee = hi_cap
                capped_at_max = True
                backup_id = None
            else:
                capped_at_max = False
                for _ in range(9):
                    mid = (lo + hi) // 2
                    if mid == lo or mid == hi:
                        break
                    ids_mid = {x["creator_id"] for x in _alloc_with_prices({cid: mid})}
                    if cid in ids_mid:
                        lo = mid
                    else:
                        hi = mid
                max_fee = int(round(lo / 500.0) * 500)
                sel_drop = _alloc_with_prices({cid: max(hi, base_fee + 1_000)})
                added_alts = [x["creator_id"] for x in sel_drop if x["creator_id"] not in base_id_set]
                backup_id = added_alts[0] if added_alts else None

            headroom_pct = round((max_fee / max(base_fee, 1) - 1.0) * 100.0, 1)
            cat_info = cat_notes.get(c["category_name"])
            if cat_info and cat_info.get("videos_sampled", 0) >= 10:
                scrutiny = cat_info.get("skeptic_flag_pct", 0)
                hinglish = cat_info.get("lang_hinglish_pct", 0)
                intent = cat_info.get("purchase_intent_pct", 0)
                if scrutiny >= 10:
                    angle = f"Address product proof & paid-promo clarity ({scrutiny}% scrutiny in {c['category_name']} benchmark)."
                elif hinglish >= 30:
                    angle = f"Use Hinglish comparison hook ({hinglish}% Hinglish, {intent}% intent in category benchmark)."
                else:
                    angle = f"Lead with clear demo/value ({intent}% intent in {c['category_name']} benchmark)."
            else:
                angle = f"Brief {c.get('primary_format', 'Long-form')} demo with clear disclosure."

            walk_away_rows.append({
                "creator_id": cid,
                "category_name": c["category_name"],
                "primary_format": c.get("primary_format", "Long-form"),
                "posts": c["posts"],
                "simulated_fee_inr": base_fee,
                "walk_away_max_fee_inr": int(max_fee),
                "headroom_pct": headroom_pct,
                "capped_at_search_limit": capped_at_max,
                "backup_creator_id": backup_id,
                "audience_angle": angle,
                "angle_source": "Independent 7,110-comment category benchmark (not creator-specific)" if cat_info else "Format default",
            })

        # 2) Seeded ±30% Monte Carlo Fee-Shock Stress Test
        rng = np.random.default_rng(int(seed))
        n_t = int(max(10, min(n_trials, 100)))
        sp = float(max(0.05, min(shock_pct, 0.60)))
        retentions: list[float] = []
        cpms: list[float] = []
        views_list: list[int] = []
        appear_count: dict[str, int] = {cid: 0 for cid in base_ids}

        for _ in range(n_t):
            pert = {
                r["creator_id"]: int(round(r["simulated_price_inr"] * float(rng.uniform(1.0 - sp, 1.0 + sp))))
                for r in eligible
            }
            sim_sel = _alloc_with_prices(pert)
            sim_ids = {x["creator_id"] for x in sim_sel}
            for cid in base_ids:
                if cid in sim_ids:
                    appear_count[cid] += 1
            retentions.append(len(base_id_set & sim_ids) / max(len(base_id_set), 1) * 100.0)
            s_spent = sum(x["spend_inr"] for x in sim_sel)
            s_views = sum(x["exp_views_mid"] for x in sim_sel)
            views_list.append(int(s_views))
            cpms.append(float(s_spent / max(s_views, 1.0) * 1000.0))

        stability_by_creator = [
            {
                "creator_id": cid,
                "retention_pct": round(appear_count[cid] / n_t * 100.0, 1),
                "tier": "Core Anchor" if appear_count[cid] / n_t >= 0.75 else ("Stable" if appear_count[cid] / n_t >= 0.50 else "Price-Sensitive"),
            }
            for cid in base_ids
        ]
        stability_by_creator.sort(key=lambda x: x["retention_pct"], reverse=True)
        core_anchors = [x["creator_id"] for x in stability_by_creator if x["retention_pct"] >= 75.0]
        price_sensitive = [x["creator_id"] for x in stability_by_creator if x["retention_pct"] < 50.0]

        return {
            "budget_inr": budget_inr,
            "risk_mode": risk_mode,
            "n_trials": n_t,
            "shock_pct": round(sp * 100.0, 0),
            "seed": int(seed),
            "baseline_creators_count": len(base_ids),
            "stress_summary": {
                "mean_retention_pct": round(float(np.mean(retentions)), 1),
                "min_retention_pct": round(float(np.min(retentions)), 1),
                "cpm_p10_inr": round(float(np.percentile(cpms, 10)), 1),
                "cpm_p50_inr": round(float(np.percentile(cpms, 50)), 1),
                "cpm_p90_inr": round(float(np.percentile(cpms, 90)), 1),
                "views_p10": int(round(float(np.percentile(views_list, 10)))),
                "views_p50": int(round(float(np.percentile(views_list, 50)))),
                "views_p90": int(round(float(np.percentile(views_list, 90)))),
                "core_anchors_count": len(core_anchors),
                "price_sensitive_count": len(price_sensitive),
            },
            "core_anchors": core_anchors,
            "price_sensitive": price_sensitive,
            "stability_by_creator": stability_by_creator,
            "walk_away_negotiation_sheet": walk_away_rows,
            "disclaimer": (
                "Walk-away fees are deterministic binary-search thresholds against SIMULATED baseline fees "
                "holding other quotes fixed. ±30% Monte Carlo perturbs every candidate quote simultaneously "
                "to stress-test portfolio stability — actual brand quotes must be confirmed directly."
            ),
        }

    @staticmethod
    def diff_plans(old_plan: dict[str, Any], new_plan: dict[str, Any]) -> dict[str, Any]:
        old_map = {c["creator_id"]: c for c in old_plan["selected"]}
        new_map = {c["creator_id"]: c for c in new_plan["selected"]}
        added = [cid for cid in new_map if cid not in old_map]
        dropped = [cid for cid in old_map if cid not in new_map]
        changed_posts = [
            {"creator_id": cid, "from_posts": old_map[cid]["posts"], "to_posts": new_map[cid]["posts"]}
            for cid in new_map
            if cid in old_map and new_map[cid]["posts"] != old_map[cid]["posts"]
        ]
        d_budget = new_plan["budget_inr"] - old_plan["budget_inr"]
        d_spent = new_plan["summary"]["spent_inr"] - old_plan["summary"]["spent_inr"]
        d_views = new_plan["summary"]["expected_views_mid"] - old_plan["summary"]["expected_views_mid"]
        d_cons = new_plan["summary"].get("expected_views_lo", 0) - old_plan["summary"].get("expected_views_lo", 0)
        d_cpm = round(new_plan["summary"]["blended_cpm_inr"] - old_plan["summary"]["blended_cpm_inr"], 1)
        d_review = round(
            new_plan["summary"].get("review_budget_share_pct", 0.0)
            - old_plan["summary"].get("review_budget_share_pct", 0.0),
            1,
        )
        d_drift = (
            new_plan["summary"].get("drift_flagged_creators_count", 0)
            - old_plan["summary"].get("drift_flagged_creators_count", 0)
        )
        return {
            "delta_budget_inr": int(d_budget),
            "delta_spent_inr": int(d_spent),
            "delta_views_mid": int(d_views),
            "delta_conservative_views": int(d_cons),
            "delta_cpm_inr": d_cpm,
            "delta_review_share_pct": d_review,
            "delta_drift_flagged": int(d_drift),
            "added": added,
            "dropped": dropped,
            "changed_posts": changed_posts,
        }
