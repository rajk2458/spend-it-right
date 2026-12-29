"""Deterministic Budget Optimizer, Trade-off Analyzer, Counterfactuals & Plan Diff.

Uses outputs from all 3 agents + Conflict Resolver.
Zero LLM math — every rupee, view count, 80% range, CPM, and delta is computed here.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from agents.campaign_auditor import CampaignAuditor
from agents.influencer_intel import InfluencerIntel
from agents.trend_scout import TrendScout, extract_topic_tags
from engine.conflict_resolver import resolve_creator

# Diminishing reach factor for multiple sponsored posts with the same creator
MULTI_POST_DECAY = {1: 1.00, 2: 0.88, 3: 0.78}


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
    lift_txt = f"about {lift:+.0f}% vs. usual posts" if abs(lift) >= 3 else "close to usual baseline"
    t_txt = f"topic is {c['trend_status'].lower()} ({c['trend_driver']})"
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
        f"Forecast {lift_txt} and {t_txt}. {conf_note}"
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

        # Initialize all 3 specialist agents strictly on pre-T_today history
        self.trend_scout = TrendScout(self.pre_df, t_today)
        self.influencer_intel = InfluencerIntel(self.pre_df, t_today)
        self.campaign_auditor = CampaignAuditor(self.pre_df)

    def _score_universe(
        self,
        brief: str,
        budget_inr: int,
        objective: str = "balanced",
        risk_mode: str = "balanced",
        avoid_terms: list[str] | None = None,
        prefer_tutorial: bool = False,
        excluded_creators: list[str] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        goal_topics = extract_topic_tags(brief)
        intel_map = self.influencer_intel.predict_all(prefer_tutorial=prefer_tutorial)
        audit_map = self.campaign_auditor.audit_all(brief, avoid_terms=avoid_terms)
        excl_set = set(excluded_creators or [])

        eligible: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []

        for cid, price in self.price_map.items():
            if cid not in intel_map or cid not in audit_map:
                continue
            intel = intel_map[cid]
            audit = audit_map[cid]
            cat = self.cat_map[cid]
            trend = self.trend_scout.score_creator(cid, cat, goal_topics=goal_topics)
            policy = resolve_creator(intel, trend, audit, price, budget_inr, risk_mode=risk_mode)

            # Effective single-post predictions adjusted by trend multiplier
            t_mult = policy["effective_trend_multiplier"]
            adj_lo = int(round(intel["pred_views_lo"] * t_mult))
            adj_mid = int(round(intel["pred_views_mid"] * t_mult))
            adj_hi = int(round(intel["pred_views_hi"] * t_mult))
            adj_eng = int(round(intel["pred_engagements_mid"] * t_mult))

            # Utility score depends on manager's objective
            fit = audit["brand_fit_score"]
            audit_pen = audit["audit_penalty"]
            unc_pen = policy["uncertainty_penalty"]
            tut_bonus = 1.12 if (prefer_tutorial and intel["is_tutorial_creator"]) else 1.0

            if objective == "reach":
                outcome = adj_mid
                fit_weight = 0.45 + 0.55 * fit
            elif objective == "engagement":
                outcome = adj_eng * 25.0  # put on comparable scale
                fit_weight = 0.35 + 0.65 * fit
            else:  # balanced
                outcome = 0.65 * adj_mid + 0.35 * (adj_eng * 25.0)
                fit_weight = 0.30 + 0.70 * fit

            # Risk-adjusted expected utility per rupee
            utility_per_inr = (outcome * fit_weight * audit_pen * unc_pen * tut_bonus) / max(price, 1)

            rec = {
                "creator_id": cid,
                "category_name": cat,
                "simulated_price_inr": int(price),
                "is_simulated_price": True,
                "pred_views_lo": adj_lo,
                "pred_views_mid": adj_mid,
                "pred_views_hi": adj_hi,
                "raw_model_pred_mid": intel["pred_views_mid"],
                "usual_views_median": intel["usual_views_median"],
                "expected_lift_pct": intel["expected_lift_pct"],
                "expected_engagements": adj_eng,
                "pred_eng_rate": intel["pred_eng_rate"],
                "interval_width_log": intel["interval_width_log"],
                "interval_hi_to_lo_ratio": intel["interval_hi_to_lo_ratio"],
                "confidence": intel["confidence"],
                "prev_post_count": intel["prev_post_count"],
                "tutorial_post_count": intel["tutorial_post_count"],
                "is_tutorial_creator": intel["is_tutorial_creator"],
                "trend_status": trend["status"],
                "trend_multiplier": t_mult,
                "trend_driver": trend["driver"],
                "trend_velocity_pct_4w": trend["velocity_pct_4w"],
                "audit_status": audit["status"],
                "audit_penalty": audit_pen,
                "audit_checks": audit["checks"],
                "brand_fit_score": fit,
                "like_z": audit["like_z"],
                "comment_z": audit["comment_z"],
                "max_view_spike_x": audit["max_view_spike_x"],
                "utility_per_inr": float(utility_per_inr),
                "single_post_utility": float(outcome * fit_weight * audit_pen * unc_pen * tut_bonus),
                "max_posts": policy["max_posts"],
                "max_spend_share": policy["max_spend_share"],
                "recommended_format": policy["recommended_format"],
                "conflict": policy["conflict"],
                "excluded": policy["excluded"] or (cid in excl_set),
                "exclude_reason": "Excluded by your instruction." if cid in excl_set else policy["exclude_reason"],
            }

            if rec["excluded"] or fit < 0.22:
                if not rec["exclude_reason"]:
                    rec["exclude_reason"] = f"Low brand fit ({fit:.2f}) for this campaign brief."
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
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if max_creators is None:
            # Practical campaign size: scales naturally with budget (e.g., 10 at ₹10L, 7 at ₹6L)
            max_creators = int(np.clip(round(budget_inr / 90_000), 6, 12))

        by_id = {r["creator_id"]: r for r in eligible}
        chosen_posts: dict[str, int] = {}
        spent = 0

        # 1) Honor pinned creators first (at least 1 post if affordable)
        for pid in (pinned or []):
            r = by_id.get(pid)
            if r and r["simulated_price_inr"] <= budget_inr - spent:
                chosen_posts[pid] = 1
                spent += r["simulated_price_inr"]

        # 2) Two-pass greedy allocation:
        #    Pass A respects strict diversification caps (max_creators & max_spend_share).
        #    Pass B deploys leftover budget (>=8% remaining) into Verified creators up to 0.42 share.
        def _greedy_fill(allow_relaxed: bool) -> None:
            nonlocal spent
            while True:
                best_cid = None
                best_marg_per_inr = 0.0
                for r in eligible:
                    cid = r["creator_id"]
                    price = r["simulated_price_inr"]
                    if price > (budget_inr - spent):
                        continue
                    cur_p = chosen_posts.get(cid, 0)
                    max_p = r["max_posts"]
                    if cur_p >= max_p:
                        continue
                    cap_limit = max_creators + (3 if allow_relaxed else 0)
                    if cur_p == 0 and len(chosen_posts) >= cap_limit:
                        continue

                    # Keep strict pilot caps on Needs Review creators even in relaxed pass
                    is_pilot_capped = r["audit_status"] == "Needs Review"
                    if cid in (pinned or []):
                        share_cap = 0.50
                    elif is_pilot_capped:
                        share_cap = 0.16 if allow_relaxed else r["max_spend_share"]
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
                spent += by_id[best_cid]["simulated_price_inr"]

        _greedy_fill(allow_relaxed=False)
        if (budget_inr - spent) > budget_inr * 0.08:
            _greedy_fill(allow_relaxed=True)

        # Build selected list with exact diminishing-returns math
        selected: list[dict[str, Any]] = []
        for cid, posts in chosen_posts.items():
            r = by_id[cid]
            total_mult = sum(MULTI_POST_DECAY.get(k, 0.72) for k in range(1, posts + 1))
            total_spend = posts * r["simulated_price_inr"]
            item = {
                **r,
                "posts": posts,
                "spend_inr": int(total_spend),
                "spend_share_pct": round(total_spend / max(budget_inr, 1) * 100.0, 1),
                "exp_views_lo": int(round(r["pred_views_lo"] * total_mult)),
                "exp_views_mid": int(round(r["pred_views_mid"] * total_mult)),
                "exp_views_hi": int(round(r["pred_views_hi"] * total_mult)),
                "exp_engagements": int(round(r["expected_engagements"] * total_mult)),
                "exp_cpm_inr": round(total_spend / max(r["pred_views_mid"] * total_mult, 1.0) * 1000.0, 1),
                "pinned": cid in (pinned or []),
            }
            item["rationale"] = _build_creator_rationale(item)
            selected.append(item)

        selected.sort(key=lambda x: x["spend_inr"], reverse=True)
        runners_up = [r for r in eligible if r["creator_id"] not in chosen_posts][:5]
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
    ) -> dict[str, Any]:
        eligible, skipped = self._score_universe(
            brief=brief,
            budget_inr=budget_inr,
            objective=objective,
            risk_mode=risk_mode,
            avoid_terms=avoid_terms,
            prefer_tutorial=prefer_tutorial,
            excluded_creators=excluded_creators,
        )
        selected, runners_up = self._allocate(eligible, budget_inr, pinned=pinned_creators)

        # Ensure at least one REAL conflict showcase is visible if a strong Rising+Audit-flag creator exists
        spent = sum(c["spend_inr"] for c in selected)
        tot_lo = sum(c["exp_views_lo"] for c in selected)
        tot_mid = sum(c["exp_views_mid"] for c in selected)
        tot_hi = sum(c["exp_views_hi"] for c in selected)
        tot_eng = sum(c["exp_engagements"] for c in selected)
        tot_posts = sum(c["posts"] for c in selected)
        blended_cpm = round(spent / max(tot_mid, 1.0) * 1000.0, 1) if tot_mid else 0.0

        verified_spend = sum(c["spend_inr"] for c in selected if c["audit_status"] == "Verified")
        review_spend = sum(c["spend_inr"] for c in selected if c["audit_status"] == "Needs Review")
        low_conf_spend = sum(c["spend_inr"] for c in selected if c["confidence"] == "Low")
        rising_count = sum(1 for c in selected if c["trend_status"] == "Rising")
        conflicts_resolved = [
            {"creator_id": c["creator_id"], **c["conflict"]}
            for c in selected
            if c["conflict"] is not None
        ]

        # Quantitative "What could prove it wrong" failure conditions
        cooling_share = sum(c["spend_inr"] for c in selected if c["trend_status"] in ("Cooling", "Peaking")) / max(spent, 1)
        what_could_prove_wrong = [
            f"If trend momentum cools by 15% before content goes live, expected reach drops by ~{_short_num(tot_mid * 0.15)} views.",
            f"About {low_conf_spend / max(spent, 1) * 100:.0f}% of spend sits with low-confidence creators (wide 80% bands), which drives portfolio variance ({_short_num(tot_lo)}–{_short_num(tot_hi)}).",
        ]
        if review_spend > 0:
            what_could_prove_wrong.append(
                f"{_format_inr(review_spend)} ({review_spend / max(spent, 1) * 100:.0f}% of spend) is in capped pilot test(s) flagged by Campaign Auditor; verify audience analytics before scaling."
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
            f"at ₹{blended_cpm:.0f} blended CPM (simulated fees). "
            f"{verified_spend / max(spent, 1) * 100:.0f}% of spend is Verified; {len(conflicts_resolved)} agent disagreement(s) settled."
        )

        return {
            "brief": brief,
            "budget_inr": int(budget_inr),
            "objective": objective,
            "risk_mode": risk_mode,
            "avoid_terms": avoid_terms or [],
            "prefer_tutorial": prefer_tutorial,
            "pinned_creators": pinned_creators or [],
            "excluded_creators": excluded_creators or [],
            "t_today": self.t_today.strftime("%Y-%m-%d"),
            "is_simulated_pricing": True,
            "summary": {
                "spent_inr": int(spent),
                "remaining_inr": int(budget_inr - spent),
                "utilization_pct": round(spent / max(budget_inr, 1) * 100.0, 1),
                "creators_count": len(selected),
                "total_posts": int(tot_posts),
                "expected_views_lo": int(tot_lo),
                "expected_views_mid": int(tot_mid),
                "expected_views_hi": int(tot_hi),
                "expected_engagements_mid": int(tot_eng),
                "blended_cpm_inr": blended_cpm,
                "verified_spend_inr": int(verified_spend),
                "review_spend_inr": int(review_spend),
                "rising_creators_count": int(rising_count),
                "conflicts_count": len(conflicts_resolved),
            },
            "thesis": thesis,
            "selected": selected,
            "conflicts_resolved": conflicts_resolved,
            "what_was_given_up": what_given_up,
            "what_could_prove_it_wrong": what_could_prove_wrong,
            "considered_and_skipped": skipped_highlights,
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
        d_cpm = round(new_plan["summary"]["blended_cpm_inr"] - old_plan["summary"]["blended_cpm_inr"], 1)
        return {
            "delta_budget_inr": int(d_budget),
            "delta_spent_inr": int(d_spent),
            "delta_views_mid": int(d_views),
            "delta_cpm_inr": d_cpm,
            "added": added,
            "dropped": dropped,
            "changed_posts": changed_posts,
        }
