"""Conflict Resolution Engine — explicitly settles disagreements across the 3 agents.

Handles 4 canonical disagreement cases transparently and deterministically:
1. RISING_TREND_VS_AUDIT_FLAG: Rising topic + Needs Review audit -> Cap to 1 pilot post.
2. STRONG_MODEL_VS_COOLING_TREND: Model predicts lift vs. cooling/peaking topic -> Discount & pivot to evergreen format.
3. HIGH_UNCERTAINTY_VS_HIGH_FIT: Wide 80% interval vs. Verified high fit -> Allow 1 high-upside test post.
4. TREND_RISING_VS_POOR_FIT: Rising topic vs. low brand fit -> Exclude & explain in skipped list.
"""

from __future__ import annotations

from typing import Any


def resolve_creator(
    intel: dict[str, Any],
    trend: dict[str, Any],
    audit: dict[str, Any],
    price_inr: int,
    budget_inr: int,
    risk_mode: str = "balanced",
) -> dict[str, Any]:
    t_status = trend["status"]
    a_status = audit["status"]
    fit = float(audit["brand_fit_score"])
    lift = float(intel["expected_lift_ratio"])
    conf = intel["confidence"]
    width_x = float(intel["interval_hi_to_lo_ratio"])

    max_posts = 3
    max_spend_share = 0.28
    excluded = False
    exclude_reason: str | None = None
    recommended_format = "Tutorial / Honest Review" if intel.get("is_tutorial_creator") else "Integrated Feature"
    conflict: dict[str, Any] | None = None
    effective_trend_mult = float(trend["trend_multiplier"])
    risk_weight = {"conservative": 0.45, "balanced": 0.22, "experimental": 0.05, "growth": 0.05}.get(risk_mode, 0.22)

    # Hard exclusion: Manager avoid-term match
    if a_status == "Excluded (Avoid Term)":
        excluded = True
        exclude_reason = "Matched a topic you asked to avoid."
        max_posts = 0
    # Case 4: Rising trend vs. Poor brand fit
    elif t_status == "Rising" and fit < 0.28:
        excluded = True
        exclude_reason = f"Rising trend ({trend['driver']}), but poor brand fit ({fit:.2f}/1.00)."
        max_posts = 0
        conflict = {
            "type": "TREND_RISING_VS_POOR_FIT",
            "severity": "high",
            "agents": ["Trend Scout", "Campaign Auditor"],
            "disagreement": f"Trend Scout flags {trend['driver']} as Rising, but Campaign Auditor scores brand fit low ({fit:.2f}).",
            "resolution": "Excluded automatically to protect brand relevance; surfaced under Considered & Skipped.",
            "badge": "Trend vs. Fit",
        }
    # Case 1: Rising trend vs. Audit Flag (Needs Review)
    elif a_status == "Needs Review" and (t_status == "Rising" or lift >= 1.05):
        if risk_mode == "conservative":
            excluded = True
            exclude_reason = "Conservative mode: skipped due to unusual engagement pattern."
            max_posts = 0
            conflict = {
                "type": "RISING_TREND_VS_AUDIT_FLAG",
                "severity": "high",
                "agents": ["Trend Scout", "Campaign Auditor"],
                "disagreement": f"Trend Scout/Intel see upside ({trend['status']}, {intel['expected_lift_pct']:+.0f}% vs baseline), while Campaign Auditor flagged unusual patterns.",
                "resolution": "Held out under Conservative risk mode — verify audience analytics before spending.",
                "badge": "Held (Audit Flag)",
            }
        else:
            max_posts = 1
            max_spend_share = 0.12
            recommended_format = "1 Small Pilot Post (Verify Analytics First)"
            conflict = {
                "type": "RISING_TREND_VS_AUDIT_FLAG",
                "severity": "high",
                "agents": ["Trend Scout", "Campaign Auditor"],
                "disagreement": f"Trend Scout sees {trend['status']} momentum ({trend['driver']}), while Campaign Auditor flagged: {audit['checks'][0]}",
                "resolution": "Capped at 1 pilot post (≤12% of budget) instead of scaling up or blindly rejecting.",
                "badge": "Pilot Cap (Conflict)",
            }
    # Audit flag without rising trend in conservative mode
    elif a_status == "Needs Review":
        if risk_mode == "conservative":
            excluded = True
            exclude_reason = "Skipped in Conservative mode due to Campaign Auditor check flag."
            max_posts = 0
        else:
            max_posts = 1
            max_spend_share = 0.12
            recommended_format = "1 Pilot Post (Check Metrics First)"
            conflict = {
                "type": "MODEL_VS_AUDIT_FLAG",
                "severity": "medium",
                "agents": ["Influencer Intel", "Campaign Auditor"],
                "disagreement": f"Influencer Intel projects {intel['pred_views_mid']:,} views, while Campaign Auditor noted an unusual metric pattern.",
                "resolution": "Capped at 1 pilot post with a 28% confidence discount until analytics are verified.",
                "badge": "Audit Caution",
            }
    # Case 2: Strong Model Lift vs. Cooling/Peaking Trend
    elif lift >= 1.05 and t_status in ("Cooling", "Peaking"):
        max_posts = 1
        effective_trend_mult = min(effective_trend_mult, 0.94)
        recommended_format = "Evergreen Tutorial / Review (Avoid Trend Hook)"
        conflict = {
            "type": "STRONG_MODEL_VS_COOLING_TREND",
            "severity": "medium",
            "agents": ["Influencer Intel", "Trend Scout"],
            "disagreement": f"Influencer Intel expects {intel['expected_lift_pct']:+.0f}% lift vs. usual posts, while Trend Scout flags {trend['driver']} as {t_status}.",
            "resolution": "Discounted expected reach and capped at 1 evergreen post instead of chasing a cooling trend.",
            "badge": "Model vs. Trend",
        }
    # Case 3: High Uncertainty (Wide 80% Range) vs. Clean Brand Fit
    elif conf == "Low" and a_status == "Verified" and fit >= 0.45:
        max_posts = 1
        max_spend_share = 0.15
        recommended_format = "1 High-Upside Test Slot"
        conflict = {
            "type": "HIGH_UNCERTAINTY_VS_HIGH_FIT",
            "severity": "low",
            "agents": ["Influencer Intel", "Campaign Auditor"],
            "disagreement": f"Campaign Auditor marks creator Verified with strong fit ({fit:.2f}), but Influencer Intel reports wide uncertainty ({width_x:.1f}× range; {intel['prev_post_count']} prior posts).",
            "resolution": "Sized as 1 smaller test slot to capture upside without risking core campaign reach.",
            "badge": "Wide Range Probe",
        }
    elif conf == "Medium":
        max_posts = 2

    # Compute uncertainty penalty on effective score (penalizes wide 80% intervals)
    uncertainty_penalty = 1.0 / (1.0 + risk_weight * max(0.0, intel["interval_width_log"] - 1.3))
    # Ensure budget affordability cap
    if price_inr > budget_inr * max_spend_share and max_posts == 1 and conflict is not None:
        # Pilot cap exceeded by single post fee — exclude cleanly
        excluded = True
        exclude_reason = f"Single-post fee (₹{price_inr:,}) exceeds pilot cap ({int(max_spend_share*100)}% of budget)."
        max_posts = 0

    return {
        "excluded": excluded,
        "exclude_reason": exclude_reason,
        "max_posts": max_posts,
        "max_spend_share": max_spend_share,
        "effective_trend_multiplier": round(effective_trend_mult, 3),
        "uncertainty_penalty": round(float(uncertainty_penalty), 3),
        "recommended_format": recommended_format,
        "conflict": conflict,
    }
