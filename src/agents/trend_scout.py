"""Agent 1: Trend Scout — forecasts which categories & topics are likely to grow.

Runs strictly on pre-T_today historical posts. Computes weekly buckets,
EWMA / linear log-velocity over recent weeks vs. prior baseline window,
and post-count acceleration. Labels each topic Rising, Peaking, Stable, or Cooling
with an explicit, bounded trend_multiplier used directly by the budget optimizer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

TOPIC_LEXICON: dict[str, str] = {
    "skincare_beauty": r"skin|sunscreen|serum|makeup|beauty|glow|acne|hair|routine|cosmetic|cream|lotion|facewash|lipstick|grooming",
    "tutorials_howto": r"tutorial|how to|tips|guide|diy|hack|routine|step by step|beginner|learn|recipe|cook",
    "reviews_unboxing": r"review|honest|unboxing|test|worth it|best|vs|comparison|hands on|first look",
    "college_youth": r"college|student|hostel|exam|campus|freshers|study|career|job|interview|budget|pocket",
    "tech_gadgets": r"phone|mobile|laptop|app|tech|gadget|camera|iphone|android|5g|oneplus|xiaomi|samsung|redmi|pubg|pc",
    "fashion_lifestyle": r"fashion|haul|outfit|style|lookbook|clothes|wear|wedding|vlog|shopping|myntra|lifestyle|travel",
    "fitness_health": r"fitness|workout|gym|diet|weight|yoga|health|protein|exercise|running|healthy",
    "food_cooking": r"recipe|food|street food|cooking|biryani|chicken|kitchen|taste|challenge|eat|snack",
    "comedy_sketches": r"comedy|funny|prank|sketch|roast|standup|stand up|parody|meme|laugh|spoof|vines",
    "entertainment_drama": r"episode|show|serial|drama|bigg boss|interview|kapil|celebrity|bollywood|trailer|teaser|web series",
    "music_songs": r"official video|full song|lyric|music video|cover|remix|dj|singer|audio|album|jukebox",
    "news_current": r"news|breaking|modi|election|live|india|report|debate|supreme court|politics|exclusive",
    "education_explainer": r"explained|facts|science|history|upsc|jee|neet|math|english|gk|knowledge|course",
}

COMPILED_TOPICS = {k: re.compile(v, re.IGNORECASE) for k, v in TOPIC_LEXICON.items()}


def extract_topic_tags(text: str) -> list[str]:
    if not isinstance(text, str) or not text:
        return []
    return [topic for topic, pat in COMPILED_TOPICS.items() if pat.search(text)]


@dataclass
class TrendSignal:
    name: str
    kind: str  # "category" or "topic"
    status: str  # "Rising" | "Peaking" | "Stable" | "Cooling"
    velocity_pct_4w: float
    post_growth_pct_4w: float
    recent_weekly_med_views: int
    prior_weekly_med_views: int
    recent_post_count: int
    trend_multiplier: float
    forecast_next_2w_change_pct: float
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "status": self.status,
            "velocity_pct_4w": round(self.velocity_pct_4w, 1),
            "post_growth_pct_4w": round(self.post_growth_pct_4w, 1),
            "recent_weekly_med_views": int(self.recent_weekly_med_views),
            "prior_weekly_med_views": int(self.prior_weekly_med_views),
            "recent_post_count": int(self.recent_post_count),
            "trend_multiplier": round(self.trend_multiplier, 3),
            "forecast_next_2w_change_pct": round(self.forecast_next_2w_change_pct, 1),
            "summary": self.summary,
        }


def _compute_signal(df: pd.DataFrame, mask: pd.Series, name: str, kind: str, t_today: pd.Timestamp) -> TrendSignal | None:
    sub = df[mask].copy()
    if len(sub) < 12:
        return None

    # Compare recent 4 weeks vs. preceding 8 weeks (strictly < T_today)
    w_recent_start = t_today - pd.Timedelta(days=28)
    w_prior_start = t_today - pd.Timedelta(days=84)
    recent = sub[sub["published_at"] >= w_recent_start]
    prior = sub[(sub["published_at"] >= w_prior_start) & (sub["published_at"] < w_recent_start)]

    if len(recent) < 4 or len(prior) < 6:
        return None

    rec_med = float(recent["views"].median())
    pri_med = float(prior["views"].median())
    vel_pct = ((rec_med - pri_med) / max(pri_med, 1.0)) * 100.0

    # Weekly post rate (4 weeks vs 8 weeks normalized per week)
    rec_rate = len(recent) / 4.0
    pri_rate = len(prior) / 8.0
    post_growth_pct = ((rec_rate - pri_rate) / max(pri_rate, 0.25)) * 100.0

    # Simple weekly EWMA linear slope on log median views across last 10 weeks
    sub["weeks_ago"] = ((t_today - sub["published_at"]).dt.total_seconds() / (7 * 86400.0)).clip(0, 12)
    sub["week_bin"] = sub["weeks_ago"].astype(int)
    weekly = sub.groupby("week_bin")["views"].median().sort_index(ascending=False)  # oldest -> newest
    slope_log_per_week = 0.0
    if len(weekly) >= 4:
        xs = np.arange(len(weekly), dtype=np.float64)
        ys = np.log1p(weekly.to_numpy(dtype=np.float64))
        slope_log_per_week = float(np.polyfit(xs, ys, 1)[0])
    forecast_2w_pct = float((np.exp(np.clip(slope_log_per_week * 2.0, -0.45, 0.45)) - 1.0) * 100.0)

    # Check saturation / peaking (post volume surging while median views fall)
    if post_growth_pct > 25.0 and vel_pct < -5.0:
        status = "Peaking"
        mult = float(np.clip(1.0 + slope_log_per_week * 1.2, 0.88, 0.99))
        summary = f"Crowding up (+{post_growth_pct:.0f}% post volume) while views per post cooled ({vel_pct:.0f}%)."
    elif vel_pct >= 12.0 or forecast_2w_pct >= 8.0:
        status = "Rising"
        mult = float(np.clip(1.0 + min(0.22, max(0.05, forecast_2w_pct / 100.0)), 1.05, 1.22))
        summary = f"Gaining momentum ({vel_pct:+.0f}% vs prior 8 wks; est. {forecast_2w_pct:+.0f}% next 2 wks)."
    elif vel_pct <= -12.0 or forecast_2w_pct <= -8.0:
        status = "Cooling"
        mult = float(np.clip(1.0 + max(-0.18, min(-0.04, forecast_2w_pct / 100.0)), 0.82, 0.96))
        summary = f"Softening ({vel_pct:+.0f}% vs prior 8 wks; est. {forecast_2w_pct:+.0f}% next 2 wks)."
    else:
        status = "Stable"
        mult = 1.0
        summary = f"Holding steady ({vel_pct:+.0f}% vs prior 8 wks)."

    return TrendSignal(
        name=name,
        kind=kind,
        status=status,
        velocity_pct_4w=vel_pct,
        post_growth_pct_4w=post_growth_pct,
        recent_weekly_med_views=int(round(rec_med)),
        prior_weekly_med_views=int(round(pri_med)),
        recent_post_count=int(len(recent)),
        trend_multiplier=mult,
        forecast_next_2w_change_pct=forecast_2w_pct,
        summary=summary,
    )


class TrendScout:
    def __init__(self, pre_df: pd.DataFrame, t_today: pd.Timestamp) -> None:
        self.t_today = t_today
        self.pre_df = pre_df.copy()
        text = (
            self.pre_df["title"].fillna("")
            + " "
            + self.pre_df["tags"].fillna("").str.replace("|", " ", regex=False)
        )
        self.pre_df["_topics"] = text.apply(extract_topic_tags)

        # Compute category signals
        self.category_signals: dict[str, TrendSignal] = {}
        for cat_name in sorted(self.pre_df["category_name"].dropna().unique()):
            sig = _compute_signal(
                self.pre_df,
                self.pre_df["category_name"] == cat_name,
                str(cat_name),
                "category",
                t_today,
            )
            if sig is not None:
                self.category_signals[str(cat_name)] = sig

        # Compute topic signals
        self.topic_signals: dict[str, TrendSignal] = {}
        for topic in TOPIC_LEXICON:
            mask = self.pre_df["_topics"].apply(lambda lst, t=topic: t in lst)
            sig = _compute_signal(self.pre_df, mask, topic, "topic", t_today)
            if sig is not None:
                self.topic_signals[topic] = sig

        # Per-creator dominant topics (from pre-T_today history)
        self.creator_topics: dict[str, list[str]] = {}
        for cid, grp in self.pre_df.groupby("creator_id"):
            counts: dict[str, int] = {}
            for lst in grp["_topics"]:
                for t in lst:
                    counts[t] = counts.get(t, 0) + 1
            top = [k for k, v in sorted(counts.items(), key=lambda kv: kv[1], reverse=True) if v >= 1][:3]
            self.creator_topics[str(cid)] = top

    def score_creator(self, creator_id: str, primary_category: str, goal_topics: list[str] | None = None) -> dict[str, Any]:
        cat_sig = self.category_signals.get(primary_category)
        c_topics = self.creator_topics.get(creator_id, [])
        relevant_topics = [t for t in c_topics if t in self.topic_signals]
        if goal_topics:
            matching_goal = [t for t in relevant_topics if t in goal_topics]
            if matching_goal:
                relevant_topics = matching_goal + [t for t in relevant_topics if t not in matching_goal]

        best_topic_sig = None
        if relevant_topics:
            best_topic_sig = max(
                (self.topic_signals[t] for t in relevant_topics[:2]),
                key=lambda s: abs(s.velocity_pct_4w),
            )

        # Blend category multiplier (60%) + strongest matching topic multiplier (40%)
        cat_mult = cat_sig.trend_multiplier if cat_sig else 1.0
        if best_topic_sig:
            blended_mult = 0.60 * cat_mult + 0.40 * best_topic_sig.trend_multiplier
            # Use stronger directional status when clear
            if best_topic_sig.status == "Rising" and (cat_sig is None or cat_sig.status != "Cooling"):
                status = "Rising"
                driver = f"{best_topic_sig.name.replace('_', ' ')} ({best_topic_sig.velocity_pct_4w:+.0f}% 4-wk)"
                vel = best_topic_sig.velocity_pct_4w
            elif cat_sig and cat_sig.status == "Rising":
                status = "Rising"
                driver = f"{cat_sig.name} ({cat_sig.velocity_pct_4w:+.0f}% 4-wk)"
                vel = cat_sig.velocity_pct_4w
            elif cat_sig and cat_sig.status in ("Cooling", "Peaking"):
                status = cat_sig.status
                driver = f"{cat_sig.name} ({cat_sig.velocity_pct_4w:+.0f}% 4-wk)"
                vel = cat_sig.velocity_pct_4w
            elif best_topic_sig.status in ("Cooling", "Peaking"):
                status = best_topic_sig.status
                driver = f"{best_topic_sig.name.replace('_', ' ')} ({best_topic_sig.velocity_pct_4w:+.0f}% 4-wk)"
                vel = best_topic_sig.velocity_pct_4w
            else:
                status = "Stable"
                driver = f"{primary_category} ({vel_fmt(cat_sig)})"
                vel = cat_sig.velocity_pct_4w if cat_sig else 0.0
        else:
            blended_mult = cat_mult
            status = cat_sig.status if cat_sig else "Stable"
            driver = f"{primary_category} ({vel_fmt(cat_sig)})"
            vel = cat_sig.velocity_pct_4w if cat_sig else 0.0

        return {
            "status": status,
            "trend_multiplier": round(float(np.clip(blended_mult, 0.82, 1.22)), 3),
            "velocity_pct_4w": round(float(vel), 1),
            "driver": driver,
            "creator_topics": c_topics,
            "category_signal": cat_sig.to_dict() if cat_sig else None,
            "topic_signal": best_topic_sig.to_dict() if best_topic_sig else None,
        }

    def overview(self) -> dict[str, Any]:
        return {
            "categories": [s.to_dict() for s in sorted(self.category_signals.values(), key=lambda x: x.velocity_pct_4w, reverse=True)],
            "topics": [s.to_dict() for s in sorted(self.topic_signals.values(), key=lambda x: x.velocity_pct_4w, reverse=True)],
        }


def vel_fmt(sig: TrendSignal | None) -> str:
    if sig is None:
        return "steady"
    return f"{sig.velocity_pct_4w:+.0f}% 4-wk"
