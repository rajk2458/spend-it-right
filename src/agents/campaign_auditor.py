"""Agent 3: Campaign Auditor — checks trust signals (non-accusatory) & brand fit.

Runs strictly on pre-T_today history:
1. Robust category-peer z-scores (like/view, comment/view) via median & MAD.
2. IsolationForest on creator-level engagement & variance patterns.
3. Incomplete/sparse data flags (disabled comments/ratings, <8 historical posts, spikes).
4. Brand-fit similarity (TF-IDF cosine + category/topic affinity) against the manager's goal.

Follows PDF guidance: "Suspicious numbers are something to check, not an accusation."
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Simple synonym expansion so short plain-English briefs match real Indian YouTube titles/tags
BRIEF_EXPANSIONS: dict[str, list[str]] = {
    "sunscreen": ["skin", "skincare", "beauty", "makeup", "glow", "routine", "cream", "face", "summer", "hair", "grooming", "howto", "style", "fashion", "college", "student", "review", "tips"],
    "skincare": ["skin", "beauty", "serum", "makeup", "glow", "routine", "acne", "cream", "face", "review", "tips", "howto", "style"],
    "college": ["student", "campus", "hostel", "exam", "youth", "comedy", "vlog", "study", "career", "friends", "lifestyle", "fashion", "budget", "tech"],
    "student": ["college", "campus", "exam", "study", "youth", "career", "budget", "comedy", "vlog", "education", "tips"],
    "phone": ["mobile", "smartphone", "tech", "unboxing", "review", "gadget", "camera", "android", "iphone", "5g"],
    "laptop": ["tech", "pc", "coding", "student", "review", "unboxing", "gadget", "college"],
    "fitness": ["gym", "workout", "diet", "health", "yoga", "protein", "weight", "running", "exercise"],
    "food": ["recipe", "cooking", "street", "kitchen", "taste", "snack", "biryani", "eat"],
    "fashion": ["outfit", "haul", "style", "wear", "clothes", "shopping", "lookbook", "lifestyle", "beauty"],
}

CATEGORY_AFFINITY_MAP: dict[str, set[str]] = {
    "sunscreen": {"Howto & Style", "Entertainment", "People & Blogs", "Comedy", "Education"},
    "skincare": {"Howto & Style", "People & Blogs", "Entertainment"},
    "beauty": {"Howto & Style", "People & Blogs", "Entertainment"},
    "makeup": {"Howto & Style", "People & Blogs"},
    "college": {"Comedy", "Education", "Entertainment", "People & Blogs", "Howto & Style", "Science & Technology"},
    "student": {"Education", "Comedy", "Science & Technology", "People & Blogs", "Howto & Style"},
    "tech": {"Science & Technology", "Education", "Entertainment"},
    "phone": {"Science & Technology", "Entertainment"},
    "laptop": {"Science & Technology", "Education"},
    "gadget": {"Science & Technology"},
    "fitness": {"Sports", "Howto & Style", "Education", "People & Blogs"},
    "food": {"Howto & Style", "People & Blogs", "Entertainment"},
    "fashion": {"Howto & Style", "People & Blogs", "Entertainment"},
    "music": {"Music", "Entertainment"},
    "game": {"Gaming", "Entertainment"},
}


def _robust_z(val: float, med: float, mad: float) -> float:
    scale = max(mad * 1.4826, 1e-6)
    return float((val - med) / scale)


def _expand_query(brief: str) -> str:
    low = brief.lower()
    extra: list[str] = []
    for k, terms in BRIEF_EXPANSIONS.items():
        if k in low:
            extra.extend(terms)
    return (brief + " " + " ".join(extra)).strip()


class CampaignAuditor:
    def __init__(self, pre_df: pd.DataFrame) -> None:
        self.pre_df = pre_df.copy()
        self.creator_stats: dict[str, dict[str, Any]] = {}
        self._build_creator_trust_profiles()
        self._build_tfidf_index()

    def _build_creator_trust_profiles(self) -> None:
        df = self.pre_df
        rows = []
        for cid, grp in df.groupby("creator_id"):
            views = grp["views"].to_numpy(dtype=np.float64)
            eng = grp["raw_eng_rate"].to_numpy(dtype=np.float64)
            like_r = (grp["likes"] / np.maximum(grp["views"], 1.0)).to_numpy(dtype=np.float64)
            comm_r = (grp["comment_count"] / np.maximum(grp["views"], 1.0)).to_numpy(dtype=np.float64)
            med_v = float(np.median(views))
            max_spike = float(np.max(views) / max(med_v, 1.0))
            eng_cv = float(np.std(eng) / max(np.mean(eng), 1e-6)) if len(eng) >= 3 else 0.5
            views_cv = float(np.std(views) / max(np.mean(views), 1.0)) if len(views) >= 3 else 0.5
            c_dis = float(grp["comments_disabled"].mean())
            r_dis = float(grp["ratings_disabled"].mean())
            cat = str(grp["category_name"].mode().iloc[0])
            text_blob = " ".join(
                (grp["title"].fillna("").head(25) + " " + grp["tags"].fillna("").head(25).str.replace("|", " ", regex=False)).tolist()
            )
            rows.append({
                "creator_id": str(cid),
                "primary_category": cat,
                "post_count": int(len(grp)),
                "med_views": med_v,
                "med_eng_rate": float(np.median(eng)),
                "med_like_view_ratio": float(np.median(like_r)),
                "med_comment_view_ratio": float(np.median(comm_r)),
                "max_view_spike_x": max_spike,
                "eng_cv": eng_cv,
                "views_cv": views_cv,
                "comments_disabled_frac": c_dis,
                "ratings_disabled_frac": r_dis,
                "text_blob": f"{cat} {text_blob}",
            })

        sdf = pd.DataFrame(rows)
        # Category-peer medians & MADs for robust z-scores
        cat_meds = sdf.groupby("primary_category").agg(
            cat_like_med=("med_like_view_ratio", "median"),
            cat_like_mad=("med_like_view_ratio", lambda s: float(np.median(np.abs(s - s.median())))),
            cat_comm_med=("med_comment_view_ratio", "median"),
            cat_comm_mad=("med_comment_view_ratio", lambda s: float(np.median(np.abs(s - s.median())))),
        ).reset_index()
        sdf = sdf.merge(cat_meds, on="primary_category", how="left")

        # Unsupervised IsolationForest for unusual creator patterns
        iso_cols = [
            "med_eng_rate",
            "med_like_view_ratio",
            "med_comment_view_ratio",
            "eng_cv",
            "views_cv",
            "max_view_spike_x",
            "comments_disabled_frac",
            "ratings_disabled_frac",
        ]
        X_iso = sdf[iso_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
        iso = IsolationForest(n_estimators=200, contamination=0.10, random_state=42)
        sdf["iso_flag"] = iso.fit_predict(X_iso)  # -1 = unusual
        sdf["iso_score"] = iso.decision_function(X_iso)  # lower = more unusual

        for _, r in sdf.iterrows():
            z_like = _robust_z(r["med_like_view_ratio"], r["cat_like_med"], r["cat_like_mad"])
            z_comm = _robust_z(r["med_comment_view_ratio"], r["cat_comm_med"], r["cat_comm_mad"])

            checks: list[str] = []
            severity = 0
            if r["ratings_disabled_frac"] >= 0.30:
                checks.append(f"Ratings hidden on {r['ratings_disabled_frac']*100:.0f}% of past posts (verify audience quality)")
                severity += 2
            if r["comments_disabled_frac"] >= 0.30:
                checks.append(f"Comments disabled on {r['comments_disabled_frac']*100:.0f}% of past posts (harder to gauge sentiment)")
                severity += 1
            if abs(z_like) >= 2.8:
                direction = "above" if z_like > 0 else "below"
                checks.append(f"Like-to-view ratio is {abs(z_like):.1f}σ {direction} {r['primary_category']} peers — worth checking")
                severity += 2
            if abs(z_comm) >= 3.0:
                direction = "above" if z_comm > 0 else "below"
                checks.append(f"Comment-to-view ratio is {abs(z_comm):.1f}σ {direction} peers — worth checking")
                severity += 1
            if r["eng_cv"] < 0.12 and r["post_count"] >= 6:
                checks.append("Unusually flat engagement variance across posts (check for steady automated activity)")
                severity += 2
            if r["max_view_spike_x"] >= 7.0:
                checks.append(f"One-off spike hit {r['max_view_spike_x']:.1f}× usual views (median reach is safer than peak)")
                severity += 1
            if r["iso_flag"] == -1 and severity == 0:
                checks.append("Overall metric pattern looks unusual compared with similar creators — review analytics first")
                severity += 2

            sparse_flag = r["post_count"] < 8
            if sparse_flag:
                checks.append(f"Only {r['post_count']} prior posts in archive (lower reach confidence)")

            if severity >= 2 or (r["iso_flag"] == -1 and severity >= 1):
                status = "Needs Review"
                penalty = 0.72
            elif severity == 1:
                status = "Minor Check"
                penalty = 0.90
            else:
                status = "Verified"
                penalty = 1.00

            self.creator_stats[r["creator_id"]] = {
                "creator_id": r["creator_id"],
                "primary_category": r["primary_category"],
                "post_count": int(r["post_count"]),
                "med_eng_rate": round(float(r["med_eng_rate"]), 4),
                "like_z": round(z_like, 2),
                "comment_z": round(z_comm, 2),
                "iso_unusual": bool(r["iso_flag"] == -1),
                "iso_score": round(float(r["iso_score"]), 3),
                "sparse_history": bool(sparse_flag),
                "max_view_spike_x": round(float(r["max_view_spike_x"]), 1),
                "status": status,
                "audit_penalty": penalty,
                "checks": checks if checks else ["Metrics align normally with category peers."],
                "text_blob": r["text_blob"],
            }

    def _build_tfidf_index(self) -> None:
        self.creator_ids = sorted(self.creator_stats.keys())
        corpus = [self.creator_stats[cid]["text_blob"] for cid in self.creator_ids]
        self.vectorizer = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), stop_words="english")
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        self.cid_to_idx = {cid: i for i, cid in enumerate(self.creator_ids)}

    def audit_all(self, brief: str, avoid_terms: list[str] | None = None) -> dict[str, dict[str, Any]]:
        expanded = _expand_query(brief)
        q_vec = self.vectorizer.transform([expanded])
        sims = cosine_similarity(q_vec, self.tfidf_matrix).ravel()
        max_sim = float(np.max(sims)) if len(sims) else 1.0
        norm_sims = sims / max(max_sim, 0.12)

        # Determine category affinity from brief keywords
        low_brief = brief.lower()
        preferred_cats: set[str] = set()
        for kw, cats in CATEGORY_AFFINITY_MAP.items():
            if kw in low_brief:
                preferred_cats |= cats

        # Penalize News & Politics slightly for consumer lifestyle launches unless asked
        is_lifestyle = any(k in low_brief for k in ["sunscreen", "skincare", "beauty", "makeup", "fashion", "college", "student", "food", "fitness"])
        wants_news = any(k in low_brief for k in ["news", "politics", "election", "report"])

        avoid_pats = [re.compile(re.escape(t.strip()), re.IGNORECASE) for t in (avoid_terms or []) if t.strip()]

        results: dict[str, dict[str, Any]] = {}
        for cid, idx in self.cid_to_idx.items():
            base = self.creator_stats[cid]
            text_fit = float(np.clip(norm_sims[idx], 0.0, 1.0))
            cat = base["primary_category"]

            if preferred_cats:
                cat_fit = 0.85 if cat in preferred_cats else 0.25
            else:
                cat_fit = 0.65

            if is_lifestyle and not wants_news and cat == "News & Politics":
                cat_fit = 0.10

            fit_score = round(float(np.clip(0.55 * text_fit + 0.45 * cat_fit, 0.05, 1.0)), 3)

            avoid_hit = any(p.search(base["text_blob"]) for p in avoid_pats)
            checks = list(base["checks"])
            status = base["status"]
            penalty = base["audit_penalty"]

            if avoid_hit:
                fit_score = min(fit_score, 0.08)
                status = "Excluded (Avoid Term)"
                penalty = 0.0
                checks.insert(0, "Content matches a topic the manager asked to avoid.")

            results[cid] = {
                "creator_id": cid,
                "primary_category": cat,
                "status": status,
                "audit_penalty": penalty,
                "brand_fit_score": fit_score,
                "text_fit_score": round(text_fit, 3),
                "sparse_history": base["sparse_history"],
                "post_count": base["post_count"],
                "like_z": base["like_z"],
                "comment_z": base["comment_z"],
                "iso_unusual": base["iso_unusual"],
                "max_view_spike_x": base["max_view_spike_x"],
                "med_eng_rate": base["med_eng_rate"],
                "checks": checks,
            }
        return results
