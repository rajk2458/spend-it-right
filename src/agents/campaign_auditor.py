"""Agent 3: Campaign Auditor — checks trust signals (non-accusatory) & brand fit.

Runs strictly on pre-T_today history:
1. Robust category-peer z-scores (like/view, comment/view) via median & MAD.
2. IsolationForest on creator-level engagement & variance patterns.
3. Incomplete/sparse data flags (disabled comments/ratings, <8 historical posts, spikes).
4. Brand-fit similarity (TF-IDF cosine + category/topic affinity) against the manager's goal.

Follows PDF guidance: "Suspicious numbers are something to check, not an accusation."
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

COMMENT_AUDIT_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "comment_audit_2026.json"

# Broad synonym expansion (incl. Hinglish) so plain-English briefs match real Indian YouTube titles/tags
BRIEF_EXPANSIONS: dict[str, list[str]] = {
    "sunscreen": ["skin", "skincare", "beauty", "makeup", "glow", "routine", "cream", "face", "summer", "hair", "grooming", "howto", "style", "fashion", "college", "student", "spf", "uv", "tan", "derma", "chehra", "garmi", "sunburn", "moisturizer", "acne", "oily"],
    "skincare": ["skin", "beauty", "serum", "makeup", "glow", "routine", "acne", "cream", "face", "spf", "howto", "style", "grooming", "derma", "cleanser", "moisturizer"],
    "serum": ["skin", "skincare", "beauty", "acne", "glow", "routine", "derma", "vitamin c", "niacinamide", "face"],
    "moisturizer": ["skin", "skincare", "beauty", "cream", "dry skin", "routine", "face", "winter"],
    "hair": ["haircare", "shampoo", "oil", "hairfall", "dandruff", "grooming", "style", "beauty", "salon"],
    "shampoo": ["hair", "haircare", "hairfall", "dandruff", "grooming", "beauty", "scalp"],
    "perfume": ["fragrance", "deo", "deodorant", "grooming", "fashion", "style", "attar", "body spray", "college"],
    "deodorant": ["perfume", "fragrance", "grooming", "sweat", "summer", "college", "fashion"],
    "college": ["student", "campus", "hostel", "exam", "youth", "study", "career", "fashion", "budget", "style", "lifestyle", "sasta", "freshers"],
    "student": ["college", "campus", "exam", "study", "youth", "career", "budget", "education", "lifestyle"],
    "phone": ["mobile", "smartphone", "tech", "unboxing", "review", "gadget", "camera", "android", "iphone", "5g", "snapdragon", "battery"],
    "smartphone": ["phone", "mobile", "tech", "unboxing", "review", "gadget", "camera", "android", "5g", "battery"],
    "earbud": ["tws", "audio", "headphone", "neckband", "anc", "bluetooth", "tech", "review", "unboxing", "gadget"],
    "headphone": ["earbud", "tws", "audio", "bluetooth", "tech", "review", "unboxing", "gaming"],
    "watch": ["smartwatch", "fashion", "style", "tech", "review", "unboxing", "fitness", "accessories"],
    "laptop": ["tech", "pc", "coding", "student", "review", "unboxing", "gadget", "college", "work"],
    "tablet": ["ipad", "tech", "student", "notes", "review", "unboxing", "gadget"],
    "camera": ["photography", "vlog", "tech", "review", "video", "lens", "creator"],
    "fitness": ["gym", "workout", "diet", "health", "yoga", "protein", "weight", "running", "exercise", "whey", "fat loss"],
    "protein": ["whey", "gym", "fitness", "workout", "diet", "muscle", "supplement", "healthy", "nutrition"],
    "whey": ["protein", "gym", "fitness", "workout", "muscle", "supplement", "nutrition"],
    "energy drink": ["drink", "beverage", "gym", "sports", "cricket", "festival", "music", "student", "gaming"],
    "coffee": ["cafe", "drink", "beverage", "morning", "recipe", "lifestyle", "hostel", "study"],
    "tea": ["chai", "drink", "beverage", "recipe", "morning", "healthy", "green tea"],
    "food": ["recipe", "cooking", "street", "kitchen", "taste", "snack", "biryani", "eat", "hostel", "khana"],
    "snack": ["food", "healthy", "chips", "makhana", "protein", "hostel", "taste", "review", "diet"],
    "fashion": ["outfit", "haul", "style", "wear", "clothes", "shopping", "lookbook", "lifestyle", "beauty", "meesho", "myntra"],
    "sneaker": ["shoe", "shoes", "footwear", "fashion", "outfit", "style", "haul", "running", "streetwear"],
    "shoe": ["sneaker", "footwear", "fashion", "outfit", "style", "running", "sports"],
    "kurti": ["fashion", "ethnic", "outfit", "haul", "meesho", "myntra", "saree", "style"],
    "saree": ["fashion", "ethnic", "wedding", "haul", "style", "draping", "outfit"],
    "bag": ["backpack", "luggage", "travel", "college", "fashion", "review", "unboxing"],
    "luggage": ["travel", "bag", "trip", "suitcase", "vlog", "review"],
    "sunglass": ["eyewear", "specs", "fashion", "style", "summer", "college", "accessories"],
    "course": ["education", "study", "exam", "learn", "coding", "career", "skill", "upsc", "jee", "neet"],
    "coding": ["programming", "developer", "laptop", "tech", "career", "placement", "course", "python", "web"],
    "exam": ["study", "upsc", "jee", "neet", "ssc", "student", "college", "preparation", "tips"],
    "fintech": ["finance", "money", "upi", "invest", "saving", "bank", "app", "credit", "student", "personal finance"],
    "app": ["mobile", "software", "tech", "android", "iphone", "review", "productivity", "saas"],
    "mattress": ["home", "sleep", "bedroom", "furniture", "review", "decor", "comfort"],
    "pet": ["dog", "cat", "puppy", "kitten", "vlog", "food", "care", "cute"],
    "baby": ["parenting", "mom", "diaper", "kid", "care", "family", "vlog"],
    "cricket": ["sports", "match", "ipl", "batting", "fitness", "jersey", "vlog"],
    "travel": ["trip", "vlog", "hotel", "flight", "tour", "explore", "india", "weekend"],
    "festival": ["concert", "music", "dance", "college", "fest", "party", "event", "youth"],
    "gaming": ["game", "esports", "bgmi", "pubg", "valorant", "stream", "pc", "phone"],
}

# Tiered category affinity: (core, adjacent, broad_overlap)
CATEGORY_AFFINITY_TIERS: dict[str, dict[str, float]] = {
    "sunscreen": {"Howto & Style": 1.00, "People & Blogs": 0.72, "Education": 0.50, "Comedy": 0.45, "Entertainment": 0.36},
    "skincare": {"Howto & Style": 1.00, "People & Blogs": 0.72, "Entertainment": 0.32, "Comedy": 0.30},
    "serum": {"Howto & Style": 1.00, "People & Blogs": 0.70, "Education": 0.40},
    "moisturizer": {"Howto & Style": 1.00, "People & Blogs": 0.70},
    "hair": {"Howto & Style": 1.00, "People & Blogs": 0.72},
    "shampoo": {"Howto & Style": 1.00, "People & Blogs": 0.70},
    "beauty": {"Howto & Style": 1.00, "People & Blogs": 0.74, "Entertainment": 0.30},
    "makeup": {"Howto & Style": 1.00, "People & Blogs": 0.68},
    "perfume": {"Howto & Style": 1.00, "People & Blogs": 0.72, "Entertainment": 0.38},
    "deodorant": {"Howto & Style": 0.95, "People & Blogs": 0.72, "Sports": 0.55},
    "fashion": {"Howto & Style": 1.00, "People & Blogs": 0.72, "Entertainment": 0.40},
    "sneaker": {"Howto & Style": 0.95, "People & Blogs": 0.72, "Sports": 0.68},
    "shoe": {"Howto & Style": 0.92, "Sports": 0.78, "People & Blogs": 0.68},
    "kurti": {"Howto & Style": 1.00, "People & Blogs": 0.75},
    "saree": {"Howto & Style": 1.00, "People & Blogs": 0.75, "Entertainment": 0.38},
    "bag": {"Howto & Style": 0.90, "People & Blogs": 0.72, "Science & Technology": 0.50},
    "luggage": {"People & Blogs": 0.95, "Howto & Style": 0.78, "Entertainment": 0.42},
    "sunglass": {"Howto & Style": 0.98, "People & Blogs": 0.70},
    "college": {"Comedy": 0.65, "Education": 0.65, "Howto & Style": 0.68, "People & Blogs": 0.65, "Science & Technology": 0.55, "Entertainment": 0.45},
    "student": {"Education": 0.85, "Howto & Style": 0.62, "Comedy": 0.58, "Science & Technology": 0.58, "People & Blogs": 0.58, "Entertainment": 0.40},
    "tech": {"Science & Technology": 1.00, "Education": 0.68, "Entertainment": 0.35},
    "phone": {"Science & Technology": 1.00, "Education": 0.55, "Entertainment": 0.35},
    "smartphone": {"Science & Technology": 1.00, "Education": 0.55, "Entertainment": 0.35},
    "earbud": {"Science & Technology": 1.00, "Gaming": 0.60, "Music": 0.55},
    "headphone": {"Science & Technology": 1.00, "Gaming": 0.65, "Music": 0.55},
    "watch": {"Science & Technology": 0.92, "Howto & Style": 0.85, "People & Blogs": 0.65},
    "laptop": {"Science & Technology": 1.00, "Education": 0.70},
    "tablet": {"Science & Technology": 1.00, "Education": 0.75},
    "camera": {"Science & Technology": 1.00, "People & Blogs": 0.70},
    "gadget": {"Science & Technology": 1.00},
    "app": {"Science & Technology": 0.95, "Education": 0.72, "People & Blogs": 0.55},
    "fintech": {"Education": 0.95, "Science & Technology": 0.82, "People & Blogs": 0.58},
    "saas": {"Science & Technology": 0.95, "Education": 0.82},
    "coding": {"Education": 1.00, "Science & Technology": 0.95},
    "course": {"Education": 1.00, "Science & Technology": 0.65, "People & Blogs": 0.50},
    "exam": {"Education": 1.00, "People & Blogs": 0.50},
    "fitness": {"Sports": 0.95, "Howto & Style": 0.85, "People & Blogs": 0.65, "Education": 0.58},
    "protein": {"Sports": 0.95, "Howto & Style": 0.88, "People & Blogs": 0.62, "Education": 0.55},
    "whey": {"Sports": 0.95, "Howto & Style": 0.85, "People & Blogs": 0.60},
    "energy drink": {"Sports": 0.92, "Entertainment": 0.78, "Music": 0.72, "Gaming": 0.68, "Comedy": 0.60},
    "coffee": {"Howto & Style": 0.90, "People & Blogs": 0.82, "Entertainment": 0.45},
    "tea": {"Howto & Style": 0.90, "People & Blogs": 0.78},
    "food": {"Howto & Style": 0.95, "People & Blogs": 0.75, "Entertainment": 0.42},
    "snack": {"Howto & Style": 0.92, "People & Blogs": 0.75, "Sports": 0.65, "Entertainment": 0.40},
    "mattress": {"Howto & Style": 0.92, "People & Blogs": 0.78, "Science & Technology": 0.52},
    "pet": {"People & Blogs": 0.95, "Entertainment": 0.68, "Howto & Style": 0.62},
    "baby": {"People & Blogs": 0.95, "Howto & Style": 0.82, "Education": 0.52},
    "cricket": {"Sports": 1.00, "Entertainment": 0.62, "Comedy": 0.52, "People & Blogs": 0.55},
    "travel": {"People & Blogs": 1.00, "Entertainment": 0.65, "Howto & Style": 0.55},
    "festival": {"Music": 0.95, "Entertainment": 0.90, "Comedy": 0.62, "People & Blogs": 0.62},
    "music": {"Music": 1.00, "Entertainment": 0.50},
    "game": {"Gaming": 1.00, "Science & Technology": 0.48, "Entertainment": 0.42},
    "gaming": {"Gaming": 1.00, "Science & Technology": 0.52, "Entertainment": 0.42},
}

# Product-intent briefs get stronger weight on the primary product category
PRODUCT_KEYWORDS = set(CATEGORY_AFFINITY_TIERS.keys()) - {"college", "student"}

# Regex rules for automatic inferred brand-safety / off-topic exclusions
INFERRED_AVOID_RULES: list[tuple[str, str, str, list[str]]] = [
    ("betting/gambling", r"\b(1xbet|betting|gambl|teen patti|rummy|dream11|satta|casino|aviator game)\b", "Brand-safety: wagering/gambling promotions", ["all"]),
    ("scam/spam promos", r"\b(telegram.*earn|guaranteed profit|double money|instant loan scam|free giveaway link)\b", "Brand-safety: high-risk spam or scam claims", ["all"]),
    ("TV serial clips", r"\b(full episode|serial|promo episode|today episode|highlights episode)\b", "Off-topic: episodic TV clip reposts", ["all"]),
    ("bleach/fairness claims", r"\b(skin whitening|permanent fair|instant gore|bleach face|fairness cream)\b", "Compliance: misleading fairness/bleach claims", ["sunscreen", "skincare", "serum", "moisturizer", "beauty", "makeup"]),
    ("steroids/crash diet", r"\b(steroid|sarms|weight loss in 3 days|fat burner pill|extreme fasting)\b", "Health safety: unverified steroid/crash-diet claims", ["fitness", "protein", "whey", "snack", "food", "energy drink"]),
    ("piracy/mod APK", r"\b(mod apk|cracked|free premium apk|pirated|torrent)\b", "Legal safety: piracy/mod APK content", ["phone", "smartphone", "laptop", "tablet", "app", "fintech", "saas", "coding", "gaming", "game"]),
    ("crypto pump/scams", r"\b(crypto pump|100x coin|binance signal|trading bot profit)\b", "Financial safety: speculative crypto signals", ["fintech", "app", "saas", "student", "college", "course", "exam"]),
    ("adult/explicit", r"\b(18\+|nsfw|onlyfans|adult comedy|bold scene)\b", "Audience safety: mature/explicit content", ["student", "college", "exam", "course", "baby", "pet"]),
]


def infer_avoid_terms(brief: str) -> list[dict[str, str]]:
    """Automatically infer brand-safety & compliance exclusions from the plain-English brief."""
    low = (brief or "").lower()
    inferred: list[dict[str, str]] = []
    for label, pattern, reason, scopes in INFERRED_AVOID_RULES:
        if "all" in scopes or any(kw in low for kw in scopes):
            inferred.append({"term": label, "pattern": pattern, "reason": reason})
    return inferred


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
        self.has_format = "is_short" in pre_df.columns
        self.creator_stats: dict[str, dict[str, Any]] = {}
        self.comment_benchmarks: dict[str, dict[str, Any]] = {}
        if COMMENT_AUDIT_PATH.exists():
            try:
                raw_ca = json.loads(COMMENT_AUDIT_PATH.read_text(encoding="utf-8"))
                self.comment_benchmarks = {
                    k: v for k, v in raw_ca.get("by_category", {}).items() if v.get("videos_sampled", 0) >= 10
                }
            except Exception:
                self.comment_benchmarks = {}
        self._build_creator_trust_profiles()
        self._build_tfidf_index()

    def category_comment_context(self, category_name: str) -> dict[str, Any] | None:
        """Independent category-level comment benchmark (never attributed to a specific C-XXXX creator)."""
        return self.comment_benchmarks.get(category_name)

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
            ep_frac = float(grp["is_episode_or_part"].mean()) if "is_episode_or_part" in grp.columns else 0.0
            tr_frac = float(grp["is_trailer_or_official"].mean()) if "is_trailer_or_official" in grp.columns else 0.0
            dom_fmt = "short" if (self.has_format and float(grp["is_short"].mean()) >= 0.5) else "long"
            cat = str(grp["category_name"].mode().iloc[0])
            text_blob = " ".join(
                (grp["title"].fillna("").head(30) + " " + grp["tags"].fillna("").head(30).str.replace("|", " ", regex=False)).tolist()
            )
            rows.append({
                "creator_id": str(cid),
                "primary_category": cat,
                "primary_format_key": dom_fmt,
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
                "episode_frac": ep_frac,
                "trailer_frac": tr_frac,
                "text_blob": f"{cat} {text_blob}",
            })

        sdf = pd.DataFrame(rows)
        # Same-format peer medians & MADs (Shorts vs Shorts, Long-form vs Long-form) when subgroup >= 8
        cat_meds = sdf.groupby("primary_category").agg(
            cat_like_med=("med_like_view_ratio", "median"),
            cat_like_mad=("med_like_view_ratio", lambda s: float(np.median(np.abs(s - s.median())))),
            cat_comm_med=("med_comment_view_ratio", "median"),
            cat_comm_mad=("med_comment_view_ratio", lambda s: float(np.median(np.abs(s - s.median())))),
        ).reset_index()
        sdf = sdf.merge(cat_meds, on="primary_category", how="left")

        if self.has_format:
            fmt_meds = sdf.groupby(["primary_category", "primary_format_key"]).agg(
                fmt_n=("creator_id", "count"),
                fmt_like_med=("med_like_view_ratio", "median"),
                fmt_like_mad=("med_like_view_ratio", lambda s: float(np.median(np.abs(s - s.median())))),
                fmt_comm_med=("med_comment_view_ratio", "median"),
                fmt_comm_mad=("med_comment_view_ratio", lambda s: float(np.median(np.abs(s - s.median())))),
            ).reset_index()
            sdf = sdf.merge(fmt_meds, on=["primary_category", "primary_format_key"], how="left")
            use_fmt = sdf["fmt_n"] >= 8
            for col_c, col_f in [
                ("cat_like_med", "fmt_like_med"),
                ("cat_like_mad", "fmt_like_mad"),
                ("cat_comm_med", "fmt_comm_med"),
                ("cat_comm_mad", "fmt_comm_mad"),
            ]:
                sdf[col_c] = np.where(use_fmt, sdf[col_f], sdf[col_c])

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
            peer_label = (
                f"{r['primary_category']} ({'Shorts' if r['primary_format_key'] == 'short' else 'Long-form'}) peers"
                if self.has_format
                else f"{r['primary_category']} peers"
            )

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
                checks.append(f"Like-to-view ratio is {abs(z_like):.1f}σ {direction} {peer_label} — worth checking")
                severity += 2
            if abs(z_comm) >= 3.0:
                direction = "above" if z_comm > 0 else "below"
                checks.append(f"Comment-to-view ratio is {abs(z_comm):.1f}σ {direction} {peer_label} — worth checking")
                severity += 1
            if r["eng_cv"] < 0.12 and r["post_count"] >= 6:
                checks.append("Unusually flat engagement variance across posts (check for steady automated activity)")
                severity += 2
            spike_thresh = 25.0 if r["post_count"] >= 25 else 7.0
            if r["max_view_spike_x"] >= spike_thresh:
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
                "episode_frac": round(float(r["episode_frac"]), 3),
                "trailer_frac": round(float(r["trailer_frac"]), 3),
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

        # Tiered category affinity: product keywords take higher priority than audience keywords
        low_brief = brief.lower()
        matched_tiers: list[tuple[bool, dict[str, float]]] = []
        for kw, tiers in CATEGORY_AFFINITY_TIERS.items():
            if kw in low_brief:
                matched_tiers.append((kw in PRODUCT_KEYWORDS, tiers))

        # Penalize News & Politics and episodic TV/trailer upload channels for consumer product briefs
        is_lifestyle = any(k in low_brief for k in ["sunscreen", "skincare", "beauty", "makeup", "fashion", "college", "student", "food", "fitness"])
        wants_news = any(k in low_brief for k in ["news", "politics", "election", "report"])
        is_product_brief = any(k in low_brief for k in PRODUCT_KEYWORDS)

        avoid_pats = [re.compile(re.escape(t.strip()), re.IGNORECASE) for t in (avoid_terms or []) if t.strip()]
        inferred_rules = infer_avoid_terms(brief)
        inferred_pats = [(rule["term"], re.compile(rule["pattern"], re.IGNORECASE), rule["reason"]) for rule in inferred_rules]

        results: dict[str, dict[str, Any]] = {}
        for cid, idx in self.cid_to_idx.items():
            base = self.creator_stats[cid]
            text_fit = float(np.clip(norm_sims[idx], 0.0, 1.0))
            cat = base["primary_category"]

            if matched_tiers:
                num = 0.0
                den = 0.0
                for is_prod, tiers in matched_tiers:
                    w = 2.0 if is_prod else 0.75
                    num += w * tiers.get(cat, 0.18)
                    den += w
                cat_fit = num / max(den, 1e-6)
            else:
                cat_fit = 0.65

            if is_lifestyle and not wants_news and cat == "News & Politics":
                cat_fit = 0.08

            if cat_fit >= 0.78:
                cat_tier = "Core"
            elif cat_fit >= 0.56:
                cat_tier = "Adjacent"
            elif cat_fit >= 0.35:
                cat_tier = "Broad"
            else:
                cat_tier = "Off-target"

            # TV serial / webisode / official trailer channels rarely fit authentic product integrations
            format_mult = 1.0
            checks = list(base["checks"])
            ep_frac = base["episode_frac"]
            tr_frac = base["trailer_frac"]
            if is_product_brief and (ep_frac >= 0.40 or tr_frac >= 0.45):
                format_mult = 0.42
                if ep_frac >= 0.40:
                    checks.append(f"Episodic/TV-serial upload channel ({ep_frac*100:.0f}% episode titles) — lower creator-integration fit")
                else:
                    checks.append(f"Official trailer/clip channel ({tr_frac*100:.0f}% trailer titles) — lower creator-integration fit")

            fit_score = round(float(np.clip((0.40 * text_fit + 0.60 * cat_fit) * format_mult, 0.05, 1.0)), 3)

            avoid_hit = any(p.search(base["text_blob"]) for p in avoid_pats)
            inferred_hits = [term for term, pat, _ in inferred_pats if pat.search(base["text_blob"])]
            status = base["status"]
            penalty = base["audit_penalty"]

            if avoid_hit:
                fit_score = min(fit_score, 0.08)
                status = "Excluded (Avoid Term)"
                penalty = 0.0
                checks.insert(0, "Content matches a topic the manager asked to avoid.")
            elif inferred_hits:
                fit_score = round(max(0.08, fit_score * 0.45), 3)
                penalty = min(penalty, 0.55)
                if status == "Verified":
                    status = "Needs Review"
                checks.insert(0, f"Auto-avoided signal ({', '.join(inferred_hits[:2])}) inferred from brief.")

            results[cid] = {
                "creator_id": cid,
                "primary_category": cat,
                "status": status,
                "audit_penalty": penalty,
                "brand_fit_score": fit_score,
                "category_fit_tier": cat_tier,
                "text_fit_score": round(text_fit, 3),
                "episode_frac": ep_frac,
                "trailer_frac": tr_frac,
                "sparse_history": base["sparse_history"],
                "post_count": base["post_count"],
                "like_z": base["like_z"],
                "comment_z": base["comment_z"],
                "iso_unusual": base["iso_unusual"],
                "max_view_spike_x": base["max_view_spike_x"],
                "med_eng_rate": base["med_eng_rate"],
                "comment_benchmark": self.category_comment_context(cat),
                "checks": checks,
            }
        return results
