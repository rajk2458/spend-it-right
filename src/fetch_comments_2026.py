"""Fetch & analyze anonymized 2025-2026 public Indian YouTube comments via official API v3.

Privacy & Integrity Guarantees:
  - Raw authorDisplayName, authorChannelId, authorChannelUrl, commentId, videoId, and channelId
    are discarded in memory and NEVER written to disk.
  - URLs, emails, @handles, and phone numbers are scrubbed before NLP scoring.
  - Sampled INDEPENDENTLY across 8 Indian campaign niches (because raw videoIds from
    posts_clean_2026.parquet were permanently discarded for privacy). Never misattributed
    to individual C-XXXX IDs — used strictly as real category-level Indian comment benchmarks
    for Campaign Auditor (spam entropy, generic-bot ratio, Hinglish sentiment, purchase intent).

Outputs:
  - data/processed/comments_summary_2026.parquet  (per anonymized video CV-XXXX, zero raw text/PII)
  - artifacts/comment_audit_2026.json             (category benchmarks + sample honest metrics)
  - artifacts/plot_comments_2026.png              (light-balanced 2-panel visualization)
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_PARQUET = ROOT / "data" / "processed" / "comments_summary_2026.parquet"
OUT_AUDIT = ROOT / "artifacts" / "comment_audit_2026.json"
OUT_PLOT = ROOT / "artifacts" / "plot_comments_2026.png"
CATS_FILE = ROOT / "data" / "processed" / "categories_in_2026.json"

API_BASE = "https://www.googleapis.com/youtube/v3"

# 20 Indian D2C/campaign search queries across niches matching Spend It Right
QUERIES: list[tuple[str, str]] = [
    ("skincare", "sunscreen review India"),
    ("skincare", "Indian skincare routine Hindi"),
    ("beauty", "makeup tutorial India"),
    ("beauty", "hair care routine India"),
    ("college", "college vlog India"),
    ("college", "hostel life India"),
    ("tech", "best 5G smartphone under 20000 India"),
    ("tech", "tech unboxing review Hindi"),
    ("fitness", "protein powder review India"),
    ("fitness", "gym diet workout Hindi"),
    ("food", "street food vlog India"),
    ("food", "easy Indian recipe shorts"),
    ("fashion", "budget mens fashion India"),
    ("fashion", "college outfit ideas India"),
    ("comedy", "Indian comedy sketch college"),
    ("comedy", "desi comedy vlog"),
    ("education", "study tips students India"),
    ("gaming", "BGMI gaming India"),
    ("music", "latest Hindi song 2026"),
    ("sports", "cricket highlights India"),
]

MAX_VIDEOS = 260
MAX_COMMENTS_PER_VIDEO = 30
TARGET_MIN_COMMENTS = 5  # skip videos with tiny/disabled comment threads

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
HANDLE_RE = re.compile(r"@[A-Za-z0-9_.-]{2,}")
PHONE_RE = re.compile(r"\b(?:\+91[-\s]?)?[6-9]\d{9}\b")
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
ALPHA_WORD_RE = re.compile(r"[a-zA-Z\u0900-\u097F]+")
EMOJI_OR_PUNCT_RE = re.compile(r"^[\W_0-9]+$", re.UNICODE)

# Transparent, auditable Hindi/Hinglish/English lexicons (zero black-box guessing)
PROMO_SPAM_TERMS = (
    "[url]", "[email]", "telegram", "whatsapp", "sub4sub", "sub 4 sub",
    "subscribe my", "check my channel", "visit my channel", "support my channel",
    "earn money", "free money", "crypto", "forex", "dm me", "inbox me",
    "promo code", "click link", "pinned comment", "watch my video", "follow me",
    "giveaway", "free gift", "binary trading", "investment plan",
)

GENERIC_PRAISE_EXACT = {
    "nice", "nice video", "good", "good video", "great", "great video", "awesome",
    "super", "superb", "best", "best video", "first", "1st", "first comment",
    "op", "osm", "mast", "amazing", "wow", "love", "loved it", "love you",
    "beautiful", "cute", "nice bro", "good job", "nyc", "noice", "cool", "fire",
    "lit", "zabardast", "bahut acha", "bahut accha", "ek number", "legend",
    "fantastic", "brilliant", "informative", "helpful", "thanks", "thank you",
    "thank you so much", "thanks bro", "nice one", "keep it up", "respect",
}

HINGLISH_MARKERS = {
    "bhai", "yaar", "accha", "acha", "bahut", "bohot", "nahi", "nhi", "kya",
    "hai", "hain", "mein", "mera", "meri", "mere", "karo", "kr", "karna",
    "badiya", "badhiya", "bekar", "bakwas", "sasta", "mehnga", "paise", "paisa",
    "kitna", "kitne", "kaisa", "kaisi", "lagta", "lagega", "mast", "ekdum",
    "zaroor", "bilkul", "shukriya", "dhanyawad", "bro", "dost", "aap", "tum",
    "hota", "hoga", "gaya", "gayi", "dekha", "dekh", "lelo", "lena", "mat",
    "pehle", "wala", "wali", "wale", "toh", "aur", "liye", "wala", "samajh",
}

POS_WORDS = {
    # English
    "good", "great", "best", "love", "loved", "amazing", "awesome", "helpful",
    "informative", "useful", "worth", "recommend", "works", "worked", "clean",
    "nice", "super", "superb", "perfect", "excellent", "genuine", "honest",
    "effective", "smooth", "lightweight", "affordable", "trusted", "favorite",
    "favourite", "brilliant", "fantastic", "clear", "detailed", "true", "legit",
    # Hinglish
    "accha", "acha", "achha", "badhiya", "badiya", "mast", "zabardast",
    "jhakkas", "shaandar", "shandar", "sahi", "kamaal", "kamal", "pyara",
    "vasool", "bharosa", "pasand", "gazab", "awesome", "op", "osm",
    # Devanagari Hindi
    "अच्छा", "बढ़िया", "मस्त", "जबरदस्त", "सही", "पसंद", "शानदार", "उपयोगी", "धन्यवाद",
}

NEG_WORDS = {
    # English
    "bad", "worst", "fake", "scam", "waste", "useless", "awful", "horrible",
    "terrible", "sponsored", "paid", "ad", "overpriced", "expensive", "disappointed",
    "disappointing", "clickbait", "lie", "lying", "fraud", "copy", "boring",
    "cringe", "hate", "breakout", "pimples", "pimple", "allergy", "sticky",
    "greasy", "irritating", "burn", "burning", "whitecast", "sideeffect",
    "rubbish", "trash", "pathetic", "misleading", "wrong", "never",
    # Hinglish
    "bekar", "bekaar", "bakwas", "bakwaas", "ganda", "gandi", "ghatiya",
    "jhoot", "jhooth", "loot", "mehnga", "mehenga", "nuksan", "problem",
    "fayda nahi", "faltu", "beizzati", "nakli", "thug", "barbad", "waste",
    # Devanagari Hindi
    "बेकार", "बकवास", "घटिया", "फेक", "नकली", "धोखा", "महंगा", "बुरा", "गलत",
}

PURCHASE_INTENT_WORDS = {
    "link", "buy", "bought", "order", "ordered", "purchase", "price", "cost",
    "amazon", "flipkart", "nykaa", "meesho", "myntra", "discount", "coupon",
    "code", "available", "where to buy", "worth it", "should i buy", "review",
    "recommend", "alternative", "budget", "under", "spf", "shade", "size",
    "delivery", "stock", "kitne", "kitna", "kaha se", "kahan se", "lelo",
    "lena chahiye", "rupees", "rs", "inr", "mrp", "offer", "deal", "sale",
}

# Product-safety / skepticism tokens useful to brand managers
SKEPTIC_WORDS = {
    "paid promo", "paid promotion", "sponsored", "white cast", "whitecast",
    "pimple", "pimples", "breakout", "acne", "oily", "greasy", "sticky",
    "side effect", "allergy", "rash", "hairfall", "hair fall", "fake", "scam",
    "fraud", "not genuine", "clickbait", "overpriced", "copy", "duplicate",
}


class YTClient:
    def __init__(self, api_key: str) -> None:
        self.quota_used = 0
        self.client = httpx.Client(timeout=25.0, headers={"X-Goog-Api-Key": api_key})

    def get(self, endpoint: str, params: dict[str, Any], cost: int = 1) -> tuple[int, dict[str, Any]]:
        url = f"{API_BASE}/{endpoint}"
        for attempt in range(3):
            r = self.client.get(url, params=params)
            self.quota_used += cost if attempt == 0 else 0
            if r.status_code == 200:
                return 200, r.json()
            if r.status_code in (403, 404) and endpoint == "commentThreads":
                return r.status_code, {}  # commentsDisabled or removed video
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            return r.status_code, {}
        return 503, {}


def _scrub(text: str) -> str:
    if not text:
        return ""
    s = URL_RE.sub(" [URL] ", text)
    s = EMAIL_RE.sub(" [EMAIL] ", s)
    s = HANDLE_RE.sub(" [HANDLE] ", s)
    s = PHONE_RE.sub(" [PHONE] ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _normalize_for_dup(text: str) -> str:
    s = re.sub(r"[^\w\s\u0900-\u097F]", "", text.lower())
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _shannon_entropy_norm(tokens: list[str]) -> float:
    """Normalized Shannon entropy in [0, 1]. Low = repetitive/bot-like, high = organic diversity."""
    if len(tokens) < 4:
        return 0.5
    counts = Counter(tokens)
    n = len(tokens)
    h = -sum((c / n) * math.log2(c / n) for c in counts.values())
    max_h = math.log2(max(len(counts), 2))
    # Combine diversity vs max entropy of token stream
    h_stream = math.log2(n)
    return float(max(0.0, min(1.0, h / max(h_stream, 1e-6))))


def _detect_lang(text: str, words_low: set[str]) -> str:
    if DEVANAGARI_RE.search(text):
        return "Hindi"
    if len(words_low & HINGLISH_MARKERS) >= 1:
        return "Hinglish"
    return "English"


def analyze_video_comments(raw_comments: list[str]) -> dict[str, Any]:
    n = len(raw_comments)
    scrubbed = [_scrub(c) for c in raw_comments if c and c.strip()]
    n = len(scrubbed)
    if n == 0:
        return {}

    norm_list = [_normalize_for_dup(c) for c in scrubbed]
    non_empty_norm = [x for x in norm_list if x]
    dup_count = max(0, len(non_empty_norm) - len(set(non_empty_norm)))
    dup_ratio = dup_count / max(n, 1)

    promo_hits = 0
    generic_hits = 0
    emoji_only_hits = 0
    pos_hits = 0
    neg_hits = 0
    neu_hits = 0
    intent_hits = 0
    skeptic_hits = 0
    lang_counts: Counter[str] = Counter()
    all_tokens: list[str] = []

    for c, cn in zip(scrubbed, norm_list):
        low = c.lower()
        words = [w.lower() for w in ALPHA_WORD_RE.findall(c)]
        words_set = set(words)
        all_tokens.extend(words)

        is_promo = any(t in low for t in PROMO_SPAM_TERMS)
        if is_promo:
            promo_hits += 1

        is_emoji_only = bool(EMOJI_OR_PUNCT_RE.match(c.strip())) or len(words) == 0
        if is_emoji_only:
            emoji_only_hits += 1

        is_generic = is_emoji_only or (cn in GENERIC_PRAISE_EXACT) or (len(words) <= 2 and len(cn) <= 14 and not is_promo)
        if is_generic:
            generic_hits += 1

        lang = _detect_lang(c, words_set)
        lang_counts[lang] += 1

        # Sentiment (simple transparent lexicon score)
        p_score = len(words_set & POS_WORDS)
        n_score = len(words_set & NEG_WORDS)
        if n_score > p_score:
            neg_hits += 1
        elif p_score > n_score:
            pos_hits += 1
        else:
            neu_hits += 1

        # D2C Purchase intent & brand-safety skepticism
        if any(w in low for w in PURCHASE_INTENT_WORDS):
            intent_hits += 1
        if any(w in low for w in SKEPTIC_WORDS):
            skeptic_hits += 1

    entropy_norm = _shannon_entropy_norm(all_tokens)
    promo_r = promo_hits / n
    generic_r = generic_hits / n
    emoji_r = emoji_only_hits / n

    # Transparent composite spam-risk signal [0, 100] (non-accusatory indicator)
    # Weights: promo links (40), duplicates (25), low entropy (20), generic/emoji filler (15)
    spam_risk = 100.0 * (
        0.40 * min(1.0, promo_r / 0.15)
        + 0.25 * min(1.0, dup_ratio / 0.25)
        + 0.20 * max(0.0, min(1.0, (0.88 - entropy_norm) / 0.38))
        + 0.15 * min(1.0, generic_r / 0.65)
    )
    spam_risk = round(float(max(0.0, min(100.0, spam_risk))), 1)

    return {
        "comments_analyzed": int(n),
        "duplicate_ratio": round(dup_ratio, 4),
        "promo_link_ratio": round(promo_r, 4),
        "generic_praise_ratio": round(generic_r, 4),
        "emoji_only_ratio": round(emoji_r, 4),
        "shannon_entropy_norm": round(entropy_norm, 4),
        "spam_risk_score": spam_risk,
        "pos_pct": round(100.0 * pos_hits / n, 1),
        "neu_pct": round(100.0 * neu_hits / n, 1),
        "neg_pct": round(100.0 * neg_hits / n, 1),
        "purchase_intent_pct": round(100.0 * intent_hits / n, 1),
        "skeptic_flag_pct": round(100.0 * skeptic_hits / n, 1),
        "lang_hindi_pct": round(100.0 * lang_counts["Hindi"] / n, 1),
        "lang_hinglish_pct": round(100.0 * lang_counts["Hinglish"] / n, 1),
        "lang_english_pct": round(100.0 * lang_counts["English"] / n, 1),
    }


def make_plot(cat_rows: list[dict[str, Any]], total_comments: int, total_videos: int) -> None:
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

    cdf = pd.DataFrame(cat_rows).sort_values("purchase_intent_pct", ascending=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=160)

    # Panel 1: D2C Purchase Intent vs Composite Spam-Risk Score by Category
    y = np.arange(len(cdf))
    h = 0.36
    short_cats = [c.replace("Science & Technology", "Sci & Tech").replace("People & Blogs", "People & Blogs").replace("Howto & Style", "Howto & Style") for c in cdf["category_name"]]
    ax1.barh(y + h / 2, cdf["purchase_intent_pct"], height=h, color="#0D9488", label="Purchase Intent (%)")
    ax1.barh(y - h / 2, cdf["spam_risk_score"], height=h, color="#D946EF", alpha=0.82, label="Spam-Risk Index (0–100)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(short_cats, fontsize=8.5)
    ax1.set_xlabel("Percentage / Index Score")
    ax1.set_title(f"Purchase Intent vs. Spam-Risk (n={total_comments:,} comments)", fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.45, color="#9FB2CA")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#B7C6DA", fontsize=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: Stacked Audience Language Mix (English / Hinglish / Hindi Devanagari)
    cdf2 = cdf.sort_values("lang_hinglish_pct", ascending=True)
    y2 = np.arange(len(cdf2))
    short_cats2 = [c.replace("Science & Technology", "Sci & Tech") for c in cdf2["category_name"]]
    e_vals = cdf2["lang_english_pct"].to_numpy()
    hg_vals = cdf2["lang_hinglish_pct"].to_numpy()
    hi_vals = cdf2["lang_hindi_pct"].to_numpy()
    ax2.barh(y2, e_vals, height=0.58, color="#64748B", label="English")
    ax2.barh(y2, hg_vals, left=e_vals, height=0.58, color="#7C3AED", label="Hinglish (Romanized)")
    ax2.barh(y2, hi_vals, left=e_vals + hg_vals, height=0.58, color="#F59E0B", label="Hindi (Devanagari)")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(short_cats2, fontsize=8.5)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Share of Public Comments (%)")
    ax2.set_title(f"Language Mix Across {total_videos} Indian Videos", fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.45, color="#9FB2CA")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#B7C6DA", fontsize=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.6)
    fig.subplots_adjust(bottom=0.22)
    OUT_PLOT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PLOT, bbox_inches="tight", facecolor="#DCE7F5")
    plt.close(fig)


def main() -> None:
    api_key = os.environ.get("YT_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("YT_API_KEY env var is missing.")

    yt = YTClient(api_key)
    cat_map = json.loads(CATS_FILE.read_text(encoding="utf-8")) if CATS_FILE.exists() else {}

    # 1. Discover diverse real Indian videos across 20 queries (~2,000 quota units)
    video_ids: list[str] = []
    seen_v: set[str] = set()
    video_niche: dict[str, str] = {}
    channel_seen: Counter[str] = Counter()

    for niche, query in QUERIES:
        status, data = yt.get(
            "search",
            {
                "part": "snippet",
                "q": query,
                "type": "video",
                "regionCode": "IN",
                "publishedAfter": "2025-01-01T00:00:00Z",
                "maxResults": 25,
                "order": "relevance",
            },
            cost=100,
        )
        if status != 200:
            print(f"  skip query '{query}' HTTP {status}", flush=True)
            continue
        added = 0
        for it in data.get("items", []):
            vid = it.get("id", {}).get("videoId")
            ch = it.get("snippet", {}).get("channelId")
            if not vid or vid in seen_v:
                continue
            # Cap at 2 videos per channel for wide creator diversity
            if ch and channel_seen[ch] >= 2:
                continue
            seen_v.add(vid)
            video_ids.append(vid)
            video_niche[vid] = niche
            if ch:
                channel_seen[ch] += 1
            added += 1
        print(f"  [{niche:9s}] '{query}' -> +{added} videos (total={len(video_ids)}, quota={yt.quota_used})", flush=True)

    # Also grab India mostPopular for broader non-niche baselines (only 1 unit!)
    st, pop = yt.get("videos", {"part": "snippet", "chart": "mostPopular", "regionCode": "IN", "maxResults": 50}, cost=1)
    if st == 200:
        for it in pop.get("items", []):
            vid = it.get("id")
            if vid and vid not in seen_v:
                seen_v.add(vid)
                video_ids.append(vid)
                video_niche[vid] = "popular"

    # 2. Batch-fetch official categoryId + commentCount (1 unit per 50 videos)
    vid_meta: dict[str, dict[str, Any]] = {}
    for i in range(0, len(video_ids), 50):
        batch = video_ids[i : i + 50]
        st, vdata = yt.get("videos", {"part": "snippet,statistics", "id": ",".join(batch)}, cost=1)
        if st != 200:
            continue
        for it in vdata.get("items", []):
            vid = it.get("id")
            sn = it.get("snippet", {})
            stats = it.get("statistics", {})
            cc = int(stats.get("commentCount", 0) or 0)
            if cc < TARGET_MIN_COMMENTS:
                continue
            cid = str(sn.get("categoryId", "22"))
            cname = cat_map.get(cid, "People & Blogs")
            vid_meta[vid] = {
                "category_id": cid,
                "category_name": cname,
                "niche": video_niche.get(vid, "popular"),
                "channel_hash": hash(sn.get("channelId", vid)),  # in-memory dedup only
                "video_comment_count": cc,
            }

    # Select up to MAX_VIDEOS balanced across categories
    by_cat: dict[str, list[str]] = {}
    for vid, m in vid_meta.items():
        by_cat.setdefault(m["category_name"], []).append(vid)
    selected_vids: list[str] = []
    idx = 0
    while len(selected_vids) < MAX_VIDEOS:
        progressed = False
        for cname in sorted(by_cat.keys()):
            lst = by_cat[cname]
            if idx < len(lst):
                selected_vids.append(lst[idx])
                progressed = True
                if len(selected_vids) >= MAX_VIDEOS:
                    break
        if not progressed:
            break
        idx += 1

    print(f"[2/3] Selected {len(selected_vids)} active videos with comments across {len(by_cat)} categories (quota={yt.quota_used})", flush=True)

    # 3. Fetch top-level public comments & discard ALL PII immediately in memory!
    rows: list[dict[str, Any]] = []
    disabled_or_skipped = 0
    unique_channels_used: set[int] = set()
    total_comments = 0

    for n_idx, vid in enumerate(selected_vids, start=1):
        st, cdata = yt.get(
            "commentThreads",
            {
                "part": "snippet",
                "videoId": vid,
                "maxResults": MAX_COMMENTS_PER_VIDEO,
                "order": "relevance",
                "textFormat": "plainText",
            },
            cost=1,
        )
        if st != 200:
            disabled_or_skipped += 1
            continue
        raw_texts: list[str] = []
        for item in cdata.get("items", []):
            txt = item.get("snippet", {}).get("topLevelComment", {}).get("snippet", {}).get("textDisplay", "")
            # NOTE: authorDisplayName, authorChannelId, authorChannelUrl, commentId intentionally NEVER read!
            if txt:
                raw_texts.append(txt)
        if len(raw_texts) < TARGET_MIN_COMMENTS:
            disabled_or_skipped += 1
            continue
        metrics = analyze_video_comments(raw_texts)
        if not metrics:
            continue
        meta = vid_meta[vid]
        unique_channels_used.add(meta["channel_hash"])
        total_comments += metrics["comments_analyzed"]
        rows.append({
            "anon_video_id": f"CV-{len(rows) + 1:04d}",
            "category_name": meta["category_name"],
            "niche": meta["niche"],
            **metrics,
        })
        if n_idx % 50 == 0:
            print(f"  processed {n_idx}/{len(selected_vids)} videos -> {len(rows)} kept, {total_comments:,} comments (quota={yt.quota_used})", flush=True)

    df = pd.DataFrame(rows)
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PARQUET, index=False)

    # Aggregate category benchmarks (keep categories with >= 5 videos)
    cat_benchmarks: dict[str, dict[str, Any]] = {}
    cat_rows_plot: list[dict[str, Any]] = []
    for cname, grp in df.groupby("category_name"):
        rec = {
            "category_name": str(cname),
            "videos_sampled": int(len(grp)),
            "comments_analyzed": int(grp["comments_analyzed"].sum()),
            "median_spam_risk_score": round(float(grp["spam_risk_score"].median()), 1),
            "spam_risk_score": round(float(grp["spam_risk_score"].mean()), 1),
            "promo_link_pct": round(float(grp["promo_link_ratio"].mean() * 100), 2),
            "duplicate_pct": round(float(grp["duplicate_ratio"].mean() * 100), 2),
            "generic_praise_pct": round(float(grp["generic_praise_ratio"].mean() * 100), 1),
            "shannon_entropy_norm": round(float(grp["shannon_entropy_norm"].mean()), 3),
            "pos_pct": round(float(grp["pos_pct"].mean()), 1),
            "neu_pct": round(float(grp["neu_pct"].mean()), 1),
            "neg_pct": round(float(grp["neg_pct"].mean()), 1),
            "purchase_intent_pct": round(float(grp["purchase_intent_pct"].mean()), 1),
            "skeptic_flag_pct": round(float(grp["skeptic_flag_pct"].mean()), 1),
            "lang_hindi_pct": round(float(grp["lang_hindi_pct"].mean()), 1),
            "lang_hinglish_pct": round(float(grp["lang_hinglish_pct"].mean()), 1),
            "lang_english_pct": round(float(grp["lang_english_pct"].mean()), 1),
        }
        cat_benchmarks[str(cname)] = rec
        if len(grp) >= 5:
            cat_rows_plot.append(rec)

    elevated = df[df["spam_risk_score"] >= 35.0]
    overall = {
        "total_comments_analyzed": int(total_comments),
        "total_videos_sampled": int(len(df)),
        "unique_channels_sampled": int(len(unique_channels_used)),
        "comments_disabled_or_skipped": int(disabled_or_skipped),
        "mean_spam_risk_score": round(float(df["spam_risk_score"].mean()), 1),
        "median_spam_risk_score": round(float(df["spam_risk_score"].median()), 1),
        "elevated_spam_video_pct": round(float(100.0 * len(elevated) / max(len(df), 1)), 1),
        "mean_promo_link_pct": round(float(df["promo_link_ratio"].mean() * 100), 2),
        "mean_duplicate_pct": round(float(df["duplicate_ratio"].mean() * 100), 2),
        "mean_generic_praise_pct": round(float(df["generic_praise_ratio"].mean() * 100), 1),
        "mean_shannon_entropy_norm": round(float(df["shannon_entropy_norm"].mean()), 3),
        "mean_pos_pct": round(float(df["pos_pct"].mean()), 1),
        "mean_neu_pct": round(float(df["neu_pct"].mean()), 1),
        "mean_neg_pct": round(float(df["neg_pct"].mean()), 1),
        "mean_purchase_intent_pct": round(float(df["purchase_intent_pct"].mean()), 1),
        "mean_skeptic_flag_pct": round(float(df["skeptic_flag_pct"].mean()), 1),
        "lang_mix_pct": {
            "English": round(float(df["lang_english_pct"].mean()), 1),
            "Hinglish": round(float(df["lang_hinglish_pct"].mean()), 1),
            "Hindi": round(float(df["lang_hindi_pct"].mean()), 1),
        },
    }

    audit = {
        "source": "YouTube Data API v3 commentThreads.list (public top-level comments, zero outreach)",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "quota_units_used": int(yt.quota_used),
        "linking_disclosure": (
            "Independent category-level benchmark sampled across 2025–2026 Indian D2C niches — "
            "NOT linked to individual C-XXXX creators because raw videoIds from posts_clean_2026.parquet "
            "were permanently discarded for privacy."
        ),
        "privacy_guarantees": {
            "raw_author_names_dropped": True,
            "raw_author_channel_ids_dropped": True,
            "raw_comment_ids_dropped": True,
            "raw_video_ids_dropped": True,
            "raw_channel_ids_dropped": True,
            "raw_comment_text_saved": False,
            "urls_emails_handles_phones_scrubbed_before_scoring": True,
        },
        "methodology": {
            "spam_risk_formula": "40% promo links/scams + 25% exact duplicate comments + 20% low Shannon token entropy + 15% generic/emoji filler (scaled 0–100)",
            "sentiment_method": "Transparent Hindi (Devanagari) + Romanized Hinglish + English lexicon (zero paid LLM cost, fully reproducible)",
        },
        "overall": overall,
        "by_category": dict(sorted(cat_benchmarks.items(), key=lambda kv: -kv[1]["comments_analyzed"])),
    }

    OUT_AUDIT.parent.mkdir(parents=True, exist_ok=True)
    OUT_AUDIT.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    make_plot(cat_rows_plot, total_comments, len(df))

    print(
        f"[3/3] DONE! {total_comments:,} comments across {len(df)} videos ({len(unique_channels_used)} channels), "
        f"quota={yt.quota_used}, parquet={OUT_PARQUET.stat().st_size/1024:.1f}KB, "
        f"audit={OUT_AUDIT.stat().st_size/1024:.1f}KB, plot={OUT_PLOT.stat().st_size/1024:.1f}KB",
        flush=True,
    )
    print("OVERALL:", json.dumps(overall), flush=True)


if __name__ == "__main__":
    main()
