"""Build strictly causal (shift(1)), Shorts-aware features & pre-T_today simulated pricing
for the real 2024–2026 Indian YouTube + Shorts dataset.

Zero leakage guarantees:
- All rolling creator & same-format (Short vs Long-form) stats use shift(1) strictly.
- Category 14-day stats use prior window strictly before each post's published_at.
- video_age_days, snapshot_age_days, likes, comments, subscriberCount NEVER enter features.
- Temporal split: Train 65% | Cal 15% | Unseen Future Test 20% by published_at.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IN_CLEAN = ROOT / "data" / "processed" / "posts_clean_2026.parquet"
OUT_FEATURES = ROOT / "data" / "processed" / "posts_features_2026.parquet"
OUT_PRICING = ROOT / "data" / "processed" / "creator_pricing_simulated_2026.csv"
OUT_SPLIT = ROOT / "artifacts" / "split_info_2026.json"

FEATURE_COLS_2026 = [
    # Creator overall causal history
    "prev_post_count",
    "has_history",
    "hist_log_views_med_3",
    "hist_log_views_med_5",
    "hist_log_views_med_10",
    "hist_log_views_med_20",
    "hist_log_views_mean_5",
    "hist_log_views_std_5",
    "hist_log_views_std_10",
    "hist_trend_delta",
    "hist_eng_rate_med_5",
    "hist_like_ratio_med_5",
    "hist_comment_rate_med_5",
    "hist_cat_share",
    "days_since_prev_post",
    "creator_posts_last_30d",
    "creator_short_share_hist",
    # Format-specific causal history (Shorts vs Long-form!)
    "hist_fmt_prev_count",
    "hist_fmt_log_views_med_5",
    "hist_fmt_log_views_mean_5",
    "hist_fmt_log_views_std_5",
    # Category causal 14-day momentum
    "cat_prev_14d_log_views_med",
    "cat_prev_14d_post_count",
    # Pre-publish metadata only
    "log_duration_sec",
    "is_short",
    "is_short_60",
    "pub_hour",
    "pub_dow",
    "title_len",
    "title_caps_ratio",
    "title_excl_count",
    "title_has_question",
    "tag_count",
    "desc_len",
    "is_tutorial_or_review",
    "is_trailer_or_official",
    "is_episode_or_part",
    "is_hindi_hinglish",
    "category_id",
]

CATEGORY_CPM_MULT = {
    "Howto & Style": 1.18,
    "Science & Technology": 1.25,
    "Education": 1.12,
    "Sports": 1.08,
    "People & Blogs": 0.96,
    "Comedy": 1.02,
    "Entertainment": 0.95,
    "Gaming": 0.90,
    "Film & Animation": 0.92,
    "Music": 0.85,
    "News & Politics": 0.82,
}

TUT_RE = re.compile(r"\b(review|tutorial|routine|how to|guide|unboxing|honest|test|vs|comparison|best|top \d+|haul|tips|hack|skincare|sunscreen|spf)\b", re.IGNORECASE)
TR_RE = re.compile(r"\b(official trailer|teaser|promo|lyrical|full video song|official music video|trailer)\b", re.IGNORECASE)
EP_RE = re.compile(r"\b(episode|ep\.?\s*\d+|webisode|part\s*\d+|full episode|serial)\b", re.IGNORECASE)
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
HINGLISH_RE = re.compile(r"\b(kaise|kya|hai|mein|karo|liye|sabse|best|bhai|yaar|garmi|chehra|baal|ghar|sasta|kharcha)\b", re.IGNORECASE)


def _compute_causal_cat_14d(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal 14-day rolling category stats per row."""
    epoch = pd.Timestamp("1970-01-01T00:00:00Z")
    ts_sec = (df["published_at"] - epoch).dt.total_seconds().to_numpy(dtype=np.float64)
    cats = df["category_id"].to_numpy()
    y = df["y_log_views"].to_numpy(dtype=np.float64)
    n = len(df)
    med14 = np.full(n, np.nan, dtype=np.float64)
    cnt14 = np.zeros(n, dtype=np.float64)
    win = 14.0 * 86400.0

    for c in np.unique(cats):
        idx = np.where(cats == c)[0]
        # already sorted globally by published_at
        t_c = ts_sec[idx]
        y_c = y[idx]
        left = 0
        for pos in range(len(idx)):
            cur_t = t_c[pos]
            while left < pos and cur_t - t_c[left] > win:
                left += 1
            if pos > left:
                seg = y_c[left:pos]
                med14[idx[pos]] = float(np.median(seg))
                cnt14[idx[pos]] = float(len(seg))
    return med14, cnt14


def _compute_group_causal_history(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["published_at", "creator_id", "post_id"]).reset_index(drop=True)
    y = df["y_log_views"]
    eng = df["raw_eng_rate"]
    lr = df["raw_like_ratio"]
    cr = df["raw_comment_rate"]

    g = df.groupby("creator_id", sort=False)
    df["prev_post_count"] = g.cumcount().astype(np.int32)
    df["has_history"] = (df["prev_post_count"] > 0).astype(np.int8)

    y_shift = g["y_log_views"].shift(1)
    eng_shift = g["raw_eng_rate"].shift(1)
    lr_shift = g["raw_like_ratio"].shift(1)
    cr_shift = g["raw_comment_rate"].shift(1)
    sh_shift = g["is_short"].shift(1)

    tmp = df[["creator_id"]].copy()
    tmp["ys"] = y_shift
    tmp["es"] = eng_shift
    tmp["lrs"] = lr_shift
    tmp["crs"] = cr_shift
    tmp["shs"] = sh_shift
    gt = tmp.groupby("creator_id", sort=False)

    df["hist_log_views_med_3"] = gt["ys"].transform(lambda s: s.rolling(3, min_periods=1).median())
    df["hist_log_views_med_5"] = gt["ys"].transform(lambda s: s.rolling(5, min_periods=1).median())
    df["hist_log_views_med_10"] = gt["ys"].transform(lambda s: s.rolling(10, min_periods=1).median())
    df["hist_log_views_med_20"] = gt["ys"].transform(lambda s: s.rolling(20, min_periods=1).median())
    df["hist_log_views_mean_5"] = gt["ys"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    df["hist_log_views_std_5"] = gt["ys"].transform(lambda s: s.rolling(5, min_periods=2).std())
    df["hist_log_views_std_10"] = gt["ys"].transform(lambda s: s.rolling(10, min_periods=2).std())
    df["hist_trend_delta"] = df["hist_log_views_med_3"] - df["hist_log_views_med_10"]
    df["hist_eng_rate_med_5"] = gt["es"].transform(lambda s: s.rolling(5, min_periods=1).median())
    df["hist_like_ratio_med_5"] = gt["lrs"].transform(lambda s: s.rolling(5, min_periods=1).median())
    df["hist_comment_rate_med_5"] = gt["crs"].transform(lambda s: s.rolling(5, min_periods=1).median())
    df["creator_short_share_hist"] = gt["shs"].transform(lambda s: s.expanding(min_periods=1).mean())

    # Causal days_since_prev_post & creator_posts_last_30d
    epoch = pd.Timestamp("1970-01-01T00:00:00Z")
    ts_sec = (df["published_at"] - epoch).dt.total_seconds().to_numpy(dtype=np.float64)
    prev_sec = pd.Series(ts_sec).groupby(df["creator_id"]).shift(1).to_numpy()
    df["days_since_prev_post"] = np.clip((ts_sec - prev_sec) / 86400.0, 0.0, 365.0)

    posts_30d = np.zeros(len(df), dtype=np.float32)
    cat_share = np.full(len(df), np.nan, dtype=np.float32)
    for _, idx in df.groupby("creator_id", sort=False).indices.items():
        t_g = ts_sec[idx]
        c_g = df["category_id"].to_numpy()[idx]
        seen_cats: dict[int, int] = {}
        left = 0
        for p in range(len(idx)):
            while left < p and t_g[p] - t_g[left] > 30.0 * 86400.0:
                left += 1
            posts_30d[idx[p]] = float(p - left)
            cur_c = int(c_g[p])
            if p > 0:
                cat_share[idx[p]] = seen_cats.get(cur_c, 0) / float(p)
            seen_cats[cur_c] = seen_cats.get(cur_c, 0) + 1
    df["creator_posts_last_30d"] = posts_30d
    df["hist_cat_share"] = cat_share

    # Same-format causal history (Shorts vs Long-form separately!)
    gf = df.groupby(["creator_id", "is_short"], sort=False)
    df["hist_fmt_prev_count"] = gf.cumcount().astype(np.int32)
    fmt_shift = gf["y_log_views"].shift(1)
    tmp_f = df[["creator_id", "is_short"]].copy()
    tmp_f["ys"] = fmt_shift
    gtf = tmp_f.groupby(["creator_id", "is_short"], sort=False)
    df["hist_fmt_log_views_med_5"] = gtf["ys"].transform(lambda s: s.rolling(5, min_periods=1).median())
    df["hist_fmt_log_views_mean_5"] = gtf["ys"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    df["hist_fmt_log_views_std_5"] = gtf["ys"].transform(lambda s: s.rolling(5, min_periods=2).std())

    # Causal 14-day category stats
    med14, cnt14 = _compute_causal_cat_14d(df)
    df["cat_prev_14d_log_views_med"] = med14
    df["cat_prev_14d_post_count"] = cnt14
    return df


def main() -> None:
    df = pd.read_parquet(IN_CLEAN)
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)

    # Targets & raw ratios (used ONLY inside shift(1) or as evaluation targets!)
    df["y_log_views"] = np.log1p(df["views"].astype(np.float64).clip(lower=0.0))
    df["raw_eng_rate"] = ((df["likes"] + df["comment_count"]) / np.maximum(df["views"], 1.0)).clip(0.0, 1.0)
    df["raw_like_ratio"] = (df["likes"] / np.maximum(df["views"], 1.0)).clip(0.0, 1.0)
    df["raw_comment_rate"] = (df["comment_count"] / np.maximum(df["views"], 1.0)).clip(0.0, 1.0)

    # Pre-publish metadata features
    title_s = df["title"].fillna("").astype(str)
    desc_s = df["description"].fillna("").astype(str)
    tags_s = df["tags"].fillna("").astype(str)
    df["log_duration_sec"] = np.log1p(df["duration_sec"].astype(np.float64).clip(lower=1.0))
    df["pub_hour"] = df["published_at"].dt.hour.astype(np.int8)
    df["pub_dow"] = df["published_at"].dt.day_of_week.astype(np.int8)
    df["title_len"] = title_s.str.len().astype(np.int16)
    df["title_caps_ratio"] = title_s.apply(lambda t: sum(1 for ch in t if ch.isupper()) / max(len(t), 1)).astype(np.float32)
    df["title_excl_count"] = title_s.str.count("!").astype(np.int8)
    df["title_has_question"] = title_s.str.contains(r"\?", regex=True).astype(np.int8)
    df["tag_count"] = tags_s.apply(lambda s: 0 if not s else len([x for x in s.split("|") if x.strip()])).astype(np.int16)
    df["desc_len"] = desc_s.str.len().astype(np.int16)
    df["is_tutorial_or_review"] = title_s.apply(lambda t: int(bool(TUT_RE.search(t)))).astype(np.int8)
    df["is_trailer_or_official"] = title_s.apply(lambda t: int(bool(TR_RE.search(t)))).astype(np.int8)
    df["is_episode_or_part"] = title_s.apply(lambda t: int(bool(EP_RE.search(t)))).astype(np.int8)
    df["is_hindi_hinglish"] = title_s.apply(lambda t: int(bool(DEVANAGARI_RE.search(t) or HINGLISH_RE.search(t)))).astype(np.int8)

    df = _compute_group_causal_history(df)

    # Strict temporal split: 65% train | 15% cal | 20% future test
    df = df.sort_values("published_at").reset_index(drop=True)
    n = len(df)
    t_cal = df["published_at"].iloc[int(n * 0.65)]
    t_today = df["published_at"].iloc[int(n * 0.80)]

    df["split"] = np.where(
        df["published_at"] < t_cal, "train",
        np.where(df["published_at"] < t_today, "cal", "test"),
    )

    # Regime-shift diagnostic: YouTube changed Shorts view counting on 2025-03-31
    cut_mar25 = pd.Timestamp("2025-03-31T00:00:00Z")
    sh = df[df["is_short"] == 1]
    pre_mar_sh = sh[sh["published_at"] < cut_mar25]
    post_mar_sh = sh[sh["published_at"] >= cut_mar25]
    regime_note = {
        "youtube_shorts_replay_change_date": "2025-03-31",
        "pre_change_shorts_count": int(len(pre_mar_sh)),
        "pre_change_shorts_median_views": int(round(pre_mar_sh["views"].median())) if len(pre_mar_sh) else None,
        "post_change_shorts_count": int(len(post_mar_sh)),
        "post_change_shorts_median_views": int(round(post_mar_sh["views"].median())) if len(post_mar_sh) else None,
    }

    # Simulated INR pricing strictly from pre-T_today history (separate Short & Long-form CPM!)
    pre = df[df["published_at"] < t_today].copy()
    rng = np.random.default_rng(2026)
    price_rows = []
    for cid, grp in pre.groupby("creator_id"):
        cat = str(grp["category_name"].mode().iloc[0])
        cat_mult = CATEGORY_CPM_MULT.get(cat, 0.98)
        med_v = float(grp["views"].median())
        tot_v = float(grp["views"].sum())
        short_share = float(grp["is_short"].mean())

        sh_grp = grp[grp["is_short"] == 1]
        lg_grp = grp[grp["is_short"] == 0]
        # Blended base CPM reflecting 2026 Indian creator mix (Shorts slightly lower CPM per view, higher volume)
        eff_cpm = float(rng.uniform(150.0, 290.0)) * cat_mult * (0.78 if short_share >= 0.7 else 1.0)
        sim_price = int(max(10_000, round((med_v / 1000.0) * eff_cpm / 5000.0) * 5000))
        flat_price = int(max(10_000, round((med_v / 1000.0) * 220.0 / 5000.0) * 5000))
        short_price = int(max(10_000, round((float(sh_grp["views"].median()) / 1000.0) * (175.0 * cat_mult) / 5000.0) * 5000)) if len(sh_grp) else sim_price
        long_price = int(max(15_000, round((float(lg_grp["views"].median()) / 1000.0) * (260.0 * cat_mult) / 5000.0) * 5000)) if len(lg_grp) else sim_price

        price_rows.append({
            "creator_id": str(cid),
            "primary_category_name": cat,
            "pre_post_count": int(len(grp)),
            "pre_short_share": round(short_share, 3),
            "pre_med_views": int(round(med_v)),
            "pre_total_views": int(round(tot_v)),
            "simulated_price_inr": sim_price,
            "simulated_flat_cpm_price_inr": flat_price,
            "simulated_short_price_inr": short_price,
            "simulated_long_price_inr": long_price,
            "is_simulated_pricing": True,
        })

    pdf = pd.DataFrame(price_rows).sort_values("creator_id").reset_index(drop=True)
    OUT_PRICING.write_text(pdf.to_csv(index=False), encoding="utf-8")
    df.to_parquet(OUT_FEATURES, index=False)

    test_creators = df.loc[df["split"] == "test", "creator_id"].nunique()
    elig_creators = len(set(df.loc[df["split"] == "test", "creator_id"]).intersection(set(pdf["creator_id"])))
    split_info = {
        "dataset": "2024-2026 Indian YouTube + Shorts (official API v3)",
        "t_cal": t_cal.isoformat(),
        "t_today": t_today.isoformat(),
        "counts": {k: int(v) for k, v in df["split"].value_counts().to_dict().items()},
        "test_creators": int(test_creators),
        "test_creators_with_pre_history": int(elig_creators),
        "feature_cols": FEATURE_COLS_2026,
        "shorts_regime_shift_check": regime_note,
        "pricing_note": (
            "SIMULATED INR fees computed strictly from pre-T_today median views × seeded CPM "
            "(₹150–₹290 × category multiplier, 0.78× for Short-heavy creators), ₹10,000 floor, uncapped top end."
        ),
    }
    OUT_SPLIT.write_text(json.dumps(split_info, indent=2), encoding="utf-8")

    print("=== 2024–2026 FEATURES & SPLIT BUILT ===")
    print(f"  Train: {split_info['counts']['train']:,} (< {t_cal.strftime('%Y-%m-%d')})")
    print(f"  Cal  : {split_info['counts']['cal']:,} (< {t_today.strftime('%Y-%m-%d')})")
    print(f"  Test : {split_info['counts']['test']:,} (>= {t_today.strftime('%Y-%m-%d')})")
    print(f"  Eligible test creators w/ pre-history: {elig_creators} / {len(pdf)} priced")
    print(f"  Features count: {len(FEATURE_COLS_2026)} (incl. 4 format-specific Shorts/Long-form causal features!)")
    print("  Shorts regime check (Mar 31, 2025):", regime_note)


if __name__ == "__main__":
    main()
