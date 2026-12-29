"""Strict temporal split, leak-free feature engineering, and SIMULATED INR pricing.

All historical creator features use shift(1) sorted by (creator_id, published_at)
so post t NEVER sees its own views, likes, dislikes, or comments.
Creator pricing is computed strictly from posts published before T_today.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IN_PARQUET = ROOT / "data" / "processed" / "posts_clean.parquet"
OUT_FEATURES = ROOT / "data" / "processed" / "posts_features.parquet"
OUT_PRICING = ROOT / "data" / "processed" / "creator_pricing_simulated.csv"
OUT_SPLITS = ROOT / "artifacts" / "split_info.json"

FEATURE_COLS = [
    "prev_post_count",
    "has_history",
    "hist_log_views_med_3",
    "hist_log_views_med_5",
    "hist_log_views_med_10",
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
    "cat_prev_14d_log_views_med",
    "cat_prev_14d_post_count",
    "pub_hour",
    "pub_dow",
    "title_len",
    "title_caps_ratio",
    "title_excl_count",
    "title_has_question",
    "tag_count",
    "desc_len",
    "comments_disabled",
    "ratings_disabled",
    "is_tutorial_or_review",
    "is_trailer_or_official",
    "is_episode_or_part",
    "category_id",
]


def count_past_posts_in_window(timestamps_s: np.ndarray, window_days: float) -> np.ndarray:
    """Strictly count posts with timestamp in [t - window, t)."""
    window_s = window_days * 86400.0
    out = np.zeros(len(timestamps_s), dtype=np.float32)
    left = 0
    for i in range(len(timestamps_s)):
        t = timestamps_s[i]
        while left < i and t - timestamps_s[left] > window_s:
            left += 1
        out[i] = float(i - left)
    return out


def causal_category_stats(df: pd.DataFrame, window_days: int = 14) -> tuple[np.ndarray, np.ndarray]:
    """For each post t, compute category median log_views & count over strictly prior 14 days."""
    n = len(df)
    med_arr = np.full(n, np.nan, dtype=np.float32)
    cnt_arr = np.zeros(n, dtype=np.float32)
    window_s = window_days * 86400.0
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    all_ts = (df["published_at"] - epoch).dt.total_seconds().to_numpy(dtype=np.float64)

    for cat_id, grp in df.groupby("category_id"):
        idxs = grp.index.to_numpy()
        ts = all_ts[idxs]
        ys = grp["y_log_views"].to_numpy()
        left = 0
        # Handle tied timestamps cleanly: exclude posts at exact same timestamp
        for pos in range(len(idxs)):
            t = ts[pos]
            while left < pos and t - ts[left] > window_s:
                left += 1
            right = pos
            while right > left and ts[right - 1] >= t:
                right -= 1
            cnt_arr[idxs[pos]] = float(right - left)
            if right - left >= 3:
                med_arr[idxs[pos]] = float(np.median(ys[left:right]))
    return med_arr, cnt_arr


def main() -> None:
    df = pd.read_parquet(IN_PARQUET)
    df = df.sort_values(["published_at", "post_id"]).reset_index(drop=True)

    # Targets & raw per-post engagement ratios (ONLY accessed via shift(1)!)
    df["y_log_views"] = np.log1p(df["views"].astype(np.float64))
    df["raw_eng_rate"] = (df["likes"] + df["comment_count"]) / np.maximum(df["views"], 1.0)
    df["raw_like_ratio"] = df["likes"] / np.maximum(df["likes"] + df["dislikes"], 1.0)
    df["raw_comment_rate"] = df["comment_count"] / np.maximum(df["views"], 1.0)

    # Sort within creator for strict shift(1) history features
    df = df.sort_values(["creator_id", "published_at", "post_id"]).reset_index(drop=True)
    g = df.groupby("creator_id", sort=False)

    df["prev_post_count"] = g.cumcount().astype(np.int32)
    df["has_history"] = (df["prev_post_count"] > 0).astype(np.int8)

    for w in [3, 5, 10]:
        df[f"hist_log_views_med_{w}"] = g["y_log_views"].transform(
            lambda s, w=w: s.shift(1).rolling(w, min_periods=1).median()
        )
    df["hist_log_views_mean_5"] = g["y_log_views"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
    for w in [5, 10]:
        df[f"hist_log_views_std_{w}"] = g["y_log_views"].transform(
            lambda s, w=w: s.shift(1).rolling(w, min_periods=2).std()
        )
    df["hist_trend_delta"] = df["hist_log_views_med_3"] - df["hist_log_views_med_10"]

    df["hist_eng_rate_med_5"] = g["raw_eng_rate"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).median()
    )
    df["hist_like_ratio_med_5"] = g["raw_like_ratio"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).median()
    )
    df["hist_comment_rate_med_5"] = g["raw_comment_rate"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).median()
    )

    df["days_since_prev_post"] = (
        g["published_at"].diff().dt.total_seconds().div(86400.0).clip(lower=0.0, upper=365.0)
    )

    # Creator posting frequency in strictly preceding 30 days
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    all_ts_s = (df["published_at"] - epoch).dt.total_seconds().to_numpy(dtype=np.float64)
    posts_30d = np.zeros(len(df), dtype=np.float32)
    for _, grp in df.groupby("creator_id", sort=False):
        idxs = grp.index.to_numpy()
        posts_30d[idxs] = count_past_posts_in_window(all_ts_s[idxs], 30.0)
    df["creator_posts_last_30d"] = posts_30d

    # Fraction of creator's PRIOR posts that share the same category_id
    cat_share = np.zeros(len(df), dtype=np.float32)
    for _, grp in df.groupby("creator_id", sort=False):
        seen: dict[int, int] = {}
        total = 0
        for idx, cid in zip(grp.index.to_numpy(), grp["category_id"].to_numpy()):
            cat_share[idx] = (seen.get(int(cid), 0) / total) if total > 0 else 0.0
            seen[int(cid)] = seen.get(int(cid), 0) + 1
            total += 1
    df["hist_cat_share"] = cat_share

    # Re-sort globally by publish time for causal category trend features & splits
    df = df.sort_values(["published_at", "post_id"]).reset_index(drop=True)
    cat_med_14d, cat_cnt_14d = causal_category_stats(df, window_days=14)
    df["cat_prev_14d_log_views_med"] = cat_med_14d
    df["cat_prev_14d_post_count"] = cat_cnt_14d

    # Safe pre-publish content features
    title_s = df["title"].fillna("")
    df["pub_hour"] = df["published_at"].dt.hour.astype(np.int8)
    df["pub_dow"] = df["published_at"].dt.day_of_week.astype(np.int8)
    df["title_len"] = title_s.str.len().astype(np.int32)
    df["title_caps_ratio"] = title_s.apply(
        lambda s: sum(1 for c in s if c.isupper()) / max(1, sum(1 for c in s if c.isalpha()))
    ).astype(np.float32)
    df["title_excl_count"] = title_s.str.count("!").astype(np.int16)
    df["title_has_question"] = title_s.str.contains(r"\?", regex=True).astype(np.int8)
    df["tag_count"] = (
        df["tags"].fillna("").apply(lambda t: 0 if t.strip() in ("", "[none]") else len(t.split("|"))).astype(np.int16)
    )
    df["desc_len"] = df["description_snippet"].fillna("").str.len().astype(np.int32)
    df["comments_disabled"] = df["comments_disabled"].astype(np.int8)
    df["ratings_disabled"] = df["ratings_disabled"].astype(np.int8)
    df["is_tutorial_or_review"] = title_s.str.contains(
        r"review|tutorial|how to|routine|honest|test|best|unboxing|tips|recipe|guide|diy",
        case=False,
        regex=True,
    ).astype(np.int8)
    df["is_trailer_or_official"] = title_s.str.contains(
        r"official|trailer|teaser|full song|lyric|video song|promo|music video",
        case=False,
        regex=True,
    ).astype(np.int8)
    df["is_episode_or_part"] = title_s.str.contains(
        r"episode|ep\.?\s*\d|part\s*\d|season|full episode|highlight",
        case=False,
        regex=True,
    ).astype(np.int8)

    # Strict chronological split: 65% train / 15% cal / 20% test
    n = len(df)
    idx_cal = int(n * 0.65)
    idx_test = int(n * 0.80)
    t_cal = df.loc[idx_cal, "published_at"]
    t_today = df.loc[idx_test, "published_at"]

    split = np.where(
        df["published_at"] < t_cal,
        "train",
        np.where(df["published_at"] < t_today, "cal", "test"),
    )
    df["split"] = split

    # Drop raw_eng_rate / raw_like_ratio / raw_comment_rate leakage columns from feature use
    # (keep only for later Campaign Auditor historical reference on < T_today)
    # Also compute boundary snapshot overlap count honestly!
    boundary_overlap_train_cal_into_test = int(
        ((df["split"].isin(["train", "cal"])) & (df["last_trending_at"] >= t_today)).sum()
    )

    df.to_parquet(OUT_FEATURES, index=False)

    # --- SIMULATED INR Creator Pricing (computed strictly from pre-T_today posts!) ---
    pre = df[df["published_at"] < t_today].copy()
    pre_agg = (
        pre.groupby("creator_id")
        .agg(
            pre_post_count=("post_id", "count"),
            pre_med_views=("views", "median"),
            pre_total_views=("views", "sum"),
            pre_mean_views=("views", "mean"),
            pre_eng_rate_med=("raw_eng_rate", "median"),
            pre_like_ratio_med=("raw_like_ratio", "median"),
            primary_category_id=("category_id", lambda s: int(s.mode().iloc[0])),
            primary_category_name=("category_name", lambda s: str(s.mode().iloc[0])),
            last_pre_post=("published_at", "max"),
        )
        .reset_index()
    )

    # Realistic Indian creator fee simulation (CPM ₹150-₹290 with deterministic seed + category mult)
    # Uncapped upper end so mega-creators don't receive an artificial discount!
    rng = np.random.default_rng(42)
    cat_mult = {
        28: 1.25,  # Science & Technology
        26: 1.15,  # Howto & Style
        27: 1.10,  # Education
        10: 1.05,  # Music
        24: 1.00,  # Entertainment
        23: 1.00,  # Comedy
        25: 0.85,  # News & Politics
    }
    base_cpm = rng.uniform(150.0, 290.0, size=len(pre_agg))
    mults = np.array([cat_mult.get(int(c), 1.0) for c in pre_agg["primary_category_id"]])
    raw_fee = (pre_agg["pre_med_views"].to_numpy() / 1000.0) * base_cpm * mults
    # Round to nearest ₹5,000, floor at ₹15,000 (NO arbitrary upper clip)
    pre_agg["simulated_price_inr"] = np.maximum(np.round(raw_fee / 5000.0) * 5000.0, 15000).astype(int)
    # Sensitivity scenario: flat ₹220 CPM with zero noise
    flat_fee = (pre_agg["pre_med_views"].to_numpy() / 1000.0) * 220.0
    pre_agg["simulated_flat_cpm_price_inr"] = np.maximum(np.round(flat_fee / 5000.0) * 5000.0, 15000).astype(int)
    pre_agg["is_simulated_price"] = True

    pre_agg.to_csv(OUT_PRICING, index=False)

    split_info = {
        "t_cal": t_cal.isoformat(),
        "t_today": t_today.isoformat(),
        "counts": {k: int(v) for k, v in df["split"].value_counts().to_dict().items()},
        "test_creators_with_pre_history": int(
            len(set(df[df["split"] == "test"]["creator_id"]).intersection(set(pre_agg["creator_id"])))
        ),
        "boundary_snapshot_overlap_pre_posts_trending_after_t_today": boundary_overlap_train_cal_into_test,
        "feature_cols": FEATURE_COLS,
        "pricing_note": "SIMULATED INR fees computed strictly from pre-T_today median views × seeded CPM (₹150–₹290) × category multiplier, rounded to ₹5,000 with ₹15,000 floor (uncapped top end to avoid discounting mega-creators).",
    }
    with OUT_SPLITS.open("w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)

    print(f"Saved features -> {OUT_FEATURES} ({len(df)} rows, {len(FEATURE_COLS)} features)")
    print(f"Splits: {split_info['counts']} | T_cal={str(t_cal)[:10]} | T_today={str(t_today)[:10]}")
    print(f"Boundary snapshot overlap (pre-T_today posts still trending >= T_today): {boundary_overlap_train_cal_into_test}")
    print(f"Saved SIMULATED pricing -> {OUT_PRICING} ({len(pre_agg)} creators, median ₹{int(pre_agg['simulated_price_inr'].median()):,})")


if __name__ == "__main__":
    main()
