"""Clean, deduplicate, and anonymize INvideos.csv (datasnaek/youtube-new).

Guarantees:
- Removes Excel-corrupted IDs (#NAME?, #VALUE!), errored/removed videos, and <=0 views.
- Deduplicates trending snapshots by video_id (keeps latest trending_date snapshot).
- Anonymizes every creator into C-0001, C-0002, ... and scrubs channel names, URLs,
  and emails from text fields before writing processed output.
- Never stores creator names, channel titles, or raw video IDs in processed outputs.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "INvideos.csv"
RAW_CATS = ROOT / "data" / "raw" / "IN_category_id.json"
OUT_PARQUET = ROOT / "data" / "processed" / "posts_clean.parquet"
OUT_AUDIT = ROOT / "artifacts" / "data_audit.json"

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")


def scrub_text(text: str, creator_pattern: re.Pattern[str] | None) -> str:
    if not isinstance(text, str):
        return ""
    s = URL_RE.sub("[URL]", text)
    s = EMAIL_RE.sub("[EMAIL]", s)
    if creator_pattern is not None:
        s = creator_pattern.sub("[CREATOR]", s)
    # Collapse escaped newlines/tabs & excess whitespace
    s = s.replace("\\n", " ").replace("\n", " ").replace("\r", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def load_category_map() -> dict[int, str]:
    with RAW_CATS.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return {int(item["id"]): item["snippet"]["title"] for item in data["items"]}


def main() -> None:
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    OUT_AUDIT.parent.mkdir(parents=True, exist_ok=True)

    cat_map = load_category_map()
    raw = pd.read_csv(RAW_CSV, encoding="utf-8", encoding_errors="replace", low_memory=False)
    n_raw_rows = int(len(raw))
    n_raw_vids = int(raw["video_id"].nunique())
    n_raw_channels = int(raw["channel_title"].nunique())

    # Remove Excel-corrupted IDs and invalid rows
    bad_ids = {"#NAME?", "#VALUE!", "#REF!", "#N/A", ""}
    df = raw[~raw["video_id"].fillna("").astype(str).str.strip().isin(bad_ids)].copy()
    n_after_bad_ids = int(len(df))

    # Parse dates (trending_date is YY.DD.MM in datasnaek/youtube-new)
    df["trending_date_dt"] = pd.to_datetime(df["trending_date"], format="%y.%d.%m", errors="coerce", utc=True)
    df["published_at"] = pd.to_datetime(df["publish_time"], errors="coerce", utc=True)
    df = df.dropna(subset=["trending_date_dt", "published_at", "channel_title", "views"]).copy()

    # Numeric hygiene
    for col in ["views", "likes", "dislikes", "comment_count", "category_id"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df["comments_disabled"] = df["comments_disabled"].astype(str).str.lower().isin(["true", "1"])
    df["ratings_disabled"] = df["ratings_disabled"].astype(str).str.lower().isin(["true", "1"])
    df["video_error_or_removed"] = df["video_error_or_removed"].astype(str).str.lower().isin(["true", "1"])

    df = df[(~df["video_error_or_removed"]) & (df["views"] > 0)].copy()

    # Compute first/last trending date per video BEFORE deduplicating
    df = df.sort_values(["video_id", "trending_date_dt"]).reset_index(drop=True)
    first_trend = df.groupby("video_id")["trending_date_dt"].first().rename("first_trending_at")
    days_trending = df.groupby("video_id")["trending_date_dt"].nunique().rename("days_on_trending")

    # Deduplicate: keep latest snapshot (most settled cumulative views)
    dedup = df.drop_duplicates(subset=["video_id"], keep="last").copy()
    dedup = dedup.merge(first_trend, on="video_id", how="left")
    dedup = dedup.merge(days_trending, on="video_id", how="left")
    dedup["last_trending_at"] = dedup["trending_date_dt"]
    dedup["snapshot_age_days"] = (
        (dedup["last_trending_at"] - dedup["published_at"]).dt.total_seconds() / 86400.0
    ).clip(lower=0.0)
    dedup["days_to_first_trend"] = (
        (dedup["first_trending_at"] - dedup["published_at"]).dt.total_seconds() / 86400.0
    ).clip(lower=0.0)

    n_unique_clean = int(len(dedup))
    n_channels_clean = int(dedup["channel_title"].nunique())

    # Filter to creators with >= 5 unique videos so rolling history is meaningful
    min_posts = 5
    counts = dedup["channel_title"].value_counts()
    keep_channels = set(counts[counts >= min_posts].index)
    dedup = dedup[dedup["channel_title"].isin(keep_channels)].copy()
    dedup = dedup.sort_values(["published_at", "video_id"]).reset_index(drop=True)

    # Anonymize creators deterministically (ordered by first appearance hash / sorted name)
    sorted_creators = sorted(dedup["channel_title"].unique())
    creator_map = {name: f"C-{i + 1:04d}" for i, name in enumerate(sorted_creators)}
    dedup["creator_id"] = dedup["channel_title"].map(creator_map)

    # Assign anonymous post IDs
    dedup["post_id"] = [f"P-{i + 1:05d}" for i in range(len(dedup))]

    # Scrub creator's own channel name + URLs + emails from title, tags, description
    clean_titles, clean_tags, clean_descs = [], [], []
    for ch_name, title, tags, desc in zip(
        dedup["channel_title"],
        dedup["title"].fillna(""),
        dedup["tags"].fillna(""),
        dedup["description"].fillna(""),
    ):
        pat = re.compile(re.escape(str(ch_name)), re.IGNORECASE) if len(str(ch_name).strip()) >= 3 else None
        clean_titles.append(scrub_text(title, pat))
        clean_tags.append(scrub_text(tags, pat))
        clean_descs.append(scrub_text(desc[:500], pat))

    dedup["title"] = clean_titles
    dedup["tags"] = clean_tags
    dedup["description_snippet"] = clean_descs
    dedup["category_id"] = dedup["category_id"].astype(int)
    dedup["category_name"] = dedup["category_id"].map(cat_map).fillna("Unknown")

    # Drop ALL raw identifiers (channel_title, video_id, thumbnail_link, raw description)
    keep_cols = [
        "post_id",
        "creator_id",
        "published_at",
        "first_trending_at",
        "last_trending_at",
        "days_on_trending",
        "days_to_first_trend",
        "snapshot_age_days",
        "category_id",
        "category_name",
        "title",
        "tags",
        "description_snippet",
        "views",
        "likes",
        "dislikes",
        "comment_count",
        "comments_disabled",
        "ratings_disabled",
    ]
    out = dedup[keep_cols].copy()
    out.to_parquet(OUT_PARQUET, index=False)

    # Audit summary (zero creator names!)
    cat_counts = out["category_name"].value_counts().head(10).to_dict()
    audit = {
        "source_dataset": "datasnaek/youtube-new (INvideos.csv + IN_category_id.json)",
        "raw_rows": n_raw_rows,
        "raw_unique_video_ids": n_raw_vids,
        "raw_unique_channels": n_raw_channels,
        "rows_after_dropping_corrupted_ids": n_after_bad_ids,
        "unique_valid_videos_pre_creator_filter": n_unique_clean,
        "unique_valid_channels_pre_creator_filter": n_channels_clean,
        "min_posts_per_creator": min_posts,
        "dropped_videos_sparse_creators": int(n_unique_clean - len(out)),
        "dropped_channels_sparse_creators": int(n_channels_clean - out["creator_id"].nunique()),
        "final_posts": int(len(out)),
        "final_creators": int(out["creator_id"].nunique()),
        "publish_date_min": out["published_at"].min().isoformat(),
        "publish_date_max": out["published_at"].max().isoformat(),
        "trending_date_min": out["first_trending_at"].min().isoformat(),
        "trending_date_max": out["last_trending_at"].max().isoformat(),
        "median_snapshot_age_days": round(float(out["snapshot_age_days"].median()), 2),
        "p90_snapshot_age_days": round(float(out["snapshot_age_days"].quantile(0.90)), 2),
        "median_views": int(out["views"].median()),
        "p90_views": int(out["views"].quantile(0.90)),
        "comments_disabled_pct": round(float(out["comments_disabled"].mean() * 100), 2),
        "ratings_disabled_pct": round(float(out["ratings_disabled"].mean() * 100), 2),
        "top_categories": {str(k): int(v) for k, v in cat_counts.items()},
        "anonymization": "channel_title replaced with C-0001..C-NNNN; raw video_id, channel_title, thumbnail_link dropped; URLs, emails, and self-mentions scrubbed from text.",
        "leakage_and_bias_notes": [
            "Selection bias: Only videos that entered YouTube India's Trending list are included (non-trending posts are absent).",
            "Snapshot timing: views/likes/comments reflect the latest trending snapshot (median snapshot_age_days after publish), NOT fixed 7-day post-publish views; snapshot_age_days and days_on_trending are EXCLUDED from model features.",
            "No historical follower/subscriber counts exist in this archive; follower-count leakage is avoided, and the 'most-followed' backtest baseline uses pre-cutoff cumulative views as the documented proxy.",
            "Creator prices in INR are SIMULATED from pre-cutoff median views + CPM noise.",
        ],
    }
    with OUT_AUDIT.open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print(f"Saved {len(out)} anonymized posts across {out['creator_id'].nunique()} creators -> {OUT_PARQUET}")
    print(f"Date range: {audit['publish_date_min'][:10]} to {audit['publish_date_max'][:10]}")
    print(f"Median snapshot age: {audit['median_snapshot_age_days']} days (p90: {audit['p90_snapshot_age_days']} days)")
    print(f"Top categories: {list(cat_counts.items())[:5]}")


if __name__ == "__main__":
    main()
