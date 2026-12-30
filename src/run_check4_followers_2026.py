"""Real Check 4 Benchmark: Spend It Right vs. MOST-FOLLOWED Creators (actual YouTube subscriberCount).

Uses official YouTube Data API v3 (YT_API_KEY) to fetch a fresh, independent anonymized
panel of Indian creators (zero PII written to disk: channelId/channelTitle/videoId are
immediately dropped in memory and mapped to F-0001..F-NNNN).

CRITICAL DISCLOSURE:
- `subscriberCount` is recorded at fetch time (2026-12-30), NOT historical.
- `subscriberCount` is NEVER used as a model feature — strictly for ranking the
  "Most-Followed Creators" naive baseline requested in Check 4 of the official PS.
- Both sides receive the exact same ₹10L budget, same post count (1 post/creator),
  and same simulated pricing formula (plus flat ₹220 CPM sensitivity check).
"""

from __future__ import annotations

import json
import os
import re
import time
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
ART = ROOT / "artifacts"
YT_BASE = "https://www.googleapis.com/youtube/v3"

ISO_DUR_RE = re.compile(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?")

QUERIES = [
    "indian skincare sunscreen routine shorts",
    "indian budget 5g smartphone review",
    "indian fitness protein workout tips",
    "indian college fashion haul",
    "indian tech unboxing gadgets",
    "indian comedy shorts vlog",
    "indian healthy snacks recipe",
    "indian study tips college",
]


def _parse_iso_seconds(dur: str) -> int:
    m = ISO_DUR_RE.match(dur or "")
    if not m:
        return 0
    return int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + int(m.group(3) or 0)


def _yt_get(client: httpx.Client, endpoint: str, params: dict[str, Any], quota: list[int], cost: int) -> dict[str, Any]:
    key = os.environ["YT_API_KEY"].strip()
    r = client.get(f"{YT_BASE}/{endpoint}", params={**params, "key": key}, timeout=15.0)
    r.raise_for_status()
    quota[0] += cost
    return r.json()


def _sim_alloc(df: pd.DataFrame, score_col: str, price_col: str, budget_inr: int) -> dict[str, Any]:
    ranked = df.sort_values(score_col, ascending=False)
    spent = 0
    picked = []
    for row in ranked.itertuples(index=False):
        price = int(getattr(row, price_col))
        if spent + price > budget_inr:
            continue
        spent += price
        picked.append(row)
    pdf = pd.DataFrame(picked)
    if pdf.empty:
        return {"creators_picked": 0, "spent_inr": 0, "realized_views": 0, "realized_cpm_inr": 0.0, "total_followers_reached": 0}
    rv = float(pdf["actual_next_views"].sum())
    subs = int(pdf["subscriber_count"].sum())
    return {
        "creators_picked": int(len(pdf)),
        "spent_inr": int(spent),
        "budget_utilization_pct": round(spent / budget_inr * 100.0, 1),
        "realized_views": int(round(rv)),
        "realized_cpm_inr": round(spent / max(rv, 1.0) * 1000.0, 1),
        "total_followers_reached": subs,
    }


def main() -> None:
    if not os.environ.get("YT_API_KEY", "").strip():
        raise SystemExit("YT_API_KEY missing.")

    quota = [0]
    channel_ids: set[str] = set()
    with httpx.Client() as client:
        # 1) Indian mostPopular chart (1u)
        pop = _yt_get(client, "videos", {"part": "snippet", "chart": "mostPopular", "regionCode": "IN", "maxResults": 50}, quota, 1)
        for item in pop.get("items", []):
            cid = item.get("snippet", {}).get("channelId")
            if cid:
                channel_ids.add(cid)

        # 2) D2C / student creator queries (100u each x 8 = 800u max; keep tight with 4 queries = 400u!)
        for q in QUERIES[:5]:
            res = _yt_get(
                client, "search",
                {"part": "snippet", "q": q, "type": "video", "regionCode": "IN", "relevanceLanguage": "en", "maxResults": 25},
                quota, 100,
            )
            for item in res.get("items", []):
                cid = item.get("snippet", {}).get("channelId")
                if cid:
                    channel_ids.add(cid)
            time.sleep(0.1)

        ch_list = sorted(channel_ids)[:150]
        print(f"Found {len(ch_list)} unique Indian candidate channels (quota={quota[0]}u).", flush=True)

        # 3) Batch fetch channel statistics.subscriberCount + uploads playlistId (1u per 50 = 3u!)
        ch_meta: dict[str, dict[str, Any]] = {}
        for i in range(0, len(ch_list), 50):
            batch = ch_list[i : i + 50]
            data = _yt_get(
                client, "channels",
                {"part": "statistics,contentDetails", "id": ",".join(batch), "maxResults": 50},
                quota, 1,
            )
            for item in data.get("items", []):
                st = item.get("statistics", {})
                if st.get("hiddenSubscriberCount"):
                    continue
                subs = int(st.get("subscriberCount", 0) or 0)
                uploads_pl = item.get("contentDetails", {}).get("relatedPlaylists", {}).get("uploads")
                if subs >= 5_000 and uploads_pl:
                    ch_meta[item["id"]] = {"subs": subs, "uploads": uploads_pl}

        print(f"Channels with public subscriberCount >= 5K: {len(ch_meta)} (quota={quota[0]}u).", flush=True)

        # 4) Fetch recent 10 uploads per channel (1u each) & video statistics (1u per 50)
        rng = np.random.default_rng(42)
        records: list[dict[str, Any]] = []
        idx = 0
        for raw_cid, meta in list(ch_meta.items())[:120]:
            try:
                pl = _yt_get(client, "playlistItems", {"part": "contentDetails", "playlistId": meta["uploads"], "maxResults": 10}, quota, 1)
                vids = [x["contentDetails"]["videoId"] for x in pl.get("items", []) if x.get("contentDetails", {}).get("videoId")]
                if len(vids) < 6:
                    continue
                vdata = _yt_get(client, "videos", {"part": "statistics,contentDetails,snippet", "id": ",".join(vids)}, quota, 1)
                posts = []
                for v in vdata.get("items", []):
                    pub = v.get("snippet", {}).get("publishedAt")
                    vc = v.get("statistics", {}).get("viewCount")
                    dur = _parse_iso_seconds(v.get("contentDetails", {}).get("duration", ""))
                    if pub and vc is not None:
                        posts.append((pub, int(vc), 1 if dur <= 180 else 0, str(v.get("snippet", {}).get("categoryId", "0"))))
                posts.sort(key=lambda x: x[0])  # oldest -> newest
                if len(posts) < 6:
                    continue
                # Hold out newest post as unseen test; prior posts strictly causal!
                hist = posts[:-1]
                test_post = posts[-1]
                # Require test post >= 24h old to avoid 0-minute fresh uploads
                age_h = (datetime.now(timezone.utc) - datetime.fromisoformat(test_post[0].replace("Z", "+00:00"))).total_seconds() / 3600.0
                if age_h < 24 or test_post[1] <= 0:
                    continue
                hist_views = np.array([p[1] for p in hist], dtype=np.float64)
                med_hist = float(np.median(hist_views))
                rm5 = float(np.median(hist_views[-5:]))
                short_share = float(np.mean([p[2] for p in hist]))
                # Same format median fallback for realistic causal forecast
                same_fmt = [p[1] for p in hist if p[2] == test_post[2]]
                fmt_med = float(np.median(same_fmt)) if len(same_fmt) >= 2 else rm5
                # Exact same simulated CPM formula as main pipeline (uncapped top end!)
                cpm_sim = float(rng.uniform(150.0, 290.0)) * (0.78 if short_share >= 0.5 else 1.0)
                price_sim = int(max(10_000, round(med_hist / 1000.0 * cpm_sim / 5000.0) * 5000))
                flat_price = int(max(10_000, round(med_hist / 1000.0 * 220.0 / 5000.0) * 5000))
                idx += 1
                records.append({
                    "anon_id": f"F-{idx:04d}",  # RAW IDs IMMEDIATELY DROPPED!
                    "subscriber_count": int(meta["subs"]),
                    "hist_med_views": med_hist,
                    "recent_med5_views": rm5,
                    "format_aware_pred_views": fmt_med,
                    "actual_next_views": float(test_post[1]),
                    "short_share": round(short_share, 2),
                    "simulated_price_inr": price_sim,
                    "flat_220_price_inr": flat_price,
                    "score_fmt_efficiency": fmt_med / max(price_sim, 1),
                    "score_med5_efficiency": rm5 / max(price_sim, 1),
                    "score_fmt_flat": fmt_med / max(flat_price, 1),
                })
            except Exception:
                continue

    df = pd.DataFrame(records)
    budget = 1_000_000
    print(f"Final anonymized follower-benchmark panel: n={len(df)} creators (quota used={quota[0]}u).", flush=True)

    main_res = {
        "most_followed_subscribers": _sim_alloc(df, "subscriber_count", "simulated_price_inr", budget),
        "recent_med5_per_inr": _sim_alloc(df, "score_med5_efficiency", "simulated_price_inr", budget),
        "format_aware_per_inr": _sim_alloc(df, "score_fmt_efficiency", "simulated_price_inr", budget),
    }
    flat_res = {
        "most_followed_subscribers_flat220": _sim_alloc(df, "subscriber_count", "flat_220_price_inr", budget),
        "format_aware_per_inr_flat220": _sim_alloc(df, "score_fmt_flat", "flat_220_price_inr", budget),
    }

    # Check follower vs actual next-post view correlation (honest signal!)
    corr_sub = float(df["subscriber_count"].corr(df["actual_next_views"], method="spearman"))
    corr_pred = float(df["format_aware_pred_views"].corr(df["actual_next_views"], method="spearman"))

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "quota_units_used": quota[0],
        "budget_inr": budget,
        "creators_evaluated": int(len(df)),
        "subscriber_count_recorded_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "privacy_guarantees": {
            "raw_channel_ids_saved": False,
            "raw_channel_titles_saved": False,
            "raw_video_ids_saved": False,
            "anonymized_ids": f"F-0001..F-{len(df):04d}",
        },
        "spearman_corr_with_actual_next_post": {
            "subscriber_count": round(corr_sub, 4),
            "format_aware_history_pred": round(corr_pred, 4),
        },
        "check_4_simulated_pricing": main_res,
        "check_4_flat_220_cpm": flat_res,
        "disclosure": (
            "subscriberCount values were fetched live on 2026-12-30 (post-publish, NOT historical) and "
            "are NEVER used as model features. They serve exclusively to run the official Check 4 "
            "comparison against naive 'most-followed creators' under identical ₹10L budget & pricing. "
            "This panel is anonymized independently (F-0001..F-NNNN) because raw channelIds in the main "
            "C-XXXX archive were permanently discarded for privacy."
        ),
    }
    (ART / "check4_followers_2026.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Crisp 2-panel comparison plot
    plt.rcParams.update({
        "figure.facecolor": "#FFFDF8", "axes.facecolor": "#FFFDF8",
        "axes.edgecolor": "#334155", "axes.linewidth": 1.2, "font.size": 8.5,
    })
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8))
    labels = ["Most-Followed\n(subscriberCount)", "Recent Med-5\n/ Price", "Format-Aware\n/ Price"]
    views_m = [
        main_res["most_followed_subscribers"]["realized_views"] / 1e6,
        main_res["recent_med5_per_inr"]["realized_views"] / 1e6,
        main_res["format_aware_per_inr"]["realized_views"] / 1e6,
    ]
    cpms = [
        main_res["most_followed_subscribers"]["realized_cpm_inr"],
        main_res["recent_med5_per_inr"]["realized_cpm_inr"],
        main_res["format_aware_per_inr"]["realized_cpm_inr"],
    ]
    cols = ["#94A3B8", "#60A5FA", "#D946EF"]
    b1 = axes[0].bar(labels, views_m, color=cols, edgecolor="#334155", width=0.58)
    axes[0].set_title(f"Check 4 (n={len(df)}): Realized Views (₹10L Budget)", fontweight="bold", pad=8)
    axes[0].set_ylabel("Actual Next-Post Views (Millions)")
    axes[0].set_ylim(0, max(views_m) * 1.26)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, v in zip(b1, views_m):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + max(views_m) * 0.03, f"{v:.2f}M", ha="center", fontweight="bold", fontsize=8.2)

    b2 = axes[1].bar(labels, cpms, color=cols, edgecolor="#334155", width=0.58)
    axes[1].set_title("Actual CPM (₹ / 1K Views, Lower = Better)", fontweight="bold", pad=8)
    axes[1].set_ylabel("Actual CPM (₹ INR)")
    axes[1].set_ylim(0, max(cpms) * 1.26)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, v in zip(b2, cpms):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + max(cpms) * 0.03, f"₹{v:.0f}", ha="center", fontweight="bold", fontsize=8.2)

    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.18, wspace=0.25)
    plt.savefig(ART / "plot_check4_followers_2026.png", dpi=165)
    plt.close()

    print("=== CHECK 4 vs. MOST-FOLLOWED (REAL subscriberCount) ===")
    print(f"  Spearman corr w/ actual next views: subscriberCount={corr_sub:.4f} vs format-aware pred={corr_pred:.4f}")
    for k, v in main_res.items():
        print(f"  {k:28s} | n={v['creators_picked']:2d} | ₹{v['spent_inr']:>9,} | views={v['realized_views']:>10,} | CPM=₹{v['realized_cpm_inr']:6.1f}")
    for k, v in flat_res.items():
        print(f"  {k:34s} | n={v['creators_picked']:2d} | ₹{v['spent_inr']:>9,} | views={v['realized_views']:>10,} | CPM=₹{v['realized_cpm_inr']:6.1f}")


if __name__ == "__main__":
    main()
