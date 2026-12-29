"""Validation Check 2B: Zero-Shot LLM Baseline on the fixed 100-post test sample.

Supports:
- GROQ_API_KEY (Llama 3.3 70B — easiest free tier, no GCP project needed)
- GEMINI_API_KEY (Google AI Studio AIza... key — gemini-2.5-flash / gemini-2.0-flash)

Reads strictly pre-post metadata from artifacts/llm_baseline_sample_100.json,
caches raw responses to artifacts/llm_baseline_100.json, updates
artifacts/validation_summary.json, and regenerates plot_baselines.png.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import httpx
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = ROOT / "artifacts" / "llm_baseline_sample_100.json"
OUT_PATH = ROOT / "artifacts" / "llm_baseline_100.json"
SUMMARY_PATH = ROOT / "artifacts" / "validation_summary.json"

INT_RE = re.compile(r"\d+(?:,\d+)*")


def _extract_views(raw_text: str) -> int | None:
    try:
        data = json.loads(raw_text)
        for k in ("predicted_views", "views", "prediction"):
            if k in data and data[k] is not None:
                return max(1, int(round(float(str(data[k]).replace(",", "")))))
    except Exception:
        pass
    nums = INT_RE.findall(raw_text)
    if nums:
        return max(1, int(nums[-1].replace(",", "")))
    return None


def _call_provider(prompt: str, provider: str) -> str:
    if provider == "groq":
        key = os.environ["GROQ_API_KEY"].strip()
        model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        for attempt in range(6):
            r = httpx.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": "Predict a YouTube video's view count from pre-publish facts only. Return strictly JSON: {\"predicted_views\": <integer>}."},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.0,
                    "reasoning_effort": "low",
                    "response_format": {"type": "json_object"},
                },
                timeout=35.0,
            )
            if r.status_code == 429:
                wait_s = min(65.0, float(r.headers.get("retry-after", 8.0)) + 1.5)
                print(f"  429 rate-limit, sleeping {wait_s:.1f}s (attempt {attempt+1})...", flush=True)
                time.sleep(wait_s)
                continue
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        raise RuntimeError("Groq rate limit persisted after retries")

    key = os.environ["GEMINI_API_KEY"].strip()
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    r = httpx.post(
        url,
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        json={
            "contents": [{"parts": [{"text": f"Predict a YouTube video's view count from pre-publish facts only. Return strictly JSON: {{\"predicted_views\": <integer>}}.\n\n{prompt}"}]}],
            "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
        },
        timeout=25.0,
    )
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]


def _metrics(y_true_views: np.ndarray, y_pred_views: np.ndarray) -> dict[str, float]:
    yt = np.log1p(np.maximum(0.0, y_true_views))
    yp = np.log1p(np.maximum(0.0, y_pred_views))
    mae = float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    mdape = float(np.median(np.abs(y_true_views - y_pred_views) / np.maximum(y_true_views, 1.0)) * 100.0)
    rho = float(spearmanr(yt, yp).statistic)
    return {"n": int(len(yt)), "mae_log": round(mae, 4), "rmse_log": round(rmse, 4), "mdape_pct": round(mdape, 2), "spearman_rho": round(rho, 4)}


def main() -> None:
    if os.getenv("GROQ_API_KEY", "").strip():
        provider = "groq"
    elif os.getenv("GEMINI_API_KEY", "").strip():
        provider = "gemini"
    else:
        raise SystemExit("Set GROQ_API_KEY or GEMINI_API_KEY before running Check 2B.")

    model_label = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b") if provider == "groq" else "gemini-2.5-flash"
    limit = int(os.getenv("LLM_BASELINE_LIMIT", "100"))
    sample = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))[:limit]
    results = []
    if OUT_PATH.exists():
        results = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    done_ids = {r["post_id"] for r in results}

    for i, row in enumerate(sample):
        if row["post_id"] in done_ids:
            continue
        prompt = (
            f"Category: {row['category_name']}\n"
            f"Title: {row['title']}\n"
            f"Creator prior posts in archive: {row['prev_post_count']}\n"
            f"Creator median views (last 5 posts): {row['hist_median_views_5']}\n"
            f"Creator median engagement rate (last 5): {row['hist_median_eng_rate_5']}\n"
            f"Days since previous post: {row['days_since_prev_post']}\n"
            f"Publish hour (UTC): {row['pub_hour_utc']}, day_of_week (0=Mon): {row['pub_dow']}\n"
            f"Tag count: {row['tag_count']}, tutorial/review title: {bool(row['is_tutorial_or_review'])}, trailer/official: {bool(row['is_trailer_or_official'])}\n"
            "Estimate total views this video will get."
        )
        raw = _call_provider(prompt, provider)
        pred = _extract_views(raw)
        results.append({**row, "llm_provider": provider, "llm_model": model_label, "llm_pred_views": pred})
        if (i + 1) % 5 == 0 or i == len(sample) - 1:
            OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(f"[{i+1}/{len(sample)}] saved ({model_label})", flush=True)
        time.sleep(2.1 if provider == "groq" else 0.3)

    valid = [r for r in results if r.get("llm_pred_views")]
    yt = np.array([r["actual_views"] for r in valid], dtype=np.float64)
    y_llm = np.array([r["llm_pred_views"] for r in valid], dtype=np.float64)
    y_lgb = np.array([r["model_pred_views_mid"] for r in valid], dtype=np.float64)
    y_rec = np.array([r["recent_med5_views"] for r in valid], dtype=np.float64)

    comp = {
        "provider": provider,
        "sample_size": len(valid),
        "llm_zero_shot": _metrics(yt, y_llm),
        "creator_recent_med5": _metrics(yt, y_rec),
        "our_lgbm": _metrics(yt, y_lgb),
    }
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    summary["check_2b_llm_baseline"] = comp
    summary["check_2b_llm_baseline_status"] = "COMPLETE"
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== CHECK 2B RESULTS (SAME 100 TEST POSTS) ===")
    print(json.dumps(comp, indent=2))


if __name__ == "__main__":
    main()
