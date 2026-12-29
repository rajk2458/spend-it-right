# Spend It Right — AI-Native Creator Campaign Co-Pilot (2026 Edition)

**EnCode (Code to Innovate) · UDGAM '27 (E-Cell IIT Guwahati) × Live2.ai**

Instead of searching databases, setting filters, and guessing, a brand manager states a plain-English goal and budget (e.g., *"We are launching a sunscreen for college students and we have ₹10 lakh."*). **Spend It Right** turns that sentence into a calibrated, audited creator spending plan — trained on **31,155 real 2024–2026 Indian YouTube videos & Shorts** *(everyday non-trending uploads + Shorts ≤180s)*, validated with **Cross-Era Proof** against the 2017–2018 Kaggle archive.

---

## Architecture (Zero LLM-Invented Numbers)

```text
Brand Manager (Plain English Goal + Budget)
        │
        ▼
Intent Parser (Gemini / Groq + Deterministic Regex Fallback)
        │
        ▼
┌─────────────────────────────────────────────────────────────────┐
│             Three Shorts-Aware Specialist Agents                │
│  1. Trend Scout       — 4-wk EWMA velocity & saturation         │
│  2. Influencer Intel  — Trained LightGBM (39 causal features,   │
│                         Short→Short / Long→Long) + Mondrian CQR │
│  3. Campaign Auditor  — Same-format MAD z (Shorts vs Shorts)    │
│                         + IsolationForest + Hinglish Brand Fit  │
└──────────────────────────────┬──────────────────────────────────┘
                               ▼
          Conflict Resolution Engine (4 explicit policies)
                               ▼
     2-Pass Greedy Optimizer (Multi-Short Packs, Review ≤15% Cap)
                               ▼
        Grounded Explanation Layer + Regex Number Guardrail
                               ▼
       Neumorphic Soft UI SPA (FastAPI + Zero-DB Parquet)
```

> **Strict Grounding Guarantee:** The language model never predicts views, calculates budgets, or alters metrics. Every LLM-phrased reply passes through `src/llm/number_guard.py`, verifying every number exists in the deterministic model/optimizer payload.

---

## Real 2024–2026 Public Data & Zero-PII Privacy

- **Primary Dataset (Live Engine):** **31,155 real public Indian YouTube videos & Shorts** (`2024-01-04` → `2026-12-15`, `241` anonymized creators `C-0001…C-0241`, **`75.6%` Shorts ≤180s / `24.4%` Long-form**), collected via official **YouTube Data API v3** (`src/fetch_youtube_2026.py`, `4,144 / 10,000` free daily units). Pulling full uploads playlists captures **everyday non-trending posts** — fixing trending-only selection bias.
- **Cross-Era Benchmark:** Original `14,858` posts (`690` creators, `2017-11-07` → `2018-06-13`) from Kaggle `datasnaek/youtube-new` preserved in `data/processed/posts_features.parquet`.
- **Zero-PII Lock:** Raw `channelId`, `channelTitle`, `videoId`, and `subscriberCount` are dropped immediately in memory and **never written to disk**. URLs, emails, `@handles`, and creator names are scrubbed from text. Zero creator outreach.
- **YouTube Regime-Shift Audit:** YouTube began counting Shorts starts/replays as views on `2025-03-31` (observed jump in our archive: median `19,114` → `62,196` views, **3.25×**). Our late-2026 forward split evaluates strictly in the current counting regime.
- **Simulated Figures:** Creator fees in INR (`creator_pricing_simulated_2026.csv`) are explicitly **SIMULATED** from pre-cutoff median views × seeded CPM (`₹150–₹290` × category multiplier, `0.78×` for Short-heavy creators, `₹10K` floor, uncapped top end) + flat `₹220` CPM sensitivity check.

---

## Verified Validation Results (Cross-Era + Mondrian 80% CQR + Ablation)

### 2024–2026 Unseen Future Posts (`n = 6,231 ≥ 2026-11-13`)

| Check | Result |
| :--- | :--- |
| **Check 1 & 2A — Baselines vs. LightGBM** | Global Median `MAE 1.9397` · Recent Med-5 `0.9662` · Recent Mean-5 `0.9433` · **Format-Aware Med-5 (Short→Short)** `0.9034` · HistGBM `0.8759` · **LightGBM `q50` (Cal `w=1.0`): `MAE 0.8694` · `RMSE 1.1924` · `ρ 0.8507` · `R² 0.7526`** (`−10.0%` vs Med-5, `−3.8%` vs Format-Med-5; `Howto & Style` `n=1,125`: `0.963 → 0.905`) |
| **Check 3 — Mondrian 80% Calibration** | Raw `76.99%` → Global CQR `80.65%` → **Mondrian CQR: `80.0%` EXACT** (Shorts `80.2%`, Long-form `79.4%`, every subgroup `79.0%–83.5%`) |
| **Check 4 — ₹10L Real-Outcome Backtest** | **Ensemble: `22.4M` views (`CPM ₹44`)** vs. Recent Med-5/Price: `18.9M` (`₹53`, **`+18.5%` gain**) vs. Biggest Creators: `2.1M` (`₹484`). **Flat `₹220` CPM:** **`18.4M` (`₹54`)** vs. Biggest `6.0M` (`₹166`, **`3.06×`**) |
| **Portfolio-Capped Ablation (≤15 Creators)** | Biggest Creators: `₹484` CPM (`14%` fit) · Med-5/Price: `₹30` (`95%` fit, `6.5%` rev) · LGBM Only: `₹19` (`68%` fit, `7.5%` rev) · **Full Stack Brand-Fit: `₹25` CPM (`13.4M` views, `100%` Core/Adj fit, `1.0%` budget review)** |
| **Jensen's Inequality Audit** | Median log residual `+0.0935`; Duan smearing multiplier **`2.31×`** (`∑q50 / ∑actual = 0.984`) |

### Cross-Era Generalization Proof

| Era / Dataset | Posts | Creators | Test n | Spearman ρ ↑ | R² ↑ | 80% Coverage |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 2017–2018 Pre-Shorts Trending Archive | 14,858 | 690 | 2,972 | 0.7701 | 0.6136 | 79.4% (Global CQR) |
| **2024–2026 All-Uploads + Shorts (API v3)** | **31,155** | **241** | **6,231** | **0.8507** | **0.7526** | **80.0% (Mondrian)** |

*(Check 2B zero-shot LLM baseline on `openai/gpt-oss-120b` completed `n=95` on the 2018 slice: LLM MAE `0.5432` vs LightGBM `0.5420`; 2026 slice paused at `n=20` when Groq free daily quota throttled.)*

---

## Worked Live Demo (2026 Sunscreen Campaign)
- **Turn 1 (`₹10L`):** `₹8,25,000` (`82.5%`) · `19 creators · 32 posts` (`C-0173` 4-Short anchor) · `71.2L` views (`24.4L–3.16Cr`) · **`100%` Core/Adj fit** · **`2.5%` budget Needs Review** · `62%` Verified · `CPM ₹116`.
- **Turn 2 (`Cut to ₹6,00,000`):** `₹6,00,000` (**`100%`**) · `15 creators · 27 posts` (`−4` dropped) · `55.6L` views · **`CPM ₹116 → ₹108`** · **`100%` fit · `1.7%` review**.
- **Turn 3 (`Why not C-0064?`):** **`5.9σ` above `People & Blogs (Shorts)` peers** — swap drops `C-0080` (`−1.6L / −2.3%`, CPM `₹116 → ₹118`).

---

## Reproducing & Testing (8 / 8 Automated Suites Passing)

```bash
pip install -r requirements.txt
python src/fetch_youtube_2026.py     # optional (uses YT_API_KEY env var)
python src/features_2026.py          # causal shift(1) + Shorts features
python src/train_2026.py             # LightGBM + HistGBM + Mondrian CQR
python src/run_ablation_2026.py      # portfolio-capped ablation + bias audit
python src/build_report_2026.py      # exact 5-page PDF -> report/spend_it_right_report.pdf
python tests/test_core.py            # 8/8 passing (leakage, PII, guard, conflicts, guardrails, API)
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### Full Technical Report
See [`report/spend_it_right_report.pdf`](report/spend_it_right_report.pdf) (strictly 5 pages).
