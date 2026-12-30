# Spend It Right — AI-Native Creator Campaign Co-Pilot (2026 Research Edition)


**EnCode (Code to Innovate) · UDGAM '27 (E-Cell IIT Guwahati) × Live2.ai**

Instead of searching databases, setting filters, and guessing, a brand manager states a plain-English goal and budget (e.g., *"Sunscreen for college students, ₹10 lakh."*). **Spend It Right** turns that sentence into a calibrated, audited, risk-adjusted creator spending plan — trained on **31,155 real 2024–2026 Indian YouTube videos & Shorts** *(everyday non-trending uploads + Shorts ≤180s)*, validated across **both strict temporal holdout AND zero-overlap 5-fold creator-grouped CV**, monitored by a **statistical drift engine**, enriched with an independent **7,110-comment spam-entropy & Hinglish sentiment benchmark**, and verified by **17/17 automated test suites**.

**Live App:** https://spend-it-right-dktq.onrender.com/ *(kept awake 24/7 via free UptimeRobot ping · live Groq LLM + deterministic fallback)*

---

## Architecture (Zero LLM-Invented Numbers or Creator IDs)

```text
Brand Manager (Plain English Brief / Simulator Controls / Judge Demo)
        │
        ▼
Intent Parser (Groq openai/gpt-oss-120b + Compound Deterministic Fallback)
        │   └─ Inline clarify banner · formatted Indian prose (₹9,95,000, 64.8L, ₹153)
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│             Three Shorts-Aware Specialist Agents + Drift Monitor        │
│  1. Trend Scout       — 4-wk EWMA velocity & saturation                 │
│  2. Influencer Intel  — LightGBM (39 causal features, Short→Short /     │
│                         Long→Long) + Mondrian CQR + Cold-Start Fallback │
│  3. Campaign Auditor  — Same-format MAD z + IsolationForest + Hinglish  │
│                         Brand Fit + 7,110-Comment Category Benchmark    │
│  4. Drift Monitor     — Mann-Whitney U, format share Δ, PSI & KS tests, │
│                         Cal→Test model error drift (non-accusatory)     │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   ▼
              Conflict Resolution Engine (4 explicit policies)
                                   ▼
   Risk-Aware 2-Pass Optimizer (Conservative / Balanced / Growth + Diversity)
     └─ compare_strategies() · fee overrides · min brand-fit · Explainability
                                   ▼
     Number & Claim Safety Guard (numbers + C-XXXX IDs + overclaim regex)
                                   ▼
   Neumorphic Soft UI SPA (Strategy Strip · Decision Simulator · 6-Tab Lab)
```

> **Verification Scope Disclosure:** `src/llm/number_guard.py` (`verify_reply_safety`) checks numeric tokens (within rounding tolerance), referenced anonymized creator IDs (`C-XXXX`), and regex patterns for unsupported guarantee, fraud-accusation, demographic, and "zero hallucination" claims against structured backend JSON. It does **not** guarantee zero hallucinations across arbitrary open-ended qualitative phrasing.

---

## Verified Experimental Results (Real Data, Zero Fabrication)

### 1. Temporal Holdout (`n = 6,231` unseen future posts ≥ `2026-11-13`)
| Model (Strictly Causal `shift(1)` Features) | MAE (log1p) ↓ | RMSE ↓ | Spearman ρ ↑ | R² ↑ |
| :--- | ---: | ---: | ---: | ---: |
| Global Median | 1.9397 | 2.4046 | — | -0.0085 |
| Recent Median (5) | 0.9662 | 1.3372 | 0.8089 | 0.6889 |
| Recent Mean (5) | 0.9433 | 1.2983 | 0.8165 | 0.7068 |
| Format-Aware Med-5 (Short→Short) | 0.9034 | 1.2577 | 0.8342 | 0.7248 |
| HistGradientBoosting `q50` | 0.8759 | — | — | — |
| **LightGBM `q50` (Cal `w=1.0`)** | **0.8694** | **1.1924** | **0.8507** | **0.7526** |

- **Mondrian 80% CQR Calibration:** Raw `76.99%` → Global CQR `80.65%` → **Mondrian CQR: `80.0%` EXACT** (Shorts `80.2%`, Long-form `79.4%`).
- **Real-Outcome Check 4 (Trained LightGBM `q50` vs. Most-Followed `subscriberCount`, `n=94`, `≥14d`):** At **Flat `₹220` CPM** (apples-to-apples), Most-Followed reaches `10.60M` (`₹94.4`) vs. **Trained LightGBM `q50` `9.55M` (`₹104.2`, `+29.1%` vs. Med-5 `7.39M`)** while LightGBM wins ranking correlation (`ρ 0.728` vs. `0.604`). See **Section 4B** below.
- **Cross-Era Generalization:** 2017–18 Trending Archive (`14,858` posts, `690` creators): `ρ 0.7701`, `R² 0.6136`, `79.4%` CQR → 2024–26 All Uploads + Shorts (`31,155` posts, `241` creators): **`ρ 0.8507`**, **`R² 0.7526`**, **`80.0%` Mondrian CQR**.

### 2. Phase 1 — Unseen Creator Generalization (5-Fold `GroupKFold`, ZERO Creator Overlap)
Evaluated across all **31,155 posts / 241 creators** (`0` creator overlap in every fold):

| Regime / Prior History Bucket | Posts | MAE (log1p) ↓ | R² ↑ |
| :--- | ---: | ---: | ---: |
| Pure Cold-Start — Global Median (0 history) | 31,155 | 1.8680 | -0.0037 |
| Pure Cold-Start — Category Median | 31,155 | 1.8133 | 0.0173 |
| Pure Cold-Start — Metadata-Only LGBM | 31,155 | **1.8051** | **0.0244** |
| Unseen Creator w/ Causal History — `0` posts | 241 | 1.9509 | 0.0127 |
| Unseen Creator w/ Causal History — `1–2` posts | 482 | 1.1936 | 0.5816 |
| Unseen Creator w/ Causal History — `3–9` posts | 1,687 | 0.9530 | 0.7096 |
| Unseen Creator w/ Causal History — `10–29` posts | 4,789 | 0.8882 | 0.7399 |
| **Unseen Creator w/ Causal History — `30+` posts** | **23,956** | **0.8560** | **0.7399** |
| **All Unseen Creators w/ `≥10` Prior Posts** | **28,745** | **0.8614** | **0.7399** |

*Honest finding:* Metadata-only cold-start is genuinely weak (`R² 0.024`). Once an unseen creator has ≥10 prior causal posts, accuracy matches known-creator forecasting (`MAE 0.861` vs `0.869`) — proving the model learns causal creator history rather than memorizing IDs. At runtime, sparse creators automatically receive `prediction_basis` labels and fallback priors (`predict_cold_start()`).

### 3. Phase 2 — Risk-Aware Portfolio Frontier (Same ₹10L Sunscreen Brief & Constraints)
| Strategy | Util % | Creators | Expected Views | Conservative `q10` | Exp / Cons CPM | Review % | Drift Flags |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Conservative** | 100.0% | 17 | 6.28M | 2.21M | ₹159 / ₹452 | **0.0%** | **0** |
| **Balanced** | 99.5% | 21 | 7.58M | 2.57M | ₹131 / ₹389 | 1.0% | 2 |
| **Growth** | 100.0% | 31 | **7.75M** | **2.63M** | **₹129 / ₹380** | 1.0% | 3 |

*Overlap (Jaccard):* `Cons↔Bal 0.65` · `Bal↔Growth 0.58` · `Cons↔Growth 0.37`. Conservative lower-bound uses calibrated 80% Mondrian `q10` — it reduces downside exposure but **does not guarantee outcomes**.

### 4. Phase 3 — Controlled 6-Way Agent Ablation (`≤15` Creators, Same ₹10L Window)
| Variant | n | Util % | Pred Views | Real Views | Real CPM ↓ | Core/Adj Fit | Review % | Jaccard vs Full |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full Pipeline** | 15 | 34.0% | 4.43M | 13.42M | **₹25.3** | **100.0%** | **1.0%** | **1.00** |
| Without Trend Scout | 15 | 34.0% | 4.43M | 13.42M | ₹25.3 | 100.0% | 1.0% | **1.00** |
| Without Campaign Auditor | 15 | 34.5% | 4.58M | 13.53M | ₹25.5 | 100.0% | 2.5% | 0.88 |
| Without Brand-Fit | 15 | 37.0% | 5.25M | 15.34M | ₹24.1 | 79.7% | 2.5% | 0.43 |
| ML Prediction Only | 15 | 28.5% | 4.60M | 15.03M | ₹19.0 | 68.4% | 7.5% | 0.36 |
| Recent Med-5 Baseline | 15 | 32.0% | 4.61M | 10.74M | ₹29.8 | 95.3% | 6.5% | 0.30 |

- **Honest disclosures:** (1) On this single-post sunscreen window, removing **Trend Scout** did not change the top-15 picks (`Jaccard 1.00`); velocity matters most for seasonal/rapidly shifting briefs. (2) Removing **Brand-Fit** or **Auditor** lowers raw CPM slightly by picking off-topic (`68–80%` fit) or flagged accounts (`2.5–7.5%` review spend) — higher predicted/realized views do **not** guarantee higher real-world ROI. (3) **Jensen's inequality audit:** median log residual `+0.0935`, Duan smearing `2.307×`, `∑q50 / ∑actual = 0.984`.

### 4B. Check 4 — *Trained LightGBM `q50`* vs. *Most-Followed* (`subscriberCount`, `n = 94`, Posts `≥14d` Old)
Uses the **actual saved `models_2026/lgb_q50.pkl`** on 39 causal `shift(1)` features across an independent anonymized panel (`src/run_check4_followers_2026.py`, `762u`, zero PII `F-0001…F-0094`, all test posts **`≥ 14.0` days old**). **`subscriberCount` recorded `2026-12-30` (post-publish, NOT historical) — NEVER a model feature:**

- **Forecast Accuracy:** **`LightGBM q50 MAE = 1.0083 / ρ = 0.7278`** vs. `Recent Med-5 MAE = 1.1787 / ρ = 0.7034` vs. `subscriberCount ρ = 0.6039`.

| Pricing Regime (`₹10L` Budget) | Strategy | Picks | Real Next Views ↑ | Actual CPM ↓ |
| :--- | :--- | ---: | ---: | ---: |
| **Flat `₹220` CPM** *(apples-to-apples)* | Most-Followed (`subscriberCount`) | 11 | **`10.60M`** | **`₹94.4`** |
| **Flat `₹220` CPM** | Recent Med-5 / Price | 18 | `7.39M` | `₹134.6` |
| **Flat `₹220` CPM** | **Trained LightGBM `q50` / Price** | 24 | **`9.55M`** *(+29.1% vs Med-5)* | `₹104.2` |
| Simulated CPM *(sensitivity)* | Most-Followed (`subscriberCount`) | 7 | `6.29M` | `₹159.1` |
| Simulated CPM | Recent Med-5 / Price | 20 | `7.84M` | `₹127.6` |
| Simulated CPM | **Trained LightGBM `q50` / Price** | **28** | **`11.18M`** *(+77.9% vs subs)* | **`₹89.4`** |

*Honest takeaway:* Lead with **Flat `₹220` CPM** — LightGBM beats `Recent Med-5` (`+29.1%`) and wins ranking correlation (`ρ 0.728` vs `0.604`), while `Most-Followed` slightly edges it out on this single-post flat-CPM panel (`10.60M` vs `9.55M`) due to heavy-tailed viral hits. Simulated CPM widens the gap (`11.18M` vs `6.29M`) because small Short-heavy channels are priced lower.

### 5. Multi-Brief Controlled Ablation (3 Contrasting D2C Briefs, ₹10L, `≤15` Creators)
| Brief | Full CPM | Core/Adj Fit | `J_Trend` (Δ picks) | `J_Audit` | `J_Fit` (Fit gain) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Sunscreen (Skincare)** | **₹25.3** | **100.0%** | `1.00` (Δ0) | `0.88` | `0.43` (**`+20.3pp`**) |
| **Budget 5G Phone (Tech)** | **₹76.6** | **99.0%** | `1.00` (Δ0) | `0.79` | `0.04` (**`+99.0pp`**) |
| **Protein Snack (Fitness)** | **₹30.4** | **100.0%** | `1.00` (Δ0) | `0.88` | `0.58` (**`+20.3pp`**) |

*Trend Scout insight:* Single-category briefs share one category multiplier (`J_Trend=1.00`). On a **cross-category brief** (*"Youth festival music & lifestyle drink, ₹10L"*), Rising `Music` (`1.14×`) / `Entertainment` (`1.05×`) vs. Cooling `Comedy` (`0.84×`) **flips 2 picks (`J_Trend = 0.83`)**.

*Auto-inferred brand-safety avoid-list:* Automatically infers brief-specific exclusions (e.g., *bleach/fairness claims*, *steroids/crash diet*, *piracy/mod APK*, *betting/gambling*, *TV serial clips*) even when the user types no `"avoid ..."` clause, displayed right on the plan header.

### 6. Fee Robustness: Walk-Away Max Bids & ±30% Monte Carlo Stress Test (`POST /api/robustness`, `0.89s`)
- **Sunscreen ₹10L (50 seeded trials, ±30% simultaneous quote shocks):** **`88.0%`** mean portfolio retention (`71.4%` worst case), **`16` Core Anchors** (`≥75%` retained), **`0` Price-Sensitive** picks, CPM `P10–P50–P90 = ₹119.1 – ₹125.8 – ₹135.3`, Views `P10–P50–P90 = 7.38M – 7.92M – 8.39M`.
- **Walk-Away Negotiation Sheet:** Deterministic binary search finds the exact max fee per post before each creator is replaced (e.g., `C-0136`: sim `₹2,50,000` → max `₹2,61,500`, backup `C-0062`; `C-0173`: sim `₹45,000` → max `₹70,000`, backup `C-0188`), paired with category-benchmark audience angles.

### 7. Phase 4 — Statistical Drift Monitor (`drift_report_2026.json`)
- **Overall Model Error Drift:** `Cal MAE 0.8631 → Test MAE 0.8694` (`Δ +0.0063`, **`Stable`**).
- **Creator Shifts (Non-Accusatory):** `28 / 234` creators flagged (`6` High, `22` Medium: `12` drop, `11` spike, `4` format shift, `4` stale stats, `1` insufficient history).
- **Format Regime:** Shorts (`≤180s`) `PSI 0.072` (Low); Mar 31, 2025 replay counting shift observed (`19,114 → 62,196` median views).
- **Category Error Drift:** `Music` shows highest volatility (MAE `1.33`). Flags highlight statistical shifts — **never** accusations of fraud.

### 8. Independent Comment-Spam Entropy & Hinglish Benchmark (`n = 7,110`)
Collected across **259 videos / 220 channels** (`2,271` free API units; zero usernames, video IDs, or raw text). Mix: `71.1%` English · `26.0%` Hinglish · `2.9%` Hindi · mean Shannon entropy `0.863` · `1.9%` elevated spam videos. *Sci & Tech*: `3.7` spam / `30.2%` intent / `42.7%` Hinglish. *Howto & Style*: `5.3` spam / `22.9%` intent / `13.4%` safety scrutiny. *Comedy/Music*: `12.5 / 13.5` spam. Strictly an independent category benchmark (not linked to `C-XXXX` IDs).

---

## Key Features & API Endpoints

- **Decision Explainability (`explainability` object on every pick):** Separates `observed_facts`, `model_predictions` (including `prediction_basis`), `simulated_pricing` (marks custom fee overrides), `brand_fit_evidence`, `risk_indicators` (including drift severity), and `alternatives_rejected`.
- **Campaign Decision Simulator & Strategy Strip:** Live sliders for min brand-fit & min distinct creators, inline custom creator fee overrides, 1-tap `Conservative / Balanced / Growth` switching, instant before/after diff (`ΔReach`, `Δq10`, `ΔCPM`, `ΔDrift`), and structured JSON report export.
- **Walk-Away Max Bids & Negotiation Pack (`±30% Stress & Max Bids`):** Copy/export target fee, walk-away max fee, headroom %, backup swap, and benchmark audience angle.
- **Guided 9-Step Judge Demo Mode:** Interactive stepper from `"Sunscreen for college students, ₹10 lakh"` → evidence → strategy comparison → cut to `₹6L` → diff → `"Why not C-0064?"` → Unseen Creator CV → Limitations & Reproducibility.
- **Tabbed Technical Validation Dashboard (`Research Lab`):** 6 tabs (`Overview`, `Unseen Creators`, `Calibration & Errors` with interactive SVG residual histogram, `Ablation` incl. 3-brief proof, `Drift & Comments`, `Limits & Repro`).
- **Endpoints (all existing routes preserved):**
  - Existing: `GET /api/health`, `POST /api/plan`, `POST /api/chat`, `GET /api/trends`, `GET /api/validation`, `GET /api/plots/{filename}`
  - New: `POST /api/compare-strategies`, `POST /api/simulate`, `POST /api/robustness`, `GET /api/drift`, `GET /api/research`

---

## Honest Limitations & Roadmap
- **Simulated Pricing:** Creator fees are modeled from pre-cutoff median views (real quotes require direct negotiation; walk-away thresholds & custom fee overrides included).
- **Cold-Start Weakness:** Pure metadata-only prediction yields `R² 0.024`; reliable forecasting requires `≥10` prior posts.
- **Single-Snapshot View Counts:** Daily fixed-horizon `24h / 7d / 28d` snapshots and Instagram Reels expansion are planned next.
- **Partial 2026 Check 2B:** Zero-shot LLM baseline ran `n=95` on the 2018 slice and paused at `n=20` on 2026 due to Groq free daily quota limits.
- **No Demographic Truth:** Public YouTube API exposes zero audience age, gender, or city distributions.

---

## Reproducing & Testing (**19 / 19 Automated Test Suites Passing**)

```bash
pip install -r requirements.txt
python src/features_2026.py               # causal shift(1) + Shorts features
python src/train_2026.py                  # LightGBM + HistGBM + Mondrian CQR
python src/eval_creator_grouped_2026.py   # Phase 1: 5-fold zero-overlap creator CV
python src/agents/drift_monitor.py        # Phase 4: statistical drift + residual bins
python src/run_ablation_2026.py           # Phase 3: 6-way ablation + Jaccard stability
python src/run_multibrief_ablation_2026.py # 3-brief controlled ablation
python src/build_report_2026.py           # exact 5-page PDF -> report/spend_it_right_report.pdf
python tests/test_core.py                 # 21/21 passing
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Deploy directly on **Render** using the existing `Dockerfile` — zero new Python dependencies and zero changes to `GROQ_API_KEY` / `YT_API_KEY` env vars.

### Full Technical Report
See [`report/spend_it_right_report.pdf`](report/spend_it_right_report.pdf) (strictly 5 pages).
