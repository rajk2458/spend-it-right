# Spend It Right — AI-Native Creator Campaign Co-Pilot


**EnCode (Code to Innovate) · UDGAM '27 (E-Cell IIT Guwahati) × Live2.ai**

Instead of searching databases, setting filters, and guessing, a brand manager states a plain-English goal and budget (e.g., *"We are launching a sunscreen for college students and we have ₹10 lakh."*). **Spend It Right** turns that sentence into a calibrated, audited spending plan — explaining **who to back, how much to spend, what to expect (with honest 80% ranges), what was given up, and what could prove it wrong** — and adapts live when the manager pushes back (*"Why not C-0556?"* or *"Cut the budget to ₹6,00,000"*).

---

## Architecture (Zero LLM-Invented Numbers)

```text
Brand Manager (Plain English Goal + Budget)
        │
        ▼
Intent & Constraint Parser (Groq / Gemini + Deterministic Fallback)
        │
        ▼
┌───────────────────────────────────────────────────────────┐
│              Three Collaborating Agents                   │
│  1. Trend Scout       — 4-wk EWMA velocity & saturation   │
│  2. Influencer Intel  — Trained LightGBM q10/q50/q90+CQR  │
│  3. Campaign Auditor  — Peer z-scores + IsolationForest   │
│                         + TF-IDF Brand Fit                │
└───────────────────────────┬───────────────────────────────┘
                            ▼
        Conflict Resolution Engine (4 explicit policies)
                            ▼
     Deterministic Budget Optimizer + Counterfactuals + Diff
                            ▼
   Grounded Explanation Layer + Regex Number Guardrail
                            ▼
         Mobile-First AI-Native Web UI (FastAPI + SPA)
```

> **Strict Grounding Guarantee:** The language model never predicts views, calculates budgets, or alters metrics. Every response passes through `src/llm/number_guard.py`, which verifies that every number exists in the deterministic model/optimizer payload before showing it.

---

## Public Data & Privacy

- **Source:** [datasnaek/youtube-new](https://www.kaggle.com/datasets/datasnaek/youtube-new) (`INvideos.csv` + `IN_category_id.json`, Indian public trending archive, Nov 2017 – Jun 2018).
- **Cleaned & Anonymized:** `14,858` unique posts across `690` creators (`C-0001`–`C-0690`). Raw `channel_title`, `video_id`, and `thumbnail_link` are dropped immediately in `src/prepare_data.py`; URLs, emails, and self-mentions are scrubbed from titles/tags/descriptions. Raw CSV files are excluded via `.gitignore`.
- **Simulated Figures:** Creator fees in INR (`data/processed/creator_pricing_simulated.csv`) are explicitly **SIMULATED** from pre-cutoff median views × seeded CPM (`₹150`–`₹290` × category multiplier), uncapped at the top end so mega-creators are never artificially discounted.

---

## Repository Layout

```text
spend-it-right/
├── api/main.py                    # FastAPI backend serving API + web UI
├── web/                           # Mobile-first AI-native SPA (HTML/CSS/JS)
├── src/
│   ├── prepare_data.py            # Cleaning, dedup, anonymization, audit
│   ├── features.py                # Strict shift(1) temporal features & pricing
│   ├── train_and_validate.py      # LightGBM q10/q50/q90 + CQR + Checks 1,2A,3,4
│   ├── run_llm_baseline.py        # Check 2B zero-shot LLM baseline runner
│   ├── agents/
│   │   ├── trend_scout.py         # Agent 1: Trend Scout
│   │   ├── influencer_intel.py    # Agent 2: Influencer Intel (trained ML)
│   │   └── campaign_auditor.py    # Agent 3: Campaign Auditor
│   ├── engine/
│   │   ├── conflict_resolver.py   # 4 deterministic disagreement policies
│   │   └── optimizer.py           # Greedy marginal-gain allocator + counterfactuals
│   └── llm/
│       ├── number_guard.py        # Automated anti-hallucination verifier
│       └── copilot.py             # Intent parser + grounded strategist replies
├── models/                        # Saved LightGBM boosters + calibration.json
├── data/processed/                # Anonymized parquet + SIMULATED pricing CSV
├── artifacts/                     # Audit JSON, validation summary, 3 plots
├── Dockerfile & render.yaml       # One-click free cloud deployment
└── requirements.txt
```

---

## Reproducing All Results

1. **Install dependencies**
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Download public raw files** (`INvideos.csv`, `IN_category_id.json` from Kaggle `datasnaek/youtube-new`) into `data/raw/`.
3. **Run the full ML & validation pipeline**
   ```bash
   python src/prepare_data.py
   python src/features.py
   python src/train_and_validate.py
   ```
4. **Optional: Run Check 2B (zero-shot LLM baseline on 100 test posts)**
   ```bash
   export GROQ_API_KEY=...   # or GEMINI_API_KEY=...
   python src/run_llm_baseline.py
   ```
5. **Run the live web app locally**
   ```bash
   uvicorn api.main:app --host 0.0.0.0 --port 8000
   ```
   Open `http://localhost:8000` (desktop or mobile).
   *(Pre-processed anonymized data, trained models, and validation artifacts are already committed so steps 2–3 are optional if you just want to run step 5!)*

---

## Verified Validation Results (All 4 Checks Complete)

| Check | Result |
| :--- | :--- |
| **Check 1 — Temporal Split** (`n = 2,972` unseen future posts after `2018-04-25`) | LightGBM `q50`: **MAE 0.5913** · **RMSE 0.8091** · **Spearman ρ 0.7701** · **R² 0.6136** |
| **Check 2A — Simple Baselines** (`n = 2,972`) | Beats Global Median (`1.0726`), Recent Med-5 (`0.6127`), and Recent Mean-5 (`0.5998`) on MAE, RMSE, ρ, and R² *(honest note: MdAPE `41.9%` vs `40.4%`)* |
| **Check 2B — Zero-Shot LLM Baseline** (`openai/gpt-oss-120b`, `n = 95` fixed-seed) | LightGBM (`MAE 0.5420`, `MdAPE 43.0%`) edges `gpt-oss-120b` (`MAE 0.5432`, `MdAPE 45.9%`) on MAE/MdAPE; 120B LLM edges slightly on RMSE (`0.6867` vs `0.6923`) & ρ (`0.7964` vs `0.7647`), while Recent Med-5 is `0.5347` on this small slice. LightGBM runs in `<1 ms` at ₹0 with calibrated 80% intervals |
| **Check 3 — 80% Confidence Calibration (CQR)** | Raw LightGBM: `74.23%` → **CQR Calibrated: `79.41%`** (target `80.0%`, `q̂ = 0.0859`) |
| **Check 4 — ₹10,00,000 Real Backtest** (`375` eligible creators, uncapped simulated fees) | **Spend It Right: `14,634,096` views (`CPM ₹67.65`)** vs. Biggest Creators: `6,405,997` views (`CPM ₹156.10`) — **2.28× more real views** (`+51.6%` even under flat ₹220 CPM!) |
| **Portfolio-Capped Ablation (≤11 Creators, live policy)** | Raw `LightGBM/Price`: `₹24` CPM (but `50%` of spent in `Needs Review`, `0%` skincare fit) → `+ Auditor`: `₹59` CPM (`pred/act 0.88`, `3%` of budget review) → **`Full Stack Brand-Fit`: `₹113` CPM (`54.2%` Core/Adj fit, `14.0%` budget review cap)** — still **28% cheaper than Biggest Creators (`₹156`)** |
| **Mean-vs-Median Calibration Audit** | Median log residual `+0.020` (unbiased median); Duan smearing factor **`1.68×`** (`∑q50 / ∑actual = 0.59`), explaining conservative summed-median reach via Jensen's inequality |

### Live Portfolio Guardrails (`optimizer.py` + `campaign_auditor.py`)
- **Needs Review budget cap:** `≤15%` of total budget (`balanced`), `0%` (`conservative`), `≤25%` (`experimental`); single-creator pilot cap strictly `≤12%` in both passes.
- **Brand-fit discipline:** Tiered category fit (`Core` → `Adjacent` → `Broad`) + automatic discount for episodic TV-serial/trailer clip channels (`C-0683` excluded from sunscreen brief, `fit = 0.10`).
- **Lift safety rail:** Planning-time shrinkage above `1.65×` creator's recent-5 median (validation metrics stay raw and un-shrunk).
- **Flagship ₹10L sunscreen plan:** `₹9,70,000` / `14 creators` / `29 posts` (`C-0009` anchor) / `72.7%` Core/Adjacent fit / `14.0%` of budget in Needs Review / `₹122` CPM.

### Automated Verification
```bash
python src/run_ablation.py    # regenerates artifacts/ablation_summary.json & plot_ablation.png
python tests/test_core.py     # 6/6 test suites (temporal non-leakage, anonymization, number guard, conflict rules, guardrails, FastAPI)
```

### Full Technical Report
See [`report/spend_it_right_report.pdf`](report/spend_it_right_report.pdf) (strictly 5 pages).

### One-Click Free Deploy (Render.com)
1. Sign in to [render.com](https://render.com) with GitHub.
2. **New + → Web Service** → select **`spend-it-right`**.
3. Render detects `Dockerfile` / `render.yaml` automatically — add your optional `GROQ_API_KEY` env var and tap **Deploy Web Service**.
