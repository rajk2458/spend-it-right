"""FastAPI Backend for Spend It Right — AI-Native Creator Campaign Co-Pilot."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from engine.optimizer import CampaignPlanner  # noqa: E402
from llm.copilot import SpendItRightCopilot  # noqa: E402
from llm.number_guard import VERIFICATION_SCOPE  # noqa: E402

USE_2026 = (ROOT / "data" / "processed" / "posts_features_2026.parquet").exists() and (ROOT / "models_2026" / "calibration_2026.json").exists()
SPLIT_FILE = "split_info_2026.json" if USE_2026 else "split_info.json"
FEATURES_FILE = "posts_features_2026.parquet" if USE_2026 else "posts_features.parquet"
PRICING_FILE = "creator_pricing_simulated_2026.csv" if USE_2026 else "creator_pricing_simulated.csv"

with (ROOT / "artifacts" / SPLIT_FILE).open("r", encoding="utf-8") as f:
    SPLIT_INFO = json.load(f)

T_TODAY = pd.Timestamp(SPLIT_INFO["t_today"])
PLANNER = CampaignPlanner(
    features_path=str(ROOT / "data" / "processed" / FEATURES_FILE),
    pricing_path=str(ROOT / "data" / "processed" / PRICING_FILE),
    t_today=T_TODAY,
)
COPILOT = SpendItRightCopilot(PLANNER)

app = FastAPI(title="Spend It Right API", version="2.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_json_opt(filename: str) -> dict[str, Any] | None:
    path = ROOT / "artifacts" / filename
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _artifact_mtime_iso(filename: str) -> str | None:
    path = ROOT / "artifacts" / filename
    if not path.exists():
        return None
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class PlanRequest(BaseModel):
    brief: str = Field(..., min_length=3, max_length=500)
    budget_inr: int = Field(1_000_000, ge=50_000, le=10_000_000)
    objective: str = Field("balanced", pattern="^(reach|engagement|balanced)$")
    risk_mode: str = Field("balanced", pattern="^(conservative|balanced|experimental|growth)$")
    avoid_terms: list[str] = Field(default_factory=list)
    prefer_tutorial: bool = False
    pinned_creators: list[str] = Field(default_factory=list)
    excluded_creators: list[str] = Field(default_factory=list)
    min_brand_fit: float = Field(0.24, ge=0.0, le=0.95)
    min_creators: int = Field(0, ge=0, le=20)
    fee_overrides: dict[str, int] = Field(default_factory=dict)


class CompareRequest(BaseModel):
    brief: str = Field(..., min_length=3, max_length=500)
    budget_inr: int = Field(1_000_000, ge=50_000, le=10_000_000)
    objective: str = Field("balanced", pattern="^(reach|engagement|balanced)$")
    avoid_terms: list[str] = Field(default_factory=list)
    prefer_tutorial: bool = False
    excluded_creators: list[str] = Field(default_factory=list)
    min_brand_fit: float = Field(0.24, ge=0.0, le=0.95)
    min_creators: int = Field(0, ge=0, le=20)
    fee_overrides: dict[str, int] = Field(default_factory=dict)


class SimulateRequest(PlanRequest):
    previous_plan: dict[str, Any] | None = None


class RobustnessRequest(BaseModel):
    current_plan: dict[str, Any]
    n_trials: int = Field(50, ge=10, le=100)
    shock_pct: float = Field(0.30, ge=0.05, le=0.60)
    seed: int = 42


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=500)
    current_plan: dict[str, Any] | None = None


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": "2.1.0",
        "dataset": "2024-2026 Indian YouTube + Shorts" if USE_2026 else "2017-2018 YouTube IN Archive",
        "t_today": T_TODAY.strftime("%Y-%m-%d"),
        "creators_indexed": len(PLANNER.price_map),
        "llm_mode": (
            "gemini" if os.getenv("GEMINI_API_KEY") else ("groq" if os.getenv("GROQ_API_KEY") else "deterministic_grounded")
        ),
    }


@app.post("/api/plan")
def create_plan(req: PlanRequest) -> dict[str, Any]:
    return PLANNER.build_plan(
        brief=req.brief,
        budget_inr=req.budget_inr,
        objective=req.objective,
        risk_mode=req.risk_mode,
        avoid_terms=req.avoid_terms,
        prefer_tutorial=req.prefer_tutorial,
        pinned_creators=req.pinned_creators,
        excluded_creators=req.excluded_creators,
        min_brand_fit=req.min_brand_fit,
        min_creators=req.min_creators,
        fee_overrides=req.fee_overrides,
    )


@app.post("/api/compare-strategies")
def compare_strategies(req: CompareRequest) -> dict[str, Any]:
    return PLANNER.compare_strategies(
        brief=req.brief,
        budget_inr=req.budget_inr,
        objective=req.objective,
        avoid_terms=req.avoid_terms,
        prefer_tutorial=req.prefer_tutorial,
        excluded_creators=req.excluded_creators,
        min_brand_fit=req.min_brand_fit,
        min_creators=req.min_creators,
        fee_overrides=req.fee_overrides,
    )


@app.post("/api/simulate")
def simulate_plan(req: SimulateRequest) -> dict[str, Any]:
    new_plan = PLANNER.build_plan(
        brief=req.brief,
        budget_inr=req.budget_inr,
        objective=req.objective,
        risk_mode=req.risk_mode,
        avoid_terms=req.avoid_terms,
        prefer_tutorial=req.prefer_tutorial,
        pinned_creators=req.pinned_creators,
        excluded_creators=req.excluded_creators,
        min_brand_fit=req.min_brand_fit,
        min_creators=req.min_creators,
        fee_overrides=req.fee_overrides,
    )
    diff = PLANNER.diff_plans(req.previous_plan, new_plan) if req.previous_plan else None
    return {
        "plan": new_plan,
        "diff": diff,
    }


@app.post("/api/robustness")
def robustness(req: RobustnessRequest) -> dict[str, Any]:
    ca = _load_json_opt("comment_audit_2026.json") if USE_2026 else None
    by_cat = ca.get("by_category") if isinstance(ca, dict) else None
    return PLANNER.analyze_robustness(
        current_plan=req.current_plan,
        n_trials=req.n_trials,
        shock_pct=req.shock_pct,
        seed=req.seed,
        comment_audit_by_cat=by_cat,
    )


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    return COPILOT.handle_message(req.message, req.current_plan)


@app.get("/api/trends")
def trends() -> dict[str, Any]:
    return PLANNER.trend_scout.overview()


@app.get("/api/drift")
def drift() -> dict[str, Any]:
    data = _load_json_opt("drift_report_2026.json")
    if data is None:
        raise HTTPException(status_code=404, detail="Drift report not generated yet.")
    return data


@app.get("/api/validation")
def validation() -> dict[str, Any]:
    v_file = "validation_summary_2026.json" if USE_2026 else "validation_summary.json"
    a_file = "data_audit_2026.json" if USE_2026 else "data_audit.json"
    ab_file = "ablation_summary_2026.json" if USE_2026 else "ablation_summary.json"
    val = json.loads((ROOT / "artifacts" / v_file).read_text(encoding="utf-8"))
    audit = json.loads((ROOT / "artifacts" / a_file).read_text(encoding="utf-8"))
    ablation = _load_json_opt(ab_file)
    comment_audit = _load_json_opt("comment_audit_2026.json") if USE_2026 else None
    creator_grouped = _load_json_opt("creator_grouped_validation_2026.json") if USE_2026 else None
    drift_report = _load_json_opt("drift_report_2026.json") if USE_2026 else None
    return {
        "dataset": "2026" if USE_2026 else "2018",
        "validation": val,
        "data_audit": audit,
        "split_info": SPLIT_INFO,
        "ablation": ablation,
        "comment_audit": comment_audit,
        "creator_grouped": creator_grouped,
        "drift": drift_report,
    }


@app.get("/api/research")
def research() -> dict[str, Any]:
    """Consolidated judge-facing Technical Validation Dashboard payload."""
    v_file = "validation_summary_2026.json" if USE_2026 else "validation_summary.json"
    a_file = "data_audit_2026.json" if USE_2026 else "data_audit.json"
    ab_file = "ablation_summary_2026.json" if USE_2026 else "ablation_summary.json"

    timestamps = [
        t for t in [
            _artifact_mtime_iso(v_file),
            _artifact_mtime_iso(ab_file),
            _artifact_mtime_iso("creator_grouped_validation_2026.json"),
            _artifact_mtime_iso("drift_report_2026.json"),
            _artifact_mtime_iso("comment_audit_2026.json"),
        ] if t
    ]
    limitations = [
        "Creator pricing is SIMULATED from pre-cutoff median views — actual brand quotes require direct negotiation.",
        "Pure cold-start forecasting (0 prior posts for unseen creators) achieves weak R² (0.024, MAE 1.805); accuracy jumps to MAE 0.861 / R² 0.740 once ≥10 prior posts exist.",
        "Comment audit (7,110 comments across 259 videos) is an independent category benchmark — NOT linked to anonymized C-XXXX creator IDs because raw videoIds are discarded for privacy.",
        "On this single-post sunscreen ablation window, Trend Scout did not alter the top-15 picks (Jaccard 1.00) — velocity effects matter most during shifting/seasonal briefs.",
        "Higher predicted or realized views do NOT guarantee conversions, brand lift, or real-world ROI.",
        "No demographic ground truth (audience age/gender/location) exists in public YouTube API data.",
        "Drift & anomaly flags highlight statistical shifts or variance — they are never accusations of fraud.",
        VERIFICATION_SCOPE,
    ]
    reproducibility = {
        "temporal_split_leakage_checked": True,
        "creator_grouped_cv_folds": 5,
        "causal_feature_shift": "shift(1) per creator",
        "random_seed": 42,
        "python_scripts": [
            "src/features_2026.py",
            "src/train_eval_2026.py",
            "src/eval_creator_grouped_2026.py",
            "src/agents/drift_monitor.py",
            "src/run_ablation_2026.py",
            "tests/test_core.py",
        ],
        "artifact_timestamps_utc": {
            "temporal_validation": _artifact_mtime_iso(v_file),
            "creator_grouped_cv": _artifact_mtime_iso("creator_grouped_validation_2026.json"),
            "ablation": _artifact_mtime_iso(ab_file),
            "drift_monitor": _artifact_mtime_iso("drift_report_2026.json"),
            "comment_audit": _artifact_mtime_iso("comment_audit_2026.json"),
        },
        "last_evaluated_utc": max(timestamps) if timestamps else None,
    }
    return {
        "dataset": "2024-2026 Indian YouTube + Shorts" if USE_2026 else "2017-2018 YouTube IN Archive",
        "t_today": T_TODAY.strftime("%Y-%m-%d"),
        "data_audit": _load_json_opt(a_file),
        "split_info": SPLIT_INFO,
        "validation": _load_json_opt(v_file),
        "creator_grouped": _load_json_opt("creator_grouped_validation_2026.json") if USE_2026 else None,
        "ablation": _load_json_opt(ab_file),
        "multibrief_ablation": _load_json_opt("multibrief_ablation_2026.json") if USE_2026 else None,
        "check4_followers": _load_json_opt("check4_followers_2026.json") if USE_2026 else None,
        "drift": _load_json_opt("drift_report_2026.json") if USE_2026 else None,
        "comment_audit": _load_json_opt("comment_audit_2026.json") if USE_2026 else None,
        "limitations": limitations,
        "reproducibility": reproducibility,
        "last_evaluated_utc": reproducibility["last_evaluated_utc"],
    }


@app.get("/api/plots/{filename}")
def get_plot(filename: str) -> FileResponse:
    allowed = {
        "plot_baselines.png", "plot_calibration.png", "plot_backtest.png", "plot_ablation.png",
        "plot_baselines_2026.png", "plot_calibration_2026.png", "plot_backtest_2026.png",
        "plot_ablation_2026.png", "plot_comments_2026.png",
        "plot_creator_grouped_2026.png", "plot_drift_2026.png",
        "plot_multibrief_ablation_2026.png",
        "plot_check4_followers_2026.png",
    }
    if filename not in allowed:
        raise HTTPException(status_code=404, detail="Plot not found")
    path = ROOT / "artifacts" / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Plot missing")
    return FileResponse(path, media_type="image/png")


WEB_DIR = ROOT / "web"
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html", media_type="text/html")
