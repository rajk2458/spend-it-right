"""FastAPI Backend for Spend It Right — AI-Native Creator Campaign Co-Pilot."""

from __future__ import annotations

import json
import os
import sys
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

with (ROOT / "artifacts" / "split_info.json").open("r", encoding="utf-8") as f:
    SPLIT_INFO = json.load(f)

T_TODAY = pd.Timestamp(SPLIT_INFO["t_today"])
PLANNER = CampaignPlanner(
    features_path=str(ROOT / "data" / "processed" / "posts_features.parquet"),
    pricing_path=str(ROOT / "data" / "processed" / "creator_pricing_simulated.csv"),
    t_today=T_TODAY,
)
COPILOT = SpendItRightCopilot(PLANNER)

app = FastAPI(title="Spend It Right API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PlanRequest(BaseModel):
    brief: str = Field(..., min_length=3, max_length=500)
    budget_inr: int = Field(1_000_000, ge=50_000, le=10_000_000)
    objective: str = Field("balanced", pattern="^(reach|engagement|balanced)$")
    risk_mode: str = Field("balanced", pattern="^(conservative|balanced|experimental)$")
    avoid_terms: list[str] = Field(default_factory=list)
    prefer_tutorial: bool = False
    pinned_creators: list[str] = Field(default_factory=list)
    excluded_creators: list[str] = Field(default_factory=list)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=500)
    current_plan: dict[str, Any] | None = None


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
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
    )


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    return COPILOT.handle_message(req.message, req.current_plan)


@app.get("/api/trends")
def trends() -> dict[str, Any]:
    return PLANNER.trend_scout.overview()


@app.get("/api/validation")
def validation() -> dict[str, Any]:
    with (ROOT / "artifacts" / "validation_summary.json").open("r", encoding="utf-8") as f:
        val = json.load(f)
    with (ROOT / "artifacts" / "data_audit.json").open("r", encoding="utf-8") as f:
        audit = json.load(f)
    abl_path = ROOT / "artifacts" / "ablation_summary.json"
    ablation = json.loads(abl_path.read_text(encoding="utf-8")) if abl_path.exists() else None
    return {"validation": val, "data_audit": audit, "split_info": SPLIT_INFO, "ablation": ablation}


@app.get("/api/plots/{filename}")
def get_plot(filename: str) -> FileResponse:
    allowed = {"plot_baselines.png", "plot_calibration.png", "plot_backtest.png", "plot_ablation.png"}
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
