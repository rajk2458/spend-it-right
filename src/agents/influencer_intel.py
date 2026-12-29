"""Agent 2: Influencer Intel — wraps our trained LightGBM Quantile + CQR (80%) models.

Generates strictly pre-T_today predictions for each creator's next post
(low q10, expected q50, high q90, calibrated with CQR q_hat) and compares
expected performance directly against that creator's usual median views.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"


class InfluencerIntel:
    def __init__(self, pre_df: pd.DataFrame, t_today: pd.Timestamp) -> None:
        self.t_today = t_today
        with (MODELS_DIR / "calibration.json").open("r", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.feature_cols: list[str] = self.meta["feature_cols"]
        self.q_hat: float = float(self.meta["q_hat_log"])
        self.cat_categories: list[int] = [int(c) for c in self.meta["category_categories"]]

        self.models = {}
        for name in ["q10", "q50", "q90"]:
            with (MODELS_DIR / f"lgb_{name}.pkl").open("rb") as f:
                self.models[name] = pickle.load(f)

        # Build "next post at T_today" feature row per creator strictly from pre-T_today history
        self.creator_next_features = self._build_next_post_rows(pre_df)

    def _build_next_post_rows(self, pre_df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        # Pre-compute latest causal 14-day category stats strictly before T_today
        w14 = pre_df[pre_df["published_at"] >= (self.t_today - pd.Timedelta(days=14))]
        cat_med14 = w14.groupby("category_id")["y_log_views"].median().to_dict()
        cat_cnt14 = w14.groupby("category_id")["post_id"].count().to_dict()

        for cid, grp in pre_df.sort_values("published_at").groupby("creator_id"):
            y_logs = grp["y_log_views"].to_numpy(dtype=np.float64)
            engs = grp["raw_eng_rate"].to_numpy(dtype=np.float64)
            likes_r = grp["raw_like_ratio"].to_numpy(dtype=np.float64)
            comms_r = grp["raw_comment_rate"].to_numpy(dtype=np.float64)
            last_ts = grp["published_at"].max()
            days_since = float(np.clip((self.t_today - last_ts).total_seconds() / 86400.0, 0.0, 365.0))
            posts_30d = int((grp["published_at"] >= (self.t_today - pd.Timedelta(days=30))).sum())
            primary_cat = int(grp["category_id"].mode().iloc[0])
            primary_cat_name = str(grp["category_name"].mode().iloc[0])
            cat_share = float((grp["category_id"] == primary_cat).mean())

            med3 = float(np.median(y_logs[-3:]))
            med5 = float(np.median(y_logs[-5:]))
            med10 = float(np.median(y_logs[-10:]))
            mean5 = float(np.mean(y_logs[-5:]))
            std5 = float(np.std(y_logs[-5:], ddof=1)) if len(y_logs[-5:]) >= 2 else np.nan
            std10 = float(np.std(y_logs[-10:], ddof=1)) if len(y_logs[-10:]) >= 2 else np.nan

            rows.append({
                "creator_id": str(cid),
                "primary_category_name": primary_cat_name,
                "usual_views_median": float(np.expm1(np.median(y_logs))),
                "recent_5_views_median": float(np.expm1(med5)),
                "prev_post_count": int(len(grp)),
                "has_history": 1,
                "hist_log_views_med_3": med3,
                "hist_log_views_med_5": med5,
                "hist_log_views_med_10": med10,
                "hist_log_views_mean_5": mean5,
                "hist_log_views_std_5": std5,
                "hist_log_views_std_10": std10,
                "hist_trend_delta": med3 - med10,
                "hist_eng_rate_med_5": float(np.median(engs[-5:])),
                "hist_like_ratio_med_5": float(np.median(likes_r[-5:])),
                "hist_comment_rate_med_5": float(np.median(comms_r[-5:])),
                "hist_cat_share": cat_share,
                "days_since_prev_post": days_since,
                "creator_posts_last_30d": float(posts_30d),
                "cat_prev_14d_log_views_med": float(cat_med14.get(primary_cat, np.nan)),
                "cat_prev_14d_post_count": float(cat_cnt14.get(primary_cat, 0.0)),
                "pub_hour": 12,  # neutral midday assumption
                "pub_dow": int(self.t_today.day_of_week),
                "title_len": int(grp["title_len"].median()),
                "title_caps_ratio": float(grp["title_caps_ratio"].median()),
                "title_excl_count": int(round(grp["title_excl_count"].median())),
                "title_has_question": 0,
                "tag_count": int(round(grp["tag_count"].median())),
                "desc_len": int(grp["desc_len"].median()),
                "comments_disabled": int(grp["comments_disabled"].mean() >= 0.5),
                "ratings_disabled": int(grp["ratings_disabled"].mean() >= 0.5),
                "is_tutorial_or_review": int(grp["is_tutorial_or_review"].mean() >= 0.35),
                "is_trailer_or_official": int(grp["is_trailer_or_official"].mean() >= 0.35),
                "is_episode_or_part": int(grp["is_episode_or_part"].mean() >= 0.35),
                "category_id": primary_cat,
                "tutorial_post_count": int(grp["is_tutorial_or_review"].sum()),
            })
        return pd.DataFrame(rows)

    def predict_all(self, prefer_tutorial: bool = False) -> dict[str, dict[str, Any]]:
        df = self.creator_next_features.copy()
        if prefer_tutorial:
            df["is_tutorial_or_review"] = 1
        df["category_id"] = pd.Categorical(df["category_id"], categories=self.cat_categories)
        X = df[self.feature_cols]

        lo_log = self.models["q10"].predict(X) - self.q_hat
        mid_log = self.models["q50"].predict(X)
        hi_log = self.models["q90"].predict(X) + self.q_hat
        lo_log = np.minimum(lo_log, mid_log)
        hi_log = np.maximum(hi_log, mid_log)

        out: dict[str, dict[str, Any]] = {}
        for i, row in df.iterrows():
            p_lo = int(round(np.expm1(max(0.0, lo_log[i]))))
            p_mid = int(round(np.expm1(max(0.0, mid_log[i]))))
            p_hi = int(round(np.expm1(max(0.0, hi_log[i]))))
            usual = float(row["usual_views_median"])
            lift_ratio = p_mid / max(usual, 1.0)
            width_ratio = p_hi / max(p_lo, 1.0)
            eng_rate = float(np.clip(row["hist_eng_rate_med_5"], 0.002, 0.25))

            if row["prev_post_count"] < 8 or width_ratio >= 5.5:
                confidence = "Low"
            elif width_ratio >= 3.8 or row["prev_post_count"] < 14:
                confidence = "Medium"
            else:
                confidence = "High"

            out[row["creator_id"]] = {
                "creator_id": row["creator_id"],
                "pred_views_lo": p_lo,
                "pred_views_mid": p_mid,
                "pred_views_hi": p_hi,
                "usual_views_median": int(round(usual)),
                "recent_5_views_median": int(round(row["recent_5_views_median"])),
                "expected_lift_ratio": round(float(lift_ratio), 3),
                "expected_lift_pct": round(float((lift_ratio - 1.0) * 100.0), 1),
                "interval_width_log": round(float(hi_log[i] - lo_log[i]), 3),
                "interval_hi_to_lo_ratio": round(float(width_ratio), 2),
                "confidence": confidence,
                "pred_eng_rate": round(eng_rate, 4),
                "pred_engagements_mid": int(round(p_mid * eng_rate)),
                "prev_post_count": int(row["prev_post_count"]),
                "tutorial_post_count": int(row["tutorial_post_count"]),
                "is_tutorial_creator": bool(row["tutorial_post_count"] >= 2),
            }
        return out
