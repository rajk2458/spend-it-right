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
        self.is_2026 = "is_short" in pre_df.columns and (ROOT / "models_2026" / "calibration_2026.json").exists()

        if self.is_2026:
            m_dir = ROOT / "models_2026"
            with (m_dir / "calibration_2026.json").open("r", encoding="utf-8") as f:
                self.meta = json.load(f)
            self.feature_cols = self.meta["feature_cols"]
            self.q_hat = float(self.meta["global_q_hat_log"])
            self.mondrian_q: dict[str, float] = {k: float(v) for k, v in self.meta.get("mondrian_q_hat_log", {}).items()}
            self.cat_categories = [int(c) for c in self.meta["category_categories"]]
            self.lgb_w = float(self.meta.get("ensemble_lgb_weight", 1.0))
            self.models = {}
            self.hgbr_models = {}
            for name in ["q10", "q50", "q90"]:
                with (m_dir / f"lgb_{name}.pkl").open("rb") as f:
                    self.models[name] = pickle.load(f)
                if self.lgb_w < 1.0 and (m_dir / f"hgbr_{name}.pkl").exists():
                    with (m_dir / f"hgbr_{name}.pkl").open("rb") as f:
                        self.hgbr_models[name] = pickle.load(f)
        else:
            with (MODELS_DIR / "calibration.json").open("r", encoding="utf-8") as f:
                self.meta = json.load(f)
            self.feature_cols = self.meta["feature_cols"]
            self.q_hat = float(self.meta["q_hat_log"])
            self.mondrian_q = {}
            self.cat_categories = [int(c) for c in self.meta["category_categories"]]
            self.lgb_w = 1.0
            self.models = {}
            self.hgbr_models = {}
            for name in ["q10", "q50", "q90"]:
                with (MODELS_DIR / f"lgb_{name}.pkl").open("rb") as f:
                    self.models[name] = pickle.load(f)

        self.creator_next_features = self._build_next_post_rows(pre_df)

    def _build_next_post_rows(self, pre_df: pd.DataFrame) -> pd.DataFrame:
        rows = []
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
            med20 = float(np.median(y_logs[-20:]))
            mean5 = float(np.mean(y_logs[-5:]))
            std5 = float(np.std(y_logs[-5:], ddof=1)) if len(y_logs[-5:]) >= 2 else np.nan
            std10 = float(np.std(y_logs[-10:], ddof=1)) if len(y_logs[-10:]) >= 2 else np.nan

            row: dict[str, Any] = {
                "creator_id": str(cid),
                "primary_category_name": primary_cat_name,
                "usual_views_median": float(np.expm1(np.median(y_logs))),
                "recent_5_views_median": float(np.expm1(med5)),
                "prev_post_count": int(len(grp)),
                "has_history": 1,
                "hist_log_views_med_3": med3,
                "hist_log_views_med_5": med5,
                "hist_log_views_med_10": med10,
                "hist_log_views_med_20": med20,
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
                "pub_hour": 12,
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
                "short_share_pct": 0.0,
                "primary_format": "Long-form",
                "mondrian_group": "global",
            }

            if self.is_2026:
                sh_share = float(grp["is_short"].mean())
                dom_short = int(sh_share >= 0.5)
                fmt_grp = grp[grp["is_short"] == dom_short]
                fy = fmt_grp["y_log_views"].to_numpy(dtype=np.float64) if len(fmt_grp) else y_logs
                f_dur = float(fmt_grp["duration_sec"].median()) if len(fmt_grp) else float(grp["duration_sec"].median())
                f_cnt = int(len(fmt_grp))
                depth = "low" if f_cnt < 10 else ("mid" if f_cnt < 40 else "high")
                row.update({
                    "creator_short_share_hist": sh_share,
                    "short_share_pct": round(sh_share * 100.0, 1),
                    "primary_format": "Short (≤180s)" if dom_short else "Long-form",
                    "is_short": dom_short,
                    "is_short_60": int(f_dur <= 60),
                    "log_duration_sec": float(np.log1p(max(1.0, f_dur))),
                    "hist_fmt_prev_count": f_cnt,
                    "hist_fmt_log_views_med_5": float(np.median(fy[-5:])),
                    "hist_fmt_log_views_mean_5": float(np.mean(fy[-5:])),
                    "hist_fmt_log_views_std_5": float(np.std(fy[-5:], ddof=1)) if len(fy[-5:]) >= 2 else np.nan,
                    "is_hindi_hinglish": int(grp["is_hindi_hinglish"].mean() >= 0.30) if "is_hindi_hinglish" in grp.columns else 0,
                    "mondrian_group": f"{'short' if dom_short else 'long'}_{depth}",
                })
                # Anchor recent-5 median to creator's dominant format for honest lift calculation!
                row["recent_5_views_median"] = float(np.expm1(np.median(fy[-5:])))
            rows.append(row)
        return pd.DataFrame(rows)

    def _pred_q(self, q: str, X_lgb: pd.DataFrame, X_num: np.ndarray) -> np.ndarray:
        lp = self.models[q].predict(X_lgb)
        if self.lgb_w < 1.0 and q in self.hgbr_models:
            hp = self.hgbr_models[q].predict(X_num)
            return self.lgb_w * lp + (1.0 - self.lgb_w) * hp
        return lp

    def predict_all(self, prefer_tutorial: bool = False) -> dict[str, dict[str, Any]]:
        df = self.creator_next_features.copy()
        if prefer_tutorial:
            df["is_tutorial_or_review"] = 1
        X_num = df[self.feature_cols].to_numpy(dtype=np.float32) if self.hgbr_models else np.empty((0, 0))
        df["category_id"] = pd.Categorical(df["category_id"], categories=self.cat_categories)
        X = df[self.feature_cols]

        q_vec = np.array([self.mondrian_q.get(str(g), self.q_hat) for g in df["mondrian_group"]]) if self.mondrian_q else np.full(len(df), self.q_hat)
        lo_log = self._pred_q("q10", X, X_num) - q_vec
        mid_log = self._pred_q("q50", X, X_num)
        hi_log = self._pred_q("q90", X, X_num) + q_vec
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

            if self.is_2026:
                if row["prev_post_count"] < 12 or width_ratio >= 18.0:
                    confidence = "Low"
                elif width_ratio >= 9.0 or row["prev_post_count"] < 30:
                    confidence = "Medium"
                else:
                    confidence = "High"
            else:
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
                "primary_format": str(row["primary_format"]),
                "short_share_pct": float(row["short_share_pct"]),
                "mondrian_group": str(row["mondrian_group"]),
                "q_hat_applied": round(float(q_vec[i]), 4),
                "prediction_basis": "history_backed" if int(row["prev_post_count"]) >= 3 else "sparse_history_fallback",
                "history_dependency_note": (
                    f"Anchored on {int(row['prev_post_count'])} causal prior posts (shift(1))."
                    if int(row["prev_post_count"]) >= 3
                    else "Fewer than 3 prior posts — wide cold-start uncertainty applies."
                ),
            }
        return out

    def predict_cold_start(self, category_name: str, is_short: int = 1) -> dict[str, Any]:
        """Deterministic fallback for brand-new creators with 0 prior posts (uses pre-T_today priors)."""
        priors_path = ROOT / "artifacts" / "creator_grouped_validation_2026.json"
        global_p = {"q10_log": 8.0, "q50_log": 10.8, "q90_log": 13.5, "med_eng_rate": 0.03}
        key = f"{category_name}|{'short' if int(is_short) == 1 else 'long'}"
        chosen = global_p
        source = "global_pre_t_today_prior"
        sample_n = 0
        if priors_path.exists():
            try:
                data = json.loads(priors_path.read_text(encoding="utf-8")).get("cold_start_priors_pre_t_today", {})
                global_p = data.get("global", global_p)
                cat_p = data.get("by_category_format", {}).get(key)
                if cat_p:
                    chosen = cat_p
                    sample_n = int(cat_p.get("n", 0))
                    source = f"category_format_prior ({key}, n={sample_n})"
                else:
                    chosen = global_p
            except Exception:
                pass
        p_lo = int(round(np.expm1(max(0.0, float(chosen["q10_log"])))))
        p_mid = int(round(np.expm1(max(0.0, float(chosen["q50_log"])))))
        p_hi = int(round(np.expm1(max(0.0, float(chosen["q90_log"])))))
        return {
            "prediction_basis": "cold_start_fallback",
            "prior_source": source,
            "pred_views_lo": p_lo,
            "pred_views_mid": p_mid,
            "pred_views_hi": p_hi,
            "pred_eng_rate": round(float(chosen.get("med_eng_rate", 0.03)), 4),
            "confidence": "Low",
            "history_dependency_note": (
                "No prior creator posts observed — prediction uses pre-T_today category/format priors only "
                "(expected 5-fold cold-start MAE ≈ 1.81 log1p; treat as rough directional estimate)."
            ),
        }
