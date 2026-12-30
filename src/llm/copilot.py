"""Grounded AI-Native Co-Pilot — intent parsing + verified narration.

Uses free Gemini API (GEMINI_API_KEY) or Groq API (GROQ_API_KEY) when available,
with a fast deterministic fallback so the prototype NEVER crashes or stalls.
Every LLM-written message passes through `number_guard.verify_numbers` so zero
invented numbers ever reach the manager.
"""

from __future__ import annotations


import json
import os
import re
from typing import Any

import httpx

from engine.optimizer import CampaignPlanner, _format_inr, _short_num
from llm.number_guard import VERIFICATION_SCOPE, verify_numbers, verify_reply_safety

MIN_BUDGET_INR = 50_000
MAX_BUDGET_INR = 10_000_000

# Outcome phrases that must NEVER be mistaken for a rupee budget (e.g., "1 crore views", "10 lakh impressions")
OUTCOME_METRIC_RE = re.compile(
    r"(?:₹|rs\.?|inr)?\s*\d+(?:\.\d+)?\s*(?:lakhs?|lacs?|lk|l|crores?|cr|million|mn|m|thousand|k)?\s*"
    r"(?:views?|impressions?|reach|followers?|subs?|subscribers?|likes?|comments?|engagements?|clicks?|sales?|users?|downloads?)\b",
    re.IGNORECASE,
)

LAKH_RE = re.compile(r"(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:lakhs?|lacs?|lk|l)\b", re.IGNORECASE)
CRORE_RE = re.compile(r"(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:crores?|cr)\b", re.IGNORECASE)
MILLION_RE = re.compile(r"(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:million|mn|m)\b", re.IGNORECASE)
THOUSAND_RE = re.compile(r"(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:thousand|k)\b", re.IGNORECASE)
RUPEE_RE = re.compile(r"(?:₹|rs\.?|inr)\s*(\d+(?:,\d+)+|\d{5,8})", re.IGNORECASE)
BARE_BIG_NUM_RE = re.compile(r"(?<!\w)(\d{1,2}(?:,\d{2}){1,3},\d{3}|\d{5,8})(?!\w)")
CREATOR_RE = re.compile(r"\bC[-\s]?0*(\d{1,4})\b", re.IGNORECASE)
AVOID_RE = re.compile(r"\b(?:avoid|no|skip|exclude|without)\s+([a-zA-Z0-9\s-]{3,25}?)(?:[.,;]|and\b|$)", re.IGNORECASE)

# Guarantee / outcome-target demands that must NEVER overwrite an active campaign brief
VIEW_GUARANTEE_RE = re.compile(
    r"\b(?:guarantee[sd]?|promise[sd]?|sure[\s-]?shot|100%\s*(?:certain|views?|reach)|"
    r"assure[sd]?|definitely\s+get|must\s+(?:hit|get|deliver|reach))\b|"
    r"\b(?:i\s+want|want|need|get\s+me|give\s+me|deliver|hit|achieve|target|expect)\b[^.?!]{0,30}"
    r"\d+(?:\.\d+)?\s*(?:lakhs?|lacs?|lk|l|crores?|cr|million|mn|m|thousand|k)?\s*"
    r"(?:views?|impressions?|reach|followers?|subs?|subscribers?|likes?|clicks?|sales?|downloads?)\b",
    re.IGNORECASE,
)

# Explicit cues required before replacing an already-active campaign with a brand-new brief
EXPLICIT_NEW_BRIEF_RE = re.compile(
    r"\b(?:new\s+campaign|new\s+brief|start\s+over|fresh\s+plan|reset\s+plan|different\s+product|"
    r"instead\s+launch|launch\s+a\s+new|plan\s+a\s+new|forget\s+(?:that|this|the\s+old))\b",
    re.IGNORECASE,
)

# Explicitly unsupported industrial/B2B categories with zero creators in our consumer YouTube archive
UNSUPPORTED_DOMAINS_RE = re.compile(
    r"\b(?:tractor|tyres?|tires?|cement|concrete|rebar|bitumen|industrial\s+boiler|coal|iron\s+ore|"
    r"fertilizers?|pesticides?|excavator|bulldozer|jcb|crane|turbine|hydraulic|asphalt|bulk\s+chemical|"
    r"steel\s+rod|pipe\s+fitting|transformer|switchgear|heavy\s+machinery|cargo\s+ship|locomotive)\b",
    re.IGNORECASE,
)

SUPPORTED_PRODUCT_HINTS = [
    "sunscreen", "skin", "skincare", "serum", "cream", "moisturizer", "beauty", "makeup", "cosmetic", "hair", "shampoo",
    "soap", "facewash", "bodywash", "lotion", "lip", "balm", "perfume", "deo", "deodorant", "toothpaste", "toothbrush", "oral",
    "ayurved", "herbal", "oil", "grooming",
    "phone", "smartphone", "earbud", "headphone", "headset", "speaker", "tech", "laptop", "tablet", "camera", "gadget",
    "app", "fintech", "saas", "software", "finance", "insurance",
    "fitness", "gym", "protein", "whey", "supplement", "vitamin", "snack", "food", "drink", "coffee", "tea", "juice",
    "milk", "chocolate", "biscuit", "spice", "honey", "ghee", "energy drink", "diet", "yoga", "cricket", "sport",
    "fashion", "shoe", "sneaker", "kurti", "saree", "watch", "watches", "luxury", "jewel", "bag", "luggage", "sunglass",
    "mattress", "furniture", "decor", "kitchen", "bottle", "detergent", "pet", "dog", "cat", "baby", "toy",
    "college", "student", "gaming", "game", "music", "festival", "concert", "book", "course", "coding", "exam",
    "upsc", "jee", "neet", "travel", "vlog", "lifestyle", "entertainment", "comedy", "education", "study",
    "recipe", "cooking", "health", "wellness",
]

# Known English/command tokens (plural-tolerant)
KNOWN_WORDS_RE = re.compile(
    r"\b(?:campaigns?|launch(?:ing)?|brands?|products?|audiences?|budgets?|spend|creators?|influencers?|channels?|"
    r"promote|marketing|india|indian|youth|students?|college|women|men|kids?|family|plan|build|make|create|want|need|help|"
    r"views?|reach|engagement|safe|conservative|balanced|growth|cheaper|cut|drop|pin|why|skip|avoid|"
    r"tutorials?|reviews?|sunscreen|skincare|skin|beauty|makeup|cosmetics?|hair|perfumes?|phones?|laptops?|earbuds?|tech|apps?|"
    r"fitness|gym|protein|snacks?|food|coffee|tea|fashion|shoes?|sneakers?|kurtis?|sarees?|watch(?:es)?|luxury|bags?|"
    r"toothpaste|toothbrush|oral|ayurvedic|ayurveda|herbal|soap|shampoo|lotion|jewellery|jewelry|headphones?|speakers?|"
    r"courses?|exams?|coding|music|gaming|travel|cricket|pets?|baby|mattress|fintech|books?|comedy|healthy|organic|natural|"
    r"lakhs?|lacs?|crores?|thousand|million|inr|rs|rupees?|guarantee[sd]?|cheap|affordable)\b",
    re.IGNORECASE,
)


def _is_gibberish_or_empty(text: str) -> bool:
    clean = re.sub(r"[^a-zA-Z\s]", " ", text or "").strip()
    tokens = [t.lower() for t in clean.split() if len(t) >= 2]
    if not tokens:
        return True
    if KNOWN_WORDS_RE.search(text):
        return False
    mash_tokens = {"asdf", "asdfg", "qwer", "qwerty", "zxcv", "zxcvb", "hjkl", "poiuy", "foo", "bar", "baz", "zzz", "xxx", "blah"}
    bad = 0
    for t in tokens:
        vowels = len(re.findall(r"[aeiouy]", t))
        if vowels == 0 or re.search(r"(.)\1{2,}", t) or t in mash_tokens or re.search(r"[bcdfghjklmnpqrstvwxz]{5,}", t):
            bad += 1
    return bad >= max(1, (len(tokens) + 1) // 2)


def _extract_budget_inr(text: str) -> int | None:
    # FIRST strip outcome-target phrases ("1 crore views", "10 lakh impressions") so they are NEVER parsed as budgets!
    sanitized = OUTCOME_METRIC_RE.sub(" ", text or "")
    low = sanitized.lower()
    if "half a crore" in low or "half crore" in low:
        return 5_000_000
    if "half a lakh" in low or "half lakh" in low:
        return 50_000
    m = CRORE_RE.search(sanitized)
    if m:
        return int(round(float(m.group(1)) * 10_000_000))
    m = MILLION_RE.search(sanitized)
    if m:
        return int(round(float(m.group(1)) * 1_000_000))
    m = LAKH_RE.search(sanitized)
    if m:
        return int(round(float(m.group(1)) * 100_000))
    m = THOUSAND_RE.search(sanitized)
    if m:
        return int(round(float(m.group(1)) * 1_000))
    m = RUPEE_RE.search(sanitized)
    if m:
        return int(m.group(1).replace(",", ""))
    # Fallback: bare Indian-formatted or 5–8 digit budget number (e.g., "cut to 600000" or "budget 4,50,000")
    for bm in BARE_BIG_NUM_RE.findall(sanitized):
        val = int(bm.replace(",", ""))
        if 10_000 <= val <= 100_000_000:
            return val
    return None


def _extract_creator_id(text: str) -> str | None:
    m = CREATOR_RE.search(text)
    if m:
        return f"C-{int(m.group(1)):04d}"
    return None


def _budget_limit_message(requested: int) -> str:
    return (
        f"Requested budget {_format_inr(requested)} is outside the supported range "
        f"({_format_inr(MIN_BUDGET_INR)} to {_format_inr(MAX_BUDGET_INR)} / ₹1 crore). "
        f"I won't silently cap your budget — please confirm an amount within ₹50K–₹1 crore (e.g., “₹1 crore” or “₹50 lakh”)."
    )


def _looks_like_view_guarantee(message: str) -> bool:
    return bool(VIEW_GUARANTEE_RE.search(message or ""))


def _non_guarantee_reply(current_plan: dict[str, Any] | None) -> str:
    if current_plan and isinstance(current_plan.get("summary"), dict):
        s = current_plan["summary"]
        mid = _short_num(float(s.get("expected_views_mid", 0)))
        lo = _short_num(float(s.get("expected_views_lo", 0)))
        hi = _short_num(float(s.get("expected_views_hi", 0)))
        brief = str(current_plan.get("brief", "your current campaign")).strip()
        if len(brief) > 60:
            brief = brief[:57] + "..."
        return (
            f"Views cannot be guaranteed — creator performance is uncertain and depends on platform distribution. "
            f"I've kept your active plan (“{brief}”): the model forecasts {mid} expected views "
            f"(calibrated 80% range {lo}–{hi}). Want to switch to Conservative/Growth mode or adjust the budget instead?"
        )
    return (
        "Views cannot be guaranteed — creator performance is uncertain and depends on platform distribution. "
        "Tell me your product, target audience, and budget (₹50,000–₹1 crore) and I'll build a plan with calibrated 80% view ranges."
    )


def _deterministic_parse(message: str, current_plan: dict[str, Any] | None) -> dict[str, Any]:
    low = (message or "").lower().strip()
    budget = _extract_budget_inr(message)
    cid = _extract_creator_id(message)

    # 1) "Why not C-0XXX?"
    if current_plan and cid and any(k in low for k in ["why not", "what about", "instead of", "swap", "consider", "why skip", "why wasn't", "why did you skip"]):
        return {"action": "ask_why_not", "target_creator_id": cid}

    # 2) Explicit budget out-of-range check — NEVER silently clamp!
    if budget is not None and (budget < MIN_BUDGET_INR or budget > MAX_BUDGET_INR):
        return {"action": "clarify", "question": _budget_limit_message(budget)}

    # 3) Follow-up updates on an existing plan — NEVER silently replace current_plan["brief"]!
    if current_plan:
        updates: dict[str, Any] = {}
        is_budget_mod = budget is not None and (
            any(k in low for k in ["cut", "reduce", "lower", "increase", "raise", "set budget", "change budget", "budget to", "make it", "shrink", "expand", "under", "only have", "drop budget", "bump", "budget"])
            or len(low.split()) <= 10
        )
        if is_budget_mod:
            updates["budget_inr"] = budget
        elif any(k in low for k in ["make it cheaper", "cheaper", "lower cost", "lower budget", "tighter budget", "less budget", "cut cost", "reduce spend", "spend less"]):
            cur_b = int(current_plan.get("budget_inr", 1_000_000))
            lowered = int(round(cur_b * 0.70 / 25_000.0) * 25_000)
            if lowered >= cur_b:
                lowered = max(MIN_BUDGET_INR, cur_b - 50_000)
            updates["budget_inr"] = max(MIN_BUDGET_INR, lowered)

        if cid and any(k in low for k in ["drop", "remove", "exclude", "ban", "skip", "kick"]):
            updates["exclude_creator"] = cid
        elif cid and any(k in low for k in ["pin", "include", "keep", "add", "force", "use"]):
            updates["pin_creator"] = cid

        if any(k in low for k in ["safe", "super safe", "conservative", "low risk", "no risk", "verified only", "skip risky", "exclude risky", "trust only"]):
            updates["risk_mode"] = "conservative"
        elif any(k in low for k in ["growth", "aggressive", "high upside", "max upside"]):
            updates["risk_mode"] = "growth"
        elif any(k in low for k in ["experimental", "risky okay", "more risk"]):
            updates["risk_mode"] = "experimental"
        elif "balanced" in low:
            updates["risk_mode"] = "balanced"

        if any(k in low for k in ["engagement", "comments", "likes", "interactive"]):
            updates["objective"] = "engagement"
        elif not _looks_like_view_guarantee(message) and any(k in low for k in ["max reach", "maximum views", "more views", "pure reach", "reach"]):
            updates["objective"] = "reach"

        if any(k in low for k in ["tutorial", "review", "how to", "how-to", "evergreen"]):
            updates["prefer_tutorial"] = True

        avoid_m = AVOID_RE.search(message)
        if avoid_m and not cid and "risky" not in avoid_m.group(1).lower():
            term = re.sub(r"\s+(?:channels?|creators?|videos?|content)$", "", avoid_m.group(1).strip(), flags=re.IGNORECASE)
            if term and term.lower() not in {"forms", "filters", "risk", "risky"}:
                updates["avoid_term"] = term

        if updates:
            if set(updates.keys()) == {"budget_inr"}:
                return {"action": "modify_budget", "budget_inr": updates["budget_inr"]}
            return {"action": "override_constraint", **updates}

        # View target or guarantee follow-up (e.g., "guarantee me 1 crore views", "I want 10 lakh views")
        if _looks_like_view_guarantee(message):
            return {"action": "clarify", "question": _non_guarantee_reply(current_plan)}

        # Only allow replacing the active campaign when the user EXPLICITLY starts a new brief
        has_supported_domain = any(k in low for k in SUPPORTED_PRODUCT_HINTS)
        if not (EXPLICIT_NEW_BRIEF_RE.search(message) and has_supported_domain and not UNSUPPORTED_DOMAINS_RE.search(message)):
            return {
                "action": "clarify",
                "question": (
                    "I kept your current campaign unchanged. You can adjust budget (e.g., “cut to ₹6 lakh” or “make it cheaper”), "
                    "switch risk mode (Conservative/Balanced/Growth), pin/drop a creator (e.g., “drop C-0123”), "
                    "ask “why not C-0123?”, or say “new campaign for …” to start over."
                ),
            }

    # 4) Reject meaningless / gibberish inputs cleanly (NO fabricated plan!)
    if _is_gibberish_or_empty(message):
        return {
            "action": "clarify",
            "question": "I couldn't recognize a valid campaign brief there. Tell me your product/audience (e.g., sunscreen for college students) and budget (₹50,000–₹1 crore).",
        }

    # 5) Reject explicitly unsupported industrial/B2B products (no matching creators in archive!)
    unsup_m = UNSUPPORTED_DOMAINS_RE.search(message)
    if unsup_m:
        topic = unsup_m.group(0).strip()
        return {
            "action": "clarify",
            "question": (
                f"Our current 241-creator Indian YouTube archive covers consumer categories "
                f"(Skincare, Tech, Fitness, Food, Fashion, Education, Gaming, Music, Entertainment, Sports) "
                f"and has no matching creators for “{topic}”. Try a consumer product brief instead."
            ),
        }

    # 6) Check if initial brief is a bare view-guarantee demand with no product or budget
    has_supported_domain = any(k in low for k in SUPPORTED_PRODUCT_HINTS)
    if not current_plan and _looks_like_view_guarantee(message) and not has_supported_domain:
        return {"action": "clarify", "question": _non_guarantee_reply(None)}

    # 7) For consumer products missing BOTH budget and audience/campaign cue (e.g., "luxury watches", "Ayurvedic toothpaste"),
    #    ask a helpful clarifying question instead of rejecting or guessing.
    has_campaign_or_audience_cue = bool(
        re.search(
            r"\b(?:campaign|launch(?:ing)?|for|students?|college|women|men|youth|kids?|family|india|indian|runners?|gamers?|founders?|mothers?|parents?)\b",
            low,
        )
    )
    if not current_plan and budget is None and not has_campaign_or_audience_cue:
        topic = message.strip().rstrip(".?!")
        return {
            "action": "clarify",
            "question": (
                f"Got it — a campaign for “{topic}”. Who is your target audience and what's your budget (₹50,000–₹1 crore)? "
                f"I'll match the closest consumer creators in our 241-creator archive and show calibrated 80% view ranges."
            ),
        }

    # 8) If initial brief has no supported product/audience hint, ask a friendly clarifying question
    if not current_plan and not has_supported_domain:
        return {
            "action": "clarify",
            "question": (
                "Which consumer product or audience are you targeting, and what's your budget (₹50,000–₹1 crore)? "
                "Our archive best matches Skincare, Tech, Fitness, Food, Fashion, Education, Gaming, Music, Entertainment, and Sports."
            ),
        }

    # 7) Create new plan
    avoid_terms = []
    avoid_m = AVOID_RE.search(message)
    if avoid_m:
        t = re.sub(r"\s+(?:channels?|creators?|videos?|content)$", "", avoid_m.group(1).strip(), flags=re.IGNORECASE)
        if t and t.lower() not in {"forms", "filters", "risky", "risk"}:
            avoid_terms.append(t)

    objective = "engagement" if any(k in low for k in ["engagement", "comments", "likes", "interactive"]) else ("reach" if any(k in low for k in ["max reach", "maximum views", "pure reach"]) else "balanced")
    risk_mode = "conservative" if any(k in low for k in ["conservative", "super safe", "stay safe", "very safe", "safe only", "low risk", "no risk", "verified only"]) else ("growth" if any(k in low for k in ["growth", "aggressive", "high upside"]) else "balanced")
    prefer_tut = any(k in low for k in ["tutorial", "review", "how-to", "how to", "evergreen"])

    return {
        "action": "create_plan",
        "brief": message,
        "budget_inr": budget if budget is not None else 1_000_000,
        "objective": objective,
        "risk_mode": risk_mode,
        "avoid_terms": avoid_terms,
        "prefer_tutorial": prefer_tut,
    }


def _call_llm_json(system_prompt: str, user_prompt: str) -> dict[str, Any] | None:
    """Optional free-tier LLM call (Gemini or Groq). Returns None cleanly if unconfigured or fails."""
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    try:
        if gemini_key:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={gemini_key}"
            body = {
                "contents": [{"role": "user", "parts": [{"text": f"{system_prompt}\n\n{user_prompt}"}]}],
                "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
            }
            resp = httpx.post(url, json=body, timeout=12.0)
            if resp.status_code == 200:
                txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                return json.loads(txt)
        elif groq_key:
            url = "https://api.groq.com/openai/v1/chat/completions"
            headers = {"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"}
            body = {
                "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
            }
            resp = httpx.post(url, headers=headers, json=body, timeout=12.0)
            if resp.status_code == 200:
                txt = resp.json()["choices"][0]["message"]["content"]
                return json.loads(txt)
    except Exception:
        return None
    return None


def _build_display_numbers(payload: dict[str, Any]) -> dict[str, str]:
    """Pre-formatted Indian currency & reach strings so the LLM never emits raw digits."""
    out: dict[str, str] = {}
    s = payload.get("summary")
    if isinstance(s, dict):
        if s.get("spent_inr") is not None:
            out["spent_display"] = _format_inr(int(s["spent_inr"]))
        if s.get("remaining_inr") is not None:
            out["remaining_display"] = _format_inr(int(s["remaining_inr"]))
        if s.get("expected_views_mid") is not None:
            out["reach_mid_display"] = _short_num(float(s["expected_views_mid"]))
        if s.get("expected_views_lo") is not None:
            out["reach_lo_display"] = _short_num(float(s["expected_views_lo"]))
        if s.get("expected_views_hi") is not None:
            out["reach_hi_display"] = _short_num(float(s["expected_views_hi"]))
        if s.get("blended_cpm_inr") is not None:
            out["cpm_display"] = f"₹{round(float(s['blended_cpm_inr']))}"
        if s.get("utilization_pct") is not None:
            out["utilization_display"] = f"{float(s['utilization_pct']):.1f}%"
        if s.get("core_fit_share_pct") is not None:
            out["core_adj_fit_display"] = f"{round(float(s['core_fit_share_pct']))}%"
        if s.get("review_budget_share_pct") is not None:
            out["review_share_display"] = f"{float(s['review_budget_share_pct']):.1f}%"
    d = payload.get("diff")
    if isinstance(d, dict):
        if d.get("delta_budget_inr"):
            sign = "+" if d["delta_budget_inr"] > 0 else "−"
            out["delta_budget_display"] = f"{sign}{_format_inr(abs(int(d['delta_budget_inr'])))}"
        if d.get("delta_views_mid") is not None:
            sign = "+" if d["delta_views_mid"] >= 0 else "−"
            out["delta_reach_display"] = f"{sign}{_short_num(abs(float(d['delta_views_mid'])))}"
        if d.get("delta_cpm_inr") is not None:
            sign = "+" if d["delta_cpm_inr"] >= 0 else "−"
            out["delta_cpm_display"] = f"{sign}₹{abs(float(d['delta_cpm_inr'])):.1f}"
    return out


def _llm_polish_message(
    fallback_msg: str,
    payload: dict[str, Any],
    user_message: str,
    allowed_creator_ids: list[str] | set[str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Optionally polish reply with free LLM, strictly verified by verify_reply_safety."""
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GROQ_API_KEY")):
        return fallback_msg, {
            "llm_used": False,
            "number_guard_passed": True,
            "ungrounded": [],
            "unknown_creator_ids": [],
            "unsupported_claims": [],
            "verification_scope": VERIFICATION_SCOPE,
        }

    hints = _build_display_numbers(payload)
    guard_payload = {**payload, "display_numbers": hints} if hints else payload
    sys_prompt = (
        "You are a concise, sharp creator-campaign strategist talking to an Indian brand manager. "
        "Rewrite the reply in 2-3 crisp sentences using ONLY the exact numbers and creator IDs present in the JSON payload. "
        "ALWAYS prefer the pre-formatted Indian strings in display_numbers (e.g., ₹9,95,000, 64.8L, 2.47Cr, ₹153, −6.3L, +₹37.5). "
        "NEVER write ugly raw numbers like 995000 INR or 209271. Never invent or alter any number or creator ID. "
        "Never guarantee outcomes, promise zero risk, or accuse any creator of fraud or bots. "
        "If active_preferences.prefer_tutorial is true, explicitly mention that tutorials/reviews are preferred. "
        "Return JSON: {\"message\": \"...\"}."
    )
    user_prompt = f"User asked: {user_message}\nDraft: {fallback_msg}\nPayload: {json.dumps(guard_payload)[:3800]}"
    res = _call_llm_json(sys_prompt, user_prompt)
    if res and isinstance(res.get("message"), str):
        candidate = res["message"].strip()
        report = verify_reply_safety(candidate, guard_payload, allowed_creator_ids=allowed_creator_ids)
        guard_meta = {
            "llm_used": True,
            "number_guard_passed": report["number_guard_passed"],
            "is_safe": report["is_safe"],
            "ungrounded": report["ungrounded_numbers"],
            "unknown_creator_ids": report["unknown_creator_ids"],
            "unsupported_claims": report["unsupported_claims"],
            "verification_scope": report["verification_scope"],
        }
        if report["is_safe"]:
            return candidate, guard_meta
        return fallback_msg, guard_meta
    return fallback_msg, {
        "llm_used": False,
        "number_guard_passed": True,
        "ungrounded": [],
        "unknown_creator_ids": [],
        "unsupported_claims": [],
        "verification_scope": VERIFICATION_SCOPE,
    }


class SpendItRightCopilot:
    def __init__(self, planner: CampaignPlanner) -> None:
        self.planner = planner

    def handle_message(self, message: str, current_plan: dict[str, Any] | None = None) -> dict[str, Any]:
        # Pre-LLM deterministic safety guards (budget bounds, gibberish, unsupported B2B, view guarantees, cheaper follow-up)
        det_intent = _deterministic_parse(message, current_plan)
        low_msg = (message or "").lower()
        pre_budget = _extract_budget_inr(message)
        has_out_of_range_budget = pre_budget is not None and (pre_budget < MIN_BUDGET_INR or pre_budget > MAX_BUDGET_INR)
        is_cheaper_followup = bool(current_plan) and pre_budget is None and any(
            k in low_msg for k in ["make it cheaper", "cheaper", "lower cost", "lower budget", "tighter budget", "less budget", "cut cost", "reduce spend", "spend less"]
        )
        must_use_deterministic = (
            has_out_of_range_budget
            or is_cheaper_followup
            or (det_intent["action"] == "clarify")
            or bool(UNSUPPORTED_DOMAINS_RE.search(message or ""))
            or (not current_plan and _is_gibberish_or_empty(message))
        )

        # Try LLM intent parser only when message passes deterministic safety checks
        intent: dict[str, Any] | None = None
        if not must_use_deterministic and (os.getenv("GEMINI_API_KEY") or os.getenv("GROQ_API_KEY")):
            sys_prompt = (
                "Parse the brand manager's message into ONE JSON action. Allowed actions: "
                "create_plan (brief, budget_inr int, objective reach|engagement|balanced, risk_mode conservative|balanced|experimental, avoid_terms list, prefer_tutorial bool), "
                "modify_budget (budget_inr int), "
                "ask_why_not (target_creator_id like C-0123), "
                "override_constraint (optional: risk_mode, objective, prefer_tutorial, pin_creator, exclude_creator, avoid_term, budget_inr), "
                "clarify (question str — use if request asks for guaranteed views, is off-domain, or lacks product/audience/budget). "
                "CRITICAL: If Has active plan is True, NEVER return create_plan unless the user explicitly asks to start a new campaign."
            )
            ctx = f"Has active plan: {bool(current_plan)}. Message: {message}"
            parsed = _call_llm_json(sys_prompt, ctx)
            if parsed and parsed.get("action") in {"create_plan", "modify_budget", "ask_why_not", "override_constraint", "clarify"}:
                intent = parsed

        if intent is None:
            intent = det_intent
        # Post-LLM guard: NEVER let LLM overwrite an active campaign brief on a follow-up!
        elif current_plan and intent["action"] == "create_plan" and not EXPLICIT_NEW_BRIEF_RE.search(message or ""):
            intent = det_intent
        # Post-LLM guard: strip view-target budgets hallucinated by LLM
        elif intent.get("budget_inr") is not None and pre_budget is None and _looks_like_view_guarantee(message):
            intent = det_intent
        elif intent["action"] in {"create_plan", "modify_budget"} and intent.get("budget_inr") is not None:
            b_val = int(intent["budget_inr"])
            if b_val < MIN_BUDGET_INR or b_val > MAX_BUDGET_INR:
                intent = {"action": "clarify", "question": _budget_limit_message(b_val)}

        action = intent["action"]

        if action == "clarify":
            return {
                "action": "clarify",
                "assistant_message": intent["question"],
                "plan": current_plan,
                "diff": None,
                "counterfactual": None,
                "guard": {"llm_used": False, "number_guard_passed": True, "ungrounded": []},
            }

        if action == "ask_why_not" and current_plan:
            cf = self.planner.explain_why_not(current_plan, str(intent.get("target_creator_id", "")))
            allowed_ids = {c["creator_id"] for c in current_plan.get("selected", [])}
            if cf.get("creator_id"):
                allowed_ids.add(cf["creator_id"])
            allowed_ids.update(cf.get("dropped_if_swapped", []))
            msg, guard = _llm_polish_message(cf["message"], cf, message, allowed_creator_ids=allowed_ids)
            return {
                "action": "ask_why_not",
                "assistant_message": msg,
                "plan": current_plan,
                "diff": None,
                "counterfactual": cf,
                "guard": guard,
            }

        if action == "modify_budget" and current_plan:
            new_budget = int(intent.get("budget_inr", current_plan["budget_inr"]))
            new_plan = self.planner.build_plan(
                brief=current_plan["brief"],
                budget_inr=new_budget,
                objective=current_plan["objective"],
                risk_mode=current_plan["risk_mode"],
                avoid_terms=current_plan["avoid_terms"],
                prefer_tutorial=current_plan["prefer_tutorial"],
                pinned_creators=current_plan["pinned_creators"],
                excluded_creators=current_plan["excluded_creators"],
                min_brand_fit=current_plan.get("min_brand_fit", 0.24),
                min_creators=current_plan.get("min_creators", 0),
                fee_overrides=current_plan.get("fee_overrides"),
            )
            diff = self.planner.diff_plans(current_plan, new_plan)
            s = new_plan["summary"]
            tut_note = " Preferring tutorials/reviews." if new_plan.get("prefer_tutorial") else ""
            fallback = (
                f"Re-optimized for {_format_inr(new_budget)}: spending {_format_inr(s['spent_inr'])} across "
                f"{s['creators_count']} creators ({s['total_posts']} posts) for {_short_num(s['expected_views_mid'])} "
                f"expected views (80% range {_short_num(s['expected_views_lo'])}–{_short_num(s['expected_views_hi'])}), "
                f"CPM ₹{s['blended_cpm_inr']:.0f}.{tut_note} "
                f"Change vs. previous plan: {diff['delta_views_mid']:+,} views "
                f"(dropped {len(diff['dropped'])}, added {len(diff['added'])})."
            )
            prefs = {"risk_mode": new_plan["risk_mode"], "objective": new_plan["objective"], "prefer_tutorial": new_plan["prefer_tutorial"]}
            allowed_ids = (
                {c["creator_id"] for c in new_plan.get("selected", [])}
                | {c["creator_id"] for c in current_plan.get("selected", [])}
                | set(diff.get("added", []))
                | set(diff.get("dropped", []))
            )
            msg, guard = _llm_polish_message(
                fallback, {"summary": s, "diff": diff, "active_preferences": prefs}, message, allowed_creator_ids=allowed_ids
            )
            return {
                "action": "modify_budget",
                "assistant_message": msg,
                "plan": new_plan,
                "diff": diff,
                "counterfactual": None,
                "guard": guard,
            }

        if action == "override_constraint" and current_plan:
            pinned = list(current_plan["pinned_creators"])
            excluded = list(current_plan["excluded_creators"])
            avoid = list(current_plan["avoid_terms"])
            if intent.get("pin_creator") and intent["pin_creator"] not in pinned:
                pinned.append(intent["pin_creator"])
                excluded = [x for x in excluded if x != intent["pin_creator"]]
            if intent.get("exclude_creator") and intent["exclude_creator"] not in excluded:
                excluded.append(intent["exclude_creator"])
                pinned = [x for x in pinned if x != intent["exclude_creator"]]
            if intent.get("avoid_term") and intent["avoid_term"] not in avoid:
                avoid.append(intent["avoid_term"])

            new_plan = self.planner.build_plan(
                brief=current_plan["brief"],
                budget_inr=int(intent.get("budget_inr", current_plan["budget_inr"])),
                objective=str(intent.get("objective", current_plan["objective"])),
                risk_mode=str(intent.get("risk_mode", current_plan["risk_mode"])),
                avoid_terms=avoid,
                prefer_tutorial=bool(intent.get("prefer_tutorial", current_plan["prefer_tutorial"])),
                pinned_creators=pinned,
                excluded_creators=excluded,
                min_brand_fit=current_plan.get("min_brand_fit", 0.24),
                min_creators=current_plan.get("min_creators", 0),
                fee_overrides=current_plan.get("fee_overrides"),
            )
            diff = self.planner.diff_plans(current_plan, new_plan)
            s = new_plan["summary"]
            tut_note = " Preferring tutorials/reviews." if new_plan.get("prefer_tutorial") else ""
            fallback = (
                f"Updated plan with your constraint ({s['creators_count']} creators, {_format_inr(s['spent_inr'])} spent). "
                f"Expected reach is now {_short_num(s['expected_views_mid'])} "
                f"({diff['delta_views_mid']:+,} vs. previous), CPM ₹{s['blended_cpm_inr']:.0f}.{tut_note} "
                f"{s['conflicts_count']} disagreement(s) settled."
            )
            prefs = {"risk_mode": new_plan["risk_mode"], "objective": new_plan["objective"], "prefer_tutorial": new_plan["prefer_tutorial"]}
            allowed_ids = (
                {c["creator_id"] for c in new_plan.get("selected", [])}
                | {c["creator_id"] for c in current_plan.get("selected", [])}
                | set(diff.get("added", []))
                | set(diff.get("dropped", []))
                | set(pinned)
                | set(excluded)
            )
            msg, guard = _llm_polish_message(
                fallback, {"summary": s, "diff": diff, "active_preferences": prefs}, message, allowed_creator_ids=allowed_ids
            )
            return {
                "action": "override_constraint",
                "assistant_message": msg,
                "plan": new_plan,
                "diff": diff,
                "counterfactual": None,
                "guard": guard,
            }

        # Default: create_plan
        new_plan = self.planner.build_plan(
            brief=str(intent.get("brief", message)),
            budget_inr=int(intent.get("budget_inr", 1_000_000)),
            objective=str(intent.get("objective", "balanced")),
            risk_mode=str(intent.get("risk_mode", "balanced")),
            avoid_terms=list(intent.get("avoid_terms", [])),
            prefer_tutorial=bool(intent.get("prefer_tutorial", False)),
        )
        prefs = {"risk_mode": new_plan["risk_mode"], "objective": new_plan["objective"], "prefer_tutorial": new_plan["prefer_tutorial"]}
        allowed_ids = (
            {c["creator_id"] for c in new_plan.get("selected", [])}
            | {c["creator_id"] for c in new_plan.get("what_was_given_up", [])}
            | {c["creator_id"] for c in new_plan.get("considered_and_skipped", [])}
        )
        msg, guard = _llm_polish_message(
            new_plan["thesis"],
            {"summary": new_plan["summary"], "thesis": new_plan["thesis"], "active_preferences": prefs},
            message,
            allowed_creator_ids=allowed_ids,
        )
        return {
            "action": "create_plan",
            "assistant_message": msg,
            "plan": new_plan,
            "diff": None,
            "counterfactual": None,
            "guard": guard,
        }
