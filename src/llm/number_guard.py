"""Numerical & Claim Safety Guardrail.

1. Extracts every number appearing in LLM-generated text and verifies it matches
   a structured backend payload value (within rounding tolerance).
2. Validates that every referenced anonymized creator ID (C-XXXX) exists in the
   allowed structured set.
3. Flags unsupported guarantee, certainty, or fraud-accusation claims.

SCOPE DISCLOSURE:
This guard verifies numeric tokens, creator IDs, and known unsupported claim patterns
against the structured JSON payload. It does NOT guarantee zero hallucinations across
all open-ended prose, tone, or semantic interpretation.
"""

from __future__ import annotations

import re
from typing import Any

NUM_RE = re.compile(r"\d+(?:,\d+)*(?:\.\d+)?")
CREATOR_ID_RE = re.compile(r"\bC-\d{4}\b", re.IGNORECASE)

UNSUPPORTED_CLAIM_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("guarantee_claim", re.compile(r"\b(?:guaranteed?|will definitely achieve|100%\s*certain|zero[\s-]*risk|risk[\s-]*free|cannot fail|assured\s+(?:views|reach|roi|return))\b", re.IGNORECASE)),
    ("fraud_accusation", re.compile(r"\b(?:confirmed\s+bot|definitely\s+(?:a\s+)?(?:fraud|scam|fake)|proven\s+(?:bot|fake\s+followers)|is\s+a\s+scammer|fake\s+followers\s+confirmed)\b", re.IGNORECASE)),
    ("audience_fact_claim", re.compile(r"\b(?:real\s+audience\s+(?:age|gender|income)|verified\s+demographics|exact\s+buyer\s+intent)\b", re.IGNORECASE)),
    ("zero_hallucination_claim", re.compile(r"\b(?:zero\s+hallucinations?|completely\s+hallucination[\s-]*free)\b", re.IGNORECASE)),
]

VERIFICATION_SCOPE = (
    "Checks numeric figures (with rounding tolerance), C-XXXX creator identifiers, "
    "and regex patterns for guarantee/fraud/demographic-overclaim phrases against "
    "structured backend JSON. Does not verify arbitrary qualitative phrasing."
)


def _collect_numbers(obj: Any, bag: set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        v = float(obj)
        bag.add(abs(v))
        for div in (1.0, 1e3, 1e5, 1e6, 1e7):
            scaled = abs(v) / div
            bag.add(round(scaled, 0))
            bag.add(round(scaled, 1))
            bag.add(round(scaled, 2))
    elif isinstance(obj, dict):
        for val in obj.values():
            _collect_numbers(val, bag)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_numbers(item, bag)
    elif isinstance(obj, str):
        for m in NUM_RE.findall(obj):
            try:
                bag.add(abs(float(m.replace(",", ""))))
            except ValueError:
                pass


def _collect_creator_ids(obj: Any, ids: set[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("creator_id", "target_creator_id") and isinstance(v, str):
                for m in CREATOR_ID_RE.findall(v):
                    ids.add(m.upper())
            else:
                _collect_creator_ids(v, ids)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_creator_ids(item, ids)
    elif isinstance(obj, str):
        for m in CREATOR_ID_RE.findall(obj):
            ids.add(m.upper())


def verify_numbers(text: str, source_payload: Any, rel_tol: float = 0.025) -> tuple[bool, list[str]]:
    """Backward-compatible helper returning (is_safe, ungrounded_tokens)."""
    allowed: set[float] = set()
    _collect_numbers(source_payload, allowed)
    # Structural English numerals matched EXACTLY (never with fuzzy tolerance!)
    exact_structural = {0.0, 1.0, 2.0, 3.0, 4.0, 10.0, 15.0, 80.0, 100.0}

    ungrounded: list[str] = []
    for raw in NUM_RE.findall(text):
        cleaned = raw.replace(",", "")
        try:
            val = abs(float(cleaned))
        except ValueError:
            continue
        if val in exact_structural:
            continue
        if any(abs(val - a) <= max(0.06, rel_tol * max(abs(a), 1.0)) for a in allowed):
            continue
        ungrounded.append(raw)

    return (len(ungrounded) == 0), ungrounded


def verify_reply_safety(
    text: str,
    source_payload: Any,
    allowed_creator_ids: set[str] | list[str] | None = None,
    rel_tol: float = 0.025,
) -> dict[str, Any]:
    """Comprehensive Phase 6 check: numbers + creator IDs + unsupported claims."""
    num_ok, ungrounded = verify_numbers(text, source_payload, rel_tol=rel_tol)

    known_ids: set[str] = set()
    _collect_creator_ids(source_payload, known_ids)
    if allowed_creator_ids:
        known_ids.update(str(c).upper() for c in allowed_creator_ids)

    referenced_ids = [m.upper() for m in CREATOR_ID_RE.findall(text)]
    unknown_ids = sorted({cid for cid in referenced_ids if cid not in known_ids}) if known_ids else sorted(set(referenced_ids))

    unsupported_claims: list[str] = []
    for label, pat in UNSUPPORTED_CLAIM_PATTERNS:
        m = pat.search(text)
        if m:
            unsupported_claims.append(f"{label}: '{m.group(0)}'")

    is_safe = num_ok and len(unknown_ids) == 0 and len(unsupported_claims) == 0
    return {
        "is_safe": is_safe,
        "number_guard_passed": num_ok,
        "ungrounded_numbers": ungrounded,
        "unknown_creator_ids": unknown_ids,
        "unsupported_claims": unsupported_claims,
        "checked_creator_ids_count": len(set(referenced_ids)),
        "verification_scope": VERIFICATION_SCOPE,
    }
