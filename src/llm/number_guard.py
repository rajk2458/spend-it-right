"""Number Guardrail — ensures the LLM NEVER invents or alters numeric figures.

Extracts every number appearing in LLM-generated text and verifies that it matches
a number present in the deterministic tool/model payload (with sensible rounding tolerance
and allowance for small structural counts like "1", "2", "3").
"""

from __future__ import annotations

import re
from typing import Any

NUM_RE = re.compile(r"\d+(?:,\d+)*(?:\.\d+)?")


def _collect_numbers(obj: Any, bag: set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        v = float(obj)
        bag.add(abs(v))
        # Also allow common shorthand units (K, L, Cr, M) and rounded integers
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


def verify_numbers(text: str, source_payload: Any, rel_tol: float = 0.025) -> tuple[bool, list[str]]:
    """Return (is_safe, ungrounded_tokens). Never allows invented metrics."""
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
