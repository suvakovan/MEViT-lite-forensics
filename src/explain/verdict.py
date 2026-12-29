"""Presentation-only score interpretation and near-threshold review-band logic.

Strictly separates:
1. Raw model manipulation score (uncalibrated sigmoid output in [0, 1])
2. Validation-selected decision threshold (read dynamically from bundle)
3. Binary technical classification (FAKE if score >= threshold else REAL)
4. Presentation-only review recommendation (UX heuristic, NOT independently validated)

Never modifies binary labels, model metrics, calibration thresholds, or SQLite verdicts.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

DEFAULT_REVIEW_BAND = 0.05
REVIEW_BAND_DISCLOSURE = (
    "The +/- 5 percentage point near-threshold review band is a presentation-only UX heuristic "
    "and has not been independently statistically validated."
)
SCORE_DISCLOSURE = (
    "The Manipulation Score is an uncalibrated neural network sigmoid output, not a statistically "
    "calibrated probability of forgery. It neither proves manipulation nor guarantees authenticity."
)


def evaluate_score_presentation(
    score: float | None,
    threshold: float | None,
    *,
    verdict: str | None = None,
    review_band: float = DEFAULT_REVIEW_BAND,
) -> dict[str, Any]:
    """Compute consistent dashboard/PDF presentation metadata without changing binary verdicts."""
    if isinstance(review_band, bool) or not isinstance(review_band, Real) or not math.isfinite(float(review_band)):
        raise ValueError(f"review_band must be a finite nonnegative float, got {review_band!r}")
    band = float(review_band)
    if not (0.0 <= band <= 0.5):
        raise ValueError(f"review_band must be within [0, 0.5], got {band!r}")

    norm_verdict = str(verdict).upper() if verdict is not None else None
    if norm_verdict == "NO_FACE" or score is None:
        return {
            "binary_verdict": "NO_FACE",
            "score": None,
            "score_pct": None,
            "threshold": None,
            "threshold_pct": None,
            "review_band": band,
            "review_band_low": None,
            "review_band_high": None,
            "review_recommended": False,
            "margin_raw": None,
            "margin_pct_points": None,
            "margin_direction": None,
            "margin_text": "Not applicable (no human face detected)",
            "display_status": "NO FACE",
            "display_subtitle": "No human face detected. Analysis requires a visible human face.",
            "display_tone": "amber",
            "score_label": "Manipulation Score",
        }

    if isinstance(score, bool) or not isinstance(score, Real) or not math.isfinite(float(score)):
        raise ValueError(f"score must be a finite float in [0, 1], got {score!r}")
    s = float(score)
    if not (0.0 <= s <= 1.0):
        raise ValueError(f"score must be within [0, 1], got {s!r}")

    if threshold is None:
        # Never invent or infer a historical threshold when missing from stored records.
        if norm_verdict not in ("REAL", "FAKE"):
            raise ValueError("verdict must be REAL or FAKE when threshold is unavailable")
        return {
            "binary_verdict": norm_verdict,
            "score": s,
            "score_pct": s * 100.0,
            "threshold": None,
            "threshold_pct": None,
            "review_band": band,
            "review_band_low": None,
            "review_band_high": None,
            "review_recommended": False,
            "margin_raw": None,
            "margin_pct_points": None,
            "margin_direction": None,
            "margin_text": "Threshold not recorded for this historical scan",
            "display_status": norm_verdict,
            "display_subtitle": "Historical record; decision threshold was not stored.",
            "display_tone": "red" if norm_verdict == "FAKE" else "green",
            "score_label": "Manipulation Score",
        }

    if isinstance(threshold, bool) or not isinstance(threshold, Real) or not math.isfinite(float(threshold)):
        raise ValueError(f"threshold must be a finite float strictly in (0, 1), got {threshold!r}")
    t = float(threshold)
    if not (0.0 < t < 1.0):
        raise ValueError(f"threshold must be strictly within (0, 1), got {t!r}")

    # Binary classifier decision rule is locked: FAKE if score >= threshold else REAL.
    binary_verdict = "FAKE" if s >= t else "REAL"
    diff = s - t
    margin_pp = abs(diff) * 100.0
    if abs(diff) <= 1e-12:
        direction = "at"
        margin_text = "At decision threshold (0.00 percentage points)"
    elif diff > 0.0:
        direction = "above"
        margin_text = f"{margin_pp:.2f} percentage points above"
    else:
        direction = "below"
        margin_text = f"{margin_pp:.2f} percentage points below"

    review_recommended = bool(abs(diff) <= band + 1e-12)
    band_low = max(0.0, t - band)
    band_high = min(1.0, t + band)

    if review_recommended:
        display_status = "REVIEW RECOMMENDED"
        display_subtitle = "Close to decision threshold"
        display_tone = "amber"
    elif binary_verdict == "FAKE":
        display_status = "ELEVATED RISK (FAKE)"
        display_subtitle = "Above decision threshold — model estimate, not confirmed manipulation"
        display_tone = "red"
    else:
        display_status = "LOW RISK (REAL)"
        display_subtitle = "Below decision threshold — model estimate, not guaranteed authenticity"
        display_tone = "green"

    return {
        "binary_verdict": binary_verdict,
        "score": s,
        "score_pct": s * 100.0,
        "threshold": t,
        "threshold_pct": t * 100.0,
        "review_band": band,
        "review_band_low": band_low,
        "review_band_high": band_high,
        "review_recommended": review_recommended,
        "margin_raw": diff,
        "margin_pct_points": margin_pp,
        "margin_direction": direction,
        "margin_text": margin_text,
        "display_status": display_status,
        "display_subtitle": display_subtitle,
        "display_tone": display_tone,
        "score_label": "Manipulation Score",
    }
