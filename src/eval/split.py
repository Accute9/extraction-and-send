"""Deterministic calibration/test split.

Thresholds must be picked on one set and reported on a disjoint one, or the
reported numbers are just measuring how well the threshold fits the data it
was tuned on. Hash-based rather than shuffle-based so it doesn't require
loading the whole email list to know where one email falls, and is stable
even if more emails are added later.
"""

from __future__ import annotations

import hashlib


def split_for(email_id: str, seed: int, calibration_frac: float = 0.4) -> str:
    digest = hashlib.sha256(f"{seed}:{email_id}".encode()).hexdigest()
    frac = int(digest[:8], 16) / 0xFFFFFFFF
    return "calibration" if frac < calibration_frac else "test"
