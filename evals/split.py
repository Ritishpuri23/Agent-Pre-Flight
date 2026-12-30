"""A fixed tune / held-out split of the golden cases.

Prompt and ranking changes are made by looking at tune-set failures only; accuracy claims use held-out.
The split is a hash of the incident id, so it never depends on file order or on results.
"""

from __future__ import annotations

import hashlib
from typing import Literal


def split_of(incident_id: str) -> Literal["tune", "heldout"]:
    return "tune" if hashlib.sha256(incident_id.encode()).digest()[0] % 2 == 0 else "heldout"
