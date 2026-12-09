
from __future__ import annotations

import hashlib
import json
from typing import Any


def build_fingerprint(config: dict[str, Any]) -> str:
    """
    Build a deterministic SHA-256 fingerprint
    from an experiment configuration.
    """
    canonical_config = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )

    return hashlib.sha256(
        canonical_config.encode("utf-8")
    ).hexdigest()
