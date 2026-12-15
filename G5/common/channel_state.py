
from __future__ import annotations

import json
from pathlib import Path


def write_state(path: Path, *, t_s: float, phase: str, publish_allowed: bool, mission_index: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "t_s": t_s,
        "phase": phase,
        "publish_allowed": publish_allowed,
        "mission_index": mission_index,
    }
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    temporary.replace(path)


def read_state(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
