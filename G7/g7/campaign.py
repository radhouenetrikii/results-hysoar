
from __future__ import annotations

import copy
import csv
import hashlib
from pathlib import Path
from typing import Any

import yaml

from g7.freeze import DEFAULT_FREEZE, ROOT, load_freeze, operator_params_from_freeze, thermal_command_deg

EXP_ROOT = Path("/home/radhouene/Documents/results_vf/experiments/G7")
ACTIVE_FREEZE = EXP_ROOT / ".freeze_active.yaml"

SCRIPT_PATHS = (
    ROOT / "g7/flight.py",
    ROOT / "g7/extract_ulog.py",
    ROOT / "g7/campaign.py",
    ROOT / "g7/freeze.py",
    ROOT / "g7/soaring_bridge.py",
    ROOT / "campaign_run_all.sh",
    ROOT / "run.sh",
    ROOT / "common/env.sh",
    ROOT / "freeze.yaml",
)

_INFRA_MARKERS = (
    "stalled",
    "status=none",
    "infrastructure",
    "no gps",
    "connection",
    "mavsdk",
    "param_invalid",
    "readback non-finite",
    "refuse non-finite",
)

_FUNCTIONAL_MARKERS = (
    "not admitted",
    "admission refused",
    "thermal not active",
    "natural_exit_before_inject",
    "exit/latch",
    "functional",
)


def block_tag(block_id: str) -> str:
    return str(block_id).replace("-", "").replace("_", "").upper()


def _mitigation_enabled(freeze: dict[str, Any]) -> bool:
    mit = freeze.get("mitigation_s1") or {}
    return bool(mit.get("enabled"))


def _round_or_none(value: Any, nd: int = 3) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), nd)
    except (TypeError, ValueError):
        return None


def scripts_fingerprint() -> str:
    digest = hashlib.sha256()
    for path in SCRIPT_PATHS:
        digest.update(str(path.name).encode())
        if path.is_file():
            digest.update(path.read_bytes())
        else:
            digest.update(b"missing")
    return digest.hexdigest()[:16]


def cohort_fingerprint(freeze: dict[str, Any]) -> tuple:
    mit = freeze.get("mitigation_s1") or {}
    block = str(mit.get("campaign_block") or mit.get("campaign_id") or "")
    params = freeze.get("resolved_operator_params") or operator_params_from_freeze(freeze)
    params_key = tuple(
        (name, _round_or_none(params[name], 3))
        for name in sorted(params.keys())
    )
    return (
        bool(mit.get("enabled")),
        block,
        params_key,
        _round_or_none(thermal_command_deg(freeze), 1),
        _round_or_none(freeze.get("fail_s"), 3),
        _round_or_none(freeze.get("injection_short_s"), 3),
        _round_or_none(freeze.get("injection_long_s"), 3),
        _round_or_none(freeze.get("injection_marg"), 3),
        str(freeze.get("firmware_head") or ""),
        str(freeze.get("firmware_note") or ""),
        str(freeze.get("firmware_tree") or ""),
        str(freeze.get("scripts_sha16") or scripts_fingerprint()),
        bool(freeze.get("pilot_use_candidates")),
    )


_mitigation_fingerprint = cohort_fingerprint


def run_is_complete(run_dir: Path) -> bool:
    if not (run_dir / "flight.ulg").is_file():
        return False
    if not (run_dir / "metrics.yaml").is_file():
        return False
    events = run_dir / "g7_events.csv"
    if not events.is_file():
        return False
    try:
        rows = list(csv.DictReader(events.open(encoding="utf-8")))
    except OSError:
        return False
    return any(row.get("event") == "pilot_done" for row in rows)


def _pilot_error_detail(rows: list[dict]) -> str:
    for row in rows:
        if row.get("event") == "pilot_error":
            return str(row.get("detail") or "")
    return ""


def classify_run(run_dir: Path) -> str:
    if not run_dir.is_dir():
        return "unknown"
    events_path = run_dir / "g7_events.csv"
    has_ulog = (run_dir / "flight.ulg").is_file()
    has_metrics = (run_dir / "metrics.yaml").is_file()
    if not events_path.is_file():
        return "infrastructure" if not has_ulog else "incomplete"
    try:
        rows = list(csv.DictReader(events_path.open(encoding="utf-8")))
    except OSError:
        return "infrastructure"
    events = {row.get("event") for row in rows}
    detail = _pilot_error_detail(rows).lower()

    if "natural_exit_before_inject" in events:
        return "functional_result" if has_ulog else "incomplete"

    if "pilot_error" in events and "pilot_done" not in events:
        infra_hit = any(m in detail for m in _INFRA_MARKERS)
        functional_hit = any(m in detail for m in _FUNCTIONAL_MARKERS)
        if has_ulog and (functional_hit or "not admitted" in detail or "thermal not active" in detail):
            return "functional_result"
        if infra_hit or not has_ulog:
            return "infrastructure"
        return "incomplete"

    if not (has_ulog and has_metrics and "pilot_done" in events):
        return "incomplete"

    if has_metrics:
        text = (run_dir / "metrics.yaml").read_text(encoding="utf-8")
        for key in ("long_t_detect_us:", "t_detect_us:", "pre_inject_t_detect_us:"):
            line = next((ln for ln in text.splitlines() if ln.startswith(key)), "")
            val = line.split(":", 1)[-1].strip() if line else ""
            if val and val not in {"", "null", "None"}:
                return "functional_result"
    return "complete"


def run_is_counted(run_dir: Path) -> bool:
    return classify_run(run_dir) in {"complete", "functional_result"}


def run_matches_current_freeze(run_dir: Path, freeze: dict[str, Any]) -> bool:
    copied = run_dir / "freeze.yaml"
    if not copied.is_file():
        return not _mitigation_enabled(freeze)
    try:
        data = yaml.safe_load(copied.open()) or {}
    except (OSError, yaml.YAMLError):
        return False
    return cohort_fingerprint(data) == cohort_fingerprint(freeze)


def list_counted_runs(
    pilot_or_tag: str,
    freeze: dict[str, Any] | None = None,
) -> list[Path]:
    freeze = freeze if freeze is not None else load_freeze(DEFAULT_FREEZE)
    tag = block_tag(pilot_or_tag)
    prefix = f"G7_SITL_{tag}_"
    return sorted(
        p
        for p in EXP_ROOT.glob(f"{prefix}*")
        if p.is_dir() and run_is_counted(p) and run_matches_current_freeze(p, freeze)
    )


def list_complete_runs(
    pilot_or_tag: str,
    freeze: dict[str, Any] | None = None,
) -> list[Path]:
    freeze = freeze if freeze is not None else load_freeze(DEFAULT_FREEZE)
    tag = block_tag(pilot_or_tag)
    prefix = f"G7_SITL_{tag}_"
    return sorted(
        p
        for p in EXP_ROOT.glob(f"{prefix}*")
        if p.is_dir() and run_is_complete(p) and run_matches_current_freeze(p, freeze)
    )


def campaign_blocks(freeze: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    freeze = freeze if freeze is not None else load_freeze(DEFAULT_FREEZE)
    camp = freeze.get("campaign") or {}
    blocks = camp.get("blocks")
    if blocks:
        out = []
        for raw in blocks:
            block = dict(raw)
            block["id"] = str(block.get("id") or block["pilot"])
            block["pilot"] = str(block["pilot"]).upper()
            block["reps"] = int(block.get("reps", camp.get("repetitions", 5)))
            out.append(block)
        return out

    reps = int(camp.get("repetitions", 5))
    finales = [str(x).upper() for x in (camp.get("finales") or ["S1", "S2", "S3"])]
    return [{"id": p, "pilot": p, "reps": reps} for p in finales]


def campaign_plan(freeze: dict[str, Any] | None = None) -> dict[str, Any]:
    freeze = freeze if freeze is not None else load_freeze(DEFAULT_FREEZE)
    blocks = campaign_blocks(freeze)
    return {
        "blocks": blocks,
        "total_vols": sum(int(b["reps"]) for b in blocks),
        "mitigation": _mitigation_enabled(freeze),
        "finales": [b["pilot"] for b in blocks],
        "repetitions": blocks[0]["reps"] if blocks else 5,
        "fingerprint": cohort_fingerprint(freeze),
    }


def materialize_block_freeze(base: dict[str, Any], block: dict[str, Any]) -> dict[str, Any]:
    data = copy.deepcopy(base)
    mit = dict(data.get("mitigation_s1") or {})
    mit["enabled"] = True
    mit["campaign_block"] = str(block["id"])
    for key in ("thermal_bank_deg", "entry_eas_m_s", "glide_airspd_m_s", "thermal_command_deg"):
        if key in block and block[key] is not None:
            mit[key] = float(block[key])
    mit.setdefault("thermal_bank_deg", float((base.get("mitigation_s1") or {}).get("thermal_bank_deg", 40.0)))
    mit.setdefault("entry_eas_m_s", float((base.get("mitigation_s1") or {}).get("entry_eas_m_s", 13.0)))
    mit.setdefault("glide_airspd_m_s", float((base.get("mitigation_s1") or {}).get("glide_airspd_m_s", 12.0)))
    mit.setdefault("thermal_command_deg", float(base.get("thermal_command_deg", 45.0)))
    data["mitigation_s1"] = mit
    data["resolved_operator_params"] = operator_params_from_freeze(data)
    data["resolved_thermal_command_deg"] = thermal_command_deg(data)
    data["scripts_sha16"] = scripts_fingerprint()
    return data


def write_active_freeze(
    block: dict[str, Any] | None = None,
    base_path: Path | None = None,
    *,
    pilot_use_candidates: bool = False,
) -> Path:
    base = load_freeze(base_path or DEFAULT_FREEZE)
    if block is None:
        data = copy.deepcopy(base)
        data["resolved_operator_params"] = operator_params_from_freeze(data)
        data["resolved_thermal_command_deg"] = thermal_command_deg(data)
        data["scripts_sha16"] = scripts_fingerprint()
    else:
        data = materialize_block_freeze(base, block)
    if pilot_use_candidates:
        data["pilot_use_candidates"] = True
    EXP_ROOT.mkdir(parents=True, exist_ok=True)
    with ACTIVE_FREEZE.open("w") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)
    return ACTIVE_FREEZE


def freeze_for_block_count(block: dict[str, Any], base: dict[str, Any] | None = None) -> dict[str, Any]:
    base = base if base is not None else load_freeze(DEFAULT_FREEZE)
    block_id = str(block["id"])
    if ACTIVE_FREEZE.is_file():
        try:
            data = load_freeze(ACTIVE_FREEZE)
        except (OSError, RuntimeError):
            data = None
        if data is not None:
            mit = data.get("mitigation_s1") or {}
            if str(mit.get("campaign_block") or "") == block_id:
                return data
    return materialize_block_freeze(base, block)


def remaining_reps_for_block(block: dict[str, Any], freeze: dict[str, Any] | None = None) -> int:
    base = freeze if freeze is not None else load_freeze(DEFAULT_FREEZE)
    active = freeze_for_block_count(block, base)
    have = len(list_counted_runs(block_tag(block["id"]), active))
    return max(0, int(block["reps"]) - have)
