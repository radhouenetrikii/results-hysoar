
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path("/home/radhouene/Documents/results_vf/G7")
DEFAULT_FREEZE = ROOT / "freeze.yaml"

OPERATOR_PARAMS = {
    "FW_AIRSPD_STALL": 8.0,
    "FW_AIRSPD_MIN": 10.0,
    "FW_AIRSPD_MAX": 20.0,
    "FW_AIRSPD_TRIM": 15.0,
    "FW_SOAR_V_MARG": 1.10,
    "FW_THERMAL_BANK": 40.0,
    "FW_R_LIM": 50.0,
    "FW_ALT_MIN": 70.0,
    "FW_ALT_HYST": 5.0,
    "FW_GLIDE_AIRSPD": 12.0,
    "FW_SOAR_V_ENT": 0.0,
}

DEFAULT_FAIL_S = 0.7
THERMAL_COMMAND_DEG = 45.0
THERMAL_HOLD_S = 60.0
OFF_MOTORIZED_S = 20.0
MARG_HIGH = 1.50
MARG_NOMINAL = 1.10


def load_freeze(path: Path | None = None) -> dict[str, Any]:
    freeze_path = path or DEFAULT_FREEZE
    with freeze_path.open() as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise RuntimeError(f"invalid freeze file: {freeze_path}")
    return data


def operator_params_from_freeze(freeze: dict[str, Any]) -> dict[str, float]:
    params = dict(OPERATOR_PARAMS)
    op = freeze.get("operator") or {}
    mapping = {
        "stall_eas_m_s": "FW_AIRSPD_STALL",
        "airspd_min_m_s": "FW_AIRSPD_MIN",
        "airspd_max_m_s": "FW_AIRSPD_MAX",
        "airspd_trim_m_s": "FW_AIRSPD_TRIM",
        "soar_v_marg": "FW_SOAR_V_MARG",
        "thermal_bank_deg": "FW_THERMAL_BANK",
        "roll_lim_deg": "FW_R_LIM",
        "alt_min_m": "FW_ALT_MIN",
        "alt_hyst_m": "FW_ALT_HYST",
        "glide_airspd_m_s": "FW_GLIDE_AIRSPD",
        "entry_eas_m_s": "FW_SOAR_V_ENT",
    }
    for key, pname in mapping.items():
        if key in op and op[key] is not None:
            params[pname] = float(op[key])

    mit = freeze.get("mitigation_s1") or {}
    if mit.get("enabled"):
        if mit.get("thermal_bank_deg") is not None:
            params["FW_THERMAL_BANK"] = float(mit["thermal_bank_deg"])
        if mit.get("glide_airspd_m_s") is not None:
            params["FW_GLIDE_AIRSPD"] = float(mit["glide_airspd_m_s"])
        if mit.get("entry_eas_m_s") is not None:
            params["FW_SOAR_V_ENT"] = float(mit["entry_eas_m_s"])
    return params


def thermal_command_deg(freeze: dict[str, Any]) -> float:
    mit = freeze.get("mitigation_s1") or {}
    if mit.get("enabled") and mit.get("thermal_command_deg") is not None:
        return float(mit["thermal_command_deg"])
    if freeze.get("thermal_command_deg") is not None:
        return float(freeze["thermal_command_deg"])
    return float(THERMAL_COMMAND_DEG)


def injection_for(pilot: str, freeze: dict[str, Any]) -> dict[str, float]:
    candidates = freeze.get("candidates") or {}
    prefer_candidates = bool(freeze.get("pilot_use_candidates"))
    if prefer_candidates and pilot in candidates:
        row = candidates[pilot]
        return {
            "fail_s": float(row["fail_s"]),
            "injection_short_s": float(row["injection_short_s"]),
            "injection_long_s": float(row["injection_long_s"]),
            "injection_marg": float(row["injection_marg"]),
        }
    if freeze.get("frozen") and freeze.get("fail_s") is not None:
        return {
            "fail_s": float(freeze["fail_s"]),
            "injection_short_s": float(freeze["injection_short_s"]),
            "injection_long_s": float(freeze["injection_long_s"]),
            "injection_marg": float(freeze["injection_marg"]),
        }
    if pilot in candidates:
        row = candidates[pilot]
        return {
            "fail_s": float(row["fail_s"]),
            "injection_short_s": float(row["injection_short_s"]),
            "injection_long_s": float(row["injection_long_s"]),
            "injection_marg": float(row["injection_marg"]),
        }
    raise KeyError(f"no injection config for {pilot}")
