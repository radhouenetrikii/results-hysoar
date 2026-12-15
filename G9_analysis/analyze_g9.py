#!/usr/bin/env python3

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from pyulog import ULog


TOPICS = [
    "actuator_motors", "airspeed_validated", "autosoaring_control", "autosoaring_status",
    "mission_result", "offboard_control_mode", "vehicle_attitude",
    "vehicle_attitude_setpoint", "vehicle_local_position", "vehicle_status",
]
REQUIRED = ("flight.ulg", "sensors_timeseries.csv", "sensors_cpu_timeseries.csv", "events.json")
V1_PHASES = {
    "hysoar": {"MISSION": "motorise", "THERMAL": "thermique", "POWERED_RECLIMB": "remontee",
               "GLIDE": "plane"},
    "offboard": {"OFFBOARD": "motorise", "OFFBOARD_THERMAL": "thermique",
                 "POWERED_RECLIMB": "remontee", "OFFBOARD_GLIDE": "plane"},
}
CPU = ["cpu_mission_pct", "cpu_mavlink_pct", "cpu_mavsdk_pct", "cpu_xrce_pct",
       "cpu_pile_complete_pct"]


def seconds(data):
    return data["timestamp"] / 1e6


def held_state(t, v, query):
    return v[np.clip(np.searchsorted(t, query, side="right") - 1, 0, len(t) - 1)]


def fractions(t, v, start, end, codes):
    edges = np.r_[start, t[(t > start) & (t < end)], end]
    states = held_state(t, v, edges[:-1])
    return [100 * float(np.diff(edges)[states == k].sum()) / (end - start) for k in codes]


def first_thrust(data, start, end):
    t = seconds(data)
    window = (t >= start) & (t < end)
    t, thrust = t[window], data["thrust_body[0]"][window]
    high = np.flatnonzero(thrust > 0.05)
    for block in np.split(high, np.where(np.diff(high) != 1)[0] + 1):
        if block.size and t[block[-1]] - t[block[0]] >= 0.2:
            return float(t[block[0]])
    return None


def save(path, records):
    pd.DataFrame(records).to_csv(path, index=False, float_format="%.8g")


def analyze(root, out):
    audit, v1, v2, v3, traces, gaps = [], [], [], [], [], []
    v1_traces, v2_traces = [], []
    seen = set()
    for f in sorted(root.rglob("metadata.yaml")):
        d = f.parent
        if not re.fullmatch(r"V[1-4]_.+_\d+", d.name):
            continue
        rec = {"run": d.name, "path": str(d.relative_to(root))}
        meta = yaml.safe_load(f.read_text())
        rec.update(volet=meta["volet"], arch=meta["arch"],
                   scenario_complete=meta.get("scenario_complete"), valid=meta.get("valid"))
        missing = [k for k in REQUIRED if not (d / k).is_file() or not (d / k).stat().st_size]
        rec["missing"] = "; ".join(missing)
        audit.append(rec)
        if missing:
            continue
        assert d.name not in seen, d.name
        seen.add(d.name)
        events = json.loads((d / "events.json").read_text())
        rec["sha256_ulog"] = hashlib.sha256((d / "flight.ulg").read_bytes()).hexdigest()
        u = ULog(str(d / "flight.ulg"), TOPICS)
        data = {x.name: x.data for x in u.data_list if x.multi_id == 0}
        rec["ulog_duration_s"] = (u.last_timestamp - u.start_timestamp) / 1e6
        rec["logger_dropouts"] = len(u.dropouts)
        rec["firmware"] = u.msg_info_dict.get("ver_sw")
        for key in ("COM_OF_LOSS_T", "COM_OBL_RC_ACT", "FW_ALT_MIN", "FW_ALT_MAX", "SIH_ACT_OUT"):
            rec[key] = u.initial_parameters.get(key)
        power = pd.read_csv(d / "sensors_timeseries.csv")
        cpu = pd.read_csv(d / "sensors_cpu_timeseries.csv")
        rec["power_rows"] = len(power)
        rec["cpu_rows"] = len(cpu)
        if meta["volet"] == "V1":
            alt_events = {e["name"]: e for e in events}
            phases = pd.read_csv(d / "sensors_by_mode.csv").set_index("mode")
            for mode, phase in V1_PHASES[meta["arch"]].items():
                p, c = power[power["mode"] == mode], cpu[cpu["mode"] == mode]
                assert len(p) and len(c), (d, mode)
                columns = ["pi_power_W", "fc_power_W", "total_power_W"]
                v1.append({"run": d.name, "arch": meta["arch"], "phase": phase,
                           "duration_s": phases.loc[mode, "duration_s"],
                           **p[columns].mean().to_dict(), **c[CPU].mean().to_dict(),
                           "router_pid_samples": int(c["pids_mavlink"].notna().sum()),
                           "entry_relative_altitude_m": alt_events.get(
                               {"thermique": "thermal_entry", "plane": "glide_entry"}.get(phase),
                               {}).get("relative_altitude_m"),
                           "glide_end_reason": alt_events.get("glide_end", {}).get("reason")})
            v1_traces.append(power[["t_s", "mode", "pi_power_W", "fc_power_W",
                                    "total_power_W", "cpu_pile_complete_pct"]]
                             .assign(run=d.name, arch=meta["arch"]))
            status = data["autosoaring_status"]
            rec["effective_thermal_samples"] = int(np.sum(status["soaring_mode_effective"] == 3))
            rec["effective_glide_samples"] = int(np.sum(status["soaring_mode_effective"] == 1))
            continue
        if meta["volet"] not in ("V2", "V3"):
            continue
        offboard = meta["arch"] == "offboard"
        stream = data["offboard_control_mode" if offboard else "autosoaring_control"]
        t_stream = seconds(stream)
        matches = [m.timestamp / 1e6 for m in u.logged_messages if
                   ("[failsafe] Failsafe activated" in m.message if offboard else
                    "companion silent >2 s" in m.message)]
        markers = [e for e in events if e["name"] == ("DDS_SILENCE" if meta["volet"] == "V2"
                                                    else "LINK_LOSS")]
        loss = []
        for t in matches:
            i = np.searchsorted(t_stream, t, side="left") - 1
            if i < 0:
                continue
            last = t_stream[i]
            delay = t - last
            if not ((0.8 <= delay <= 1.6) if offboard else (1.7 <= delay <= 2.4)):
                continue
            resume = t_stream[i + 1] if i + 1 < len(t_stream) else float("inf")
            loss.append((last, t, resume))
        rec.update(host_loss_count=len(markers), px4_loss_count=len(loss))
        if meta["volet"] == "V2":
            expected = [10, 20, 30, 40]
            assert [e["event"] for e in markers] == [1, 2, 3, 4], d
            assert len(loss) == len(expected), (d, loss)
            host_spacing = np.diff([e["t_host_s"] for e in markers])
            assert np.max(np.abs(np.diff([t[0] for t in loss]) - host_spacing)) < 1, d
            for event, dwell, (last, detected, resume) in zip(markers, expected, loss):
                thrust = first_thrust(data["vehicle_attitude_setpoint"], detected, resume)
                v2.append({"run": d.name, "dwell_s": dwell, "last_command_px4_s": last,
                           "detection_px4_s": detected, "watchdog_s": detected - last,
                           "thrust_delay_s": None if thrust is None else thrust - last,
                           "ramp_after_watchdog_s": None if thrust is None else thrust - detected,
                           "event": event["event"]})
            origin = loss[0][0]
            t = np.arange(-15, loss[-1][2] - origin + 15, 0.05)
            q = origin + t
            st, a = data["autosoaring_status"], data["vehicle_attitude_setpoint"]
            av, pos = data["airspeed_validated"], data["vehicle_local_position"]
            i = np.clip(np.searchsorted(t_stream, q, side="right") - 1, 0, None)
            v2_traces.append(pd.DataFrame({
                "run": d.name, "t_s": t, "stream_age_s": q - t_stream[i],
                "watchdog": held_state(seconds(st), st["source"], q) == 1,
                "soaring_mode": held_state(seconds(st), st["soaring_mode_effective"], q),
                "thrust_cmd": held_state(seconds(a), a["thrust_body[0]"], q),
                "cas_m_s": held_state(seconds(av), av["calibrated_airspeed_m_s"], q),
                "alt_local_m": -held_state(seconds(pos), pos["z"], q),
            }))
            continue
        pattern = markers[0]["pattern"]
        assert len(markers) == (1 if pattern == "S1" else 6), d
        assert loss, d
        start = loss[0][0]
        host_spacing = np.asarray([e["t_host_s"] - markers[0]["t_host_s"] for e in markers])
        controller_spacing = np.asarray([t[0] - start for t in loss])
        rec["loss_alignment_error_s"] = max(min(abs(host_spacing - x)) for x in controller_spacing)
        end = min(start + 30, u.last_timestamp / 1e6)
        for i, (last, detected, resume) in enumerate(loss, 1):
            gaps.append({"run": d.name, "event": i, "last_rx_s": last - start,
                         "detected_s": detected - start,
                         "resume_rx_s": resume - start if np.isfinite(resume) else None})
        s = data["vehicle_status"]
        changed = np.r_[True, np.diff(s["nav_state"].astype(int)) != 0]
        nt, nv = s["nav_state_timestamp"][changed] / 1e6, s["nav_state"][changed]
        mission_pct, hold_pct, offboard_pct = fractions(nt, nv, start, end, (3, 4, 14))
        seq = data["mission_result"]
        seq_start, seq_end = held_state(seconds(seq), seq["seq_current"], (start, end))
        av = data["airspeed_validated"]
        air = av["calibrated_airspeed_m_s"][(seconds(av) >= start) & (seconds(av) < end)]
        att = data["vehicle_attitude"]
        ix = (seconds(att) >= start) & (seconds(att) < end)
        w, x, y, z = [att[f"q[{i}]"][ix] for i in range(4)]
        roll = np.rad2deg(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x*x + y*y)))
        config = "Offboard" if offboard else ("HySoar thermique" if "thermal" in d.name
                                              else "HySoar plané")
        target_mode = 4 if offboard else 3
        active = (nt >= loss[0][1] - .12) & (nt < end) & (nv == target_mode)
        recovery_mode_time = (start if held_state(nt, nv, loss[0][1]) == target_mode
                              and mission_pct > 99.99 else
                              (float(nt[active][0]) if np.any(active) else None))
        thrust = first_thrust(data["vehicle_attitude_setpoint"], loss[0][1],
                              min(end, loss[0][2]))
        row = {"run": d.name, "config": config, "pattern": pattern, "window_s": end - start,
               "detected_events": len(loss), "scheduled_events": len(markers),
               "first_detection_s": loss[0][1] - start,
               "first_recovery_mode_s": None if recovery_mode_time is None
               else recovery_mode_time - start,
               "first_recovery_thrust_s": None if thrust is None else thrust - start,
               "mode_changes": int(np.sum((nt > start) & (nt < end))),
               "auto_mission_pct": mission_pct, "auto_loiter_pct": hold_pct,
               "offboard_pct": offboard_pct, "cas_min_m_s": np.nanmin(air),
               "roll_abs_max_deg": np.nanmax(np.abs(roll)), "seq_start": seq_start,
               "seq_end": seq_end, "seq_progress": bool(seq_end > seq_start),
               "reentry_offboard": bool(np.any((nt > loss[0][1]) & (nt < end) & (nv == 14))),
               "window_complete": bool(end >= start + 30)}
        v3.append(row)
        t = np.r_[np.arange(-5, end - start, 0.1), end - start]
        q = start + t
        a = data["vehicle_attitude_setpoint"]
        st = data["autosoaring_status"]
        pos = data["vehicle_local_position"]
        trace = pd.DataFrame({
            "run": d.name, "t_s": t, "nav_state": held_state(nt, nv, q),
            "thrust_cmd": held_state(seconds(a), a["thrust_body[0]"], q),
            "cas_m_s": held_state(seconds(av), av["calibrated_airspeed_m_s"], q),
            "alt_local_m": -held_state(seconds(pos), pos["z"], q),
            "mission_seq": held_state(seconds(seq), seq["seq_current"], q),
            "soaring_mode": held_state(seconds(st), st["soaring_mode_effective"], q),
        })
        traces.append(trace)
    for name, rows in (("inventaire", audit), ("v1_phases", v1), ("v2_coupures", v2),
                       ("v3_fenetres", v3), ("v3_coupures", gaps)):
        save(out / f"{name}.csv", rows)
    for name, frames in (("v1_chronologies", v1_traces), ("v2_chronologies", v2_traces),
                         ("v3_chronologies", traces)):
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(
                out / f"{name}.csv", index=False, float_format="%.8g")
    print(Counter(x["volet"] for x in audit))
    print("V1\n", pd.DataFrame(v1).groupby(["phase", "arch"])[
        ["duration_s", "pi_power_W", "fc_power_W", "total_power_W", *CPU]].agg(["mean", "std"]).round(3).to_string())
    v2_frame = pd.DataFrame(v2)
    print("V2\n", v2_frame.groupby("dwell_s")[["watchdog_s", "thrust_delay_s"]].describe().round(4).to_string())
    print("V2 total\n", v2_frame[["watchdog_s", "thrust_delay_s"]].describe().round(4).to_string())
    v3_frame = pd.DataFrame(v3).drop(columns="run")
    print("V3\n", v3_frame.groupby(["pattern", "config"]).mean().round(3).to_string())
    print("V3 minimums\n", v3_frame.groupby(["pattern", "config"]).min().round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    analyze(args.source, args.output)
