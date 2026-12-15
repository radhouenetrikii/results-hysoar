#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / "g8_frozen.yaml"
PX4_ROOT = Path("/home/radhouene/Pictures/PX4-Autopilot")
LOG_ROOT = PX4_ROOT / "build/px4_sitl_default/rootfs/log"
APP_PKG = Path("/home/radhouene/autosoaring_app/src/autosoaring_pkg/autosoaring_pkg")
GZ_MSGS = PX4_ROOT / "Tools/simulation/gz/GZ_Msgs/python"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_frozen(path: Path = FROZEN) -> dict:
    return yaml.safe_load(path.read_text())


def run_dir(cfg: dict, seed: int, rep: int, pilot: bool = False) -> Path:
    exp = Path(cfg["paths"]["experiments"])
    if pilot:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return exp / "pilots" / f"G8_SITL_SEED_{seed}_PILOT_{stamp}"
    return exp / "runs" / f"G8_SITL_SEED_{seed}_RUN_{rep:02d}"


def map_dir(cfg: dict, seed: int) -> Path:
    return Path(cfg["paths"]["thermal_maps"]) / f"SEED_{seed}"


def prepare_run(cfg: dict, seed: int, rep: int, pilot: bool = False) -> Path:
    mdir = map_dir(cfg, seed)
    if not (mdir / "thermals.csv").is_file():
        raise FileNotFoundError(
            f"Missing thermal map for seed={seed}. Run: python3 prepare_thermal_maps.py"
        )
    d = run_dir(cfg, seed, rep, pilot=pilot)
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(FROZEN, d / "g8_frozen.yaml")
    shutil.copy2(mdir / "thermals.csv", d / "thermals.csv")
    shutil.copy2(mdir / "thermal_config.yaml", d / "thermal_config.yaml")
    if (mdir / "map_meta.yaml").is_file():
        shutil.copy2(mdir / "map_meta.yaml", d / "map_meta.yaml")
    mission_src = Path(cfg["mission"]["plan"])
    if mission_src.is_file():
        shutil.copy2(mission_src, d / "mission.plan")
    meta = {
        "group": "G8",
        "seed": seed,
        "rep": rep,
        "pilot": pilot,
        "architecture": cfg["architecture"]["name"],
        "autosoaring_app": cfg["paths"]["autosoaring_app"],
        "autosoaring_app_commit": cfg.get("autosoaring_app_commit"),
        "px4_commit": cfg.get("px4_commit"),
        "prepared_utc": utc_now(),
        "criterion": "mission_continuity",
    }
    (d / "metadata.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
    if not (d / "run_status.txt").is_file():
        (d / "run_status.txt").write_text("PREPARED\n")
    return d


def sitl_busy() -> bool:
    return subprocess.run([str(ROOT / "g8_check_sim_idle.sh")], capture_output=True).returncode != 0


def ensure_xrce() -> None:
    if subprocess.run(["pgrep", "-f", "MicroXRCEAgent"], capture_output=True).returncode == 0:
        print("MicroXRCEAgent already running", flush=True)
        return
    log = Path(load_frozen()["paths"]["experiments"]) / "microxrceagent.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    print("starting MicroXRCEAgent udp4 -p 8888", flush=True)
    subprocess.Popen(
        ["MicroXRCEAgent", "udp4", "-p", "8888"],
        stdout=log.open("a"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    time.sleep(1.0)


def restart_sitl(cfg: dict) -> None:
    if os.environ.get("G8_ALLOW_RESTART") != "1":
        raise RuntimeError("export G8_ALLOW_RESTART=1 required for execute")
    px4_log = Path(cfg["paths"]["experiments"]) / "px4_sitl_batch.log"
    lifecycle = bool(cfg["thermal_generator"].get("lifecycle_enabled", False))
    env = dict(os.environ, THERMAL_LIFECYCLE_ENABLED="1" if lifecycle else "0")
    r = subprocess.run([str(ROOT / "restart_px4_sitl.sh"), str(px4_log)], env=env)
    if r.returncode != 0:
        raise RuntimeError(f"restart_px4_sitl.sh failed code={r.returncode}")


def wait_px4(timeout_s: float = 120.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if subprocess.run(["pgrep", "-x", "px4"], capture_output=True).returncode == 0:
            print("PX4 up", flush=True)
            return
        time.sleep(1.0)
    raise RuntimeError("PX4 did not start")


def frozen_px4_params(cfg: dict) -> dict[str, float | int]:
    params: dict[str, float | int] = {k: float(v) for k, v in cfg["operator_params"].items()}
    params["FW_ALT_MAX"] = float(cfg["mission"]["ceiling_m"])
    params["FW_ALT_MIN"] = float(cfg["mission"]["floor_m"])
    for k, v in cfg.get("px4_env_params", {}).items():
        params[k] = v if isinstance(v, int) and not isinstance(v, bool) else float(v)
    return params


def free_grpc_port() -> int:
    for port in range(50061, 50120):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("no free port for mavsdk_server")


async def _apply_params(
    params: dict[str, float | int], timeout_s: float = 120.0
) -> dict[str, float | int]:
    from mavsdk import System

    drone = System(port=free_grpc_port())
    await drone.connect(system_address="udpin://0.0.0.0:14540")
    deadline = time.time() + timeout_s
    while True:
        try:
            await asyncio.wait_for(drone.param.get_param_float("FW_AIRSPD_TRIM"), timeout=15.0)
            break
        except Exception as exc:
            if time.time() > deadline:
                raise RuntimeError(f"PX4 param interface not ready: {exc}") from exc
            await asyncio.sleep(2.0)
    got = {}
    for name, value in params.items():
        last_exc: Exception | None = None
        for attempt in range(5):
            try:
                if isinstance(value, int):
                    await asyncio.wait_for(drone.param.set_param_int(name, value), timeout=30.0)
                    rb = await asyncio.wait_for(drone.param.get_param_int(name), timeout=30.0)
                else:
                    await asyncio.wait_for(drone.param.set_param_float(name, value), timeout=30.0)
                    rb = await asyncio.wait_for(drone.param.get_param_float(name), timeout=30.0)
                if abs(rb - value) > 0.02:
                    raise RuntimeError(f"{name} readback {rb} != {value}")
                got[name] = rb
                break
            except Exception as exc:
                last_exc = exc
                await asyncio.sleep(1.5 * (attempt + 1))
        else:
            raise RuntimeError(f"{name} failed after 5 attempts: {last_exc}")
    return got


def apply_params(cfg: dict, run_path: Path) -> None:
    params = frozen_px4_params(cfg)
    try:
        got = asyncio.run(_apply_params(params))
    finally:
        subprocess.run(["pkill", "-9", "-f", "mavsdk_server"], check=False)
        time.sleep(1.0)
    with (run_path / "params_applied.csv").open("w", encoding="utf-8") as fh:
        fh.write("param,frozen,readback\n")
        for name, value in params.items():
            fh.write(f"{name},{value},{got[name]}\n")


def companion_env(run_path: Path) -> dict:
    script = (
        "set +u; "
        "source /opt/ros/humble/setup.bash; "
        "[[ -f /home/radhouene/autosoaring_app/install/setup.bash ]] && "
        "source /home/radhouene/autosoaring_app/install/setup.bash; "
        "set -u; "
        "env -0"
    )
    raw = subprocess.check_output(["bash", "-lc", script])
    env = {}
    for item in raw.split(b"\0"):
        if not item or b"=" not in item:
            continue
        k, v = item.split(b"=", 1)
        env[k.decode()] = v.decode()
    env["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
    env["PYTHONWARNINGS"] = env.get(
        "PYTHONWARNINGS", "ignore::UserWarning:google.protobuf.runtime_version"
    )
    env["GZ_IP"] = "127.0.0.1"
    env["MPLBACKEND"] = "Agg"
    env["G8_STOP_AT_PENULTIMATE"] = "1"
    extras = [str(GZ_MSGS), str(APP_PKG)]
    env["PYTHONPATH"] = ":".join(extras) + (
        f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""
    )
    env.pop("PYTHONNOUSERSITE", None)
    return env


def start_proc(cmd: list[str], log_path: Path, env: dict, cwd: Path) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = log_path.open("a", encoding="utf-8")
    fh.write(f"\n--- start {utc_now()} cmd={' '.join(cmd)}\n")
    fh.flush()
    return subprocess.Popen(
        cmd,
        stdout=fh,
        stderr=subprocess.STDOUT,
        cwd=str(cwd),
        env=env,
        start_new_session=True,
    )


def stop_pg(proc: subprocess.Popen | None, name: str) -> None:
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGINT)
    except (ProcessLookupError, PermissionError):
        return
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    print(f"stopped {name}", flush=True)


def stop_all_stack() -> None:
    script = ROOT / "g8_stop_all.sh"
    if script.is_file():
        subprocess.run([str(script)], check=False)
        return
    stop_sitl()


def stop_sitl() -> None:
    print("stopping PX4/Gazebo (SIGINT for ULog flush)", flush=True)
    subprocess.run(["pkill", "-INT", "-x", "px4"], check=False)
    deadline = time.monotonic() + 20.0
    while (
        subprocess.run(["pgrep", "-x", "px4"], capture_output=True).returncode == 0
        and time.monotonic() < deadline
    ):
        time.sleep(0.2)
    if subprocess.run(["pgrep", "-x", "px4"], capture_output=True).returncode == 0:
        subprocess.run(["pkill", "-TERM", "-x", "px4"], check=False)
        time.sleep(1.0)
    subprocess.run(["pkill", "-INT", "-f", "gz sim"], check=False)
    subprocess.run(["pkill", "-KILL", "-x", "gz"], check=False)
    time.sleep(1.0)
    subprocess.run(["pkill", "-9", "-f", "mavsdk_server"], check=False)


def collect_ulog(run_path: Path, start_epoch: float, min_alt_m: float = 40.0) -> Path | None:
    from pyulog import ULog

    candidates = sorted(
        (p for p in LOG_ROOT.rglob("*.ulg") if p.stat().st_mtime >= start_epoch - 5),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for path in candidates:
        try:
            ulog = ULog(str(path), ["vehicle_local_position"], disable_str_exceptions=True)
            local = next(
                d.data for d in ulog.data_list if d.name == "vehicle_local_position" and d.multi_id == 0
            )
            max_alt = float((-local["z"]).max())
        except Exception as exc:
            print(f"skip {path}: {exc}", flush=True)
            continue
        if max_alt < min_alt_m:
            print(f"skip {path}: max_alt={max_alt:.1f} m", flush=True)
            continue
        target = run_path / path.name
        shutil.copy2(path, target)
        flight = run_path / "flight.ulg"
        if flight.exists() or flight.is_symlink():
            flight.unlink()
        flight.symlink_to(path.name)
        (run_path / "ulog_path.txt").write_text(f"ulog={path}\nmax_alt_m={max_alt:.1f}\n")
        print(f"ulog={path} max_alt={max_alt:.1f} m", flush=True)
        return target
    print("no ULog of this flight found", flush=True)
    return None


def extract(run_path: Path, ulog: Path) -> None:
    cmd = [
        sys.executable,
        str(ROOT / "extract_g8_ulog.py"),
        "--ulog",
        str(ulog),
        "--out-dir",
        str(run_path),
        "--frozen",
        str(FROZEN),
    ]
    print(f"[extract] {' '.join(cmd)}", flush=True)
    out = subprocess.run(cmd, capture_output=True, text=True)
    print((out.stdout or "") + (out.stderr or ""), flush=True)


def start_bag(run_path: Path, env: dict) -> subprocess.Popen:
    return start_proc(
        [
            "ros2",
            "bag",
            "record",
            "-o",
            str(run_path / "rosbag"),
            "/fmu/in/autosoaring_control",
            "/fmu/out/autosoaring_status",
            "/generated_thermals",
            "/thermal_detected",
        ],
        run_path / "rosbag.log",
        env,
        run_path,
    )


def execute_run(cfg: dict, seed: int, rep: int, pilot: bool) -> int:
    if sitl_busy() and os.environ.get("G8_ALLOW_RESTART") != "1":
        print("REFUSED: SITL busy — export G8_ALLOW_RESTART=1 (campaign stop-all first)", file=sys.stderr)
        return 3

    d = prepare_run(cfg, seed, rep, pilot=pilot)
    process_log = (d / "process.log").open("a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"{utc_now()} {msg}"
        print(line, flush=True)
        process_log.write(line + "\n")
        process_log.flush()

    log(f"EXECUTE start seed={seed} pilot={pilot} dir={d}")
    (d / "run_status.txt").write_text("RUNNING\n")

    log("stop-all before SITL restart")
    stop_all_stack()
    time.sleep(0.5)

    ensure_xrce()
    restart_sitl(cfg)
    wait_px4()
    time.sleep(5.0)
    try:
        apply_params(cfg, d)
    except Exception as exc:
        log(f"param setup failed: {exc}")
        (d / "error.txt").write_text(f"param setup failed: {exc}\n")
        (d / "run_status.txt").write_text("INCOMPLETE reason=params code=1\n")
        stop_all_stack()
        process_log.close()
        return 1
    log("operator params applied and read back (params_applied.csv)")

    env = companion_env(d)
    start_epoch = time.time()
    procs: dict[str, subprocess.Popen] = {}
    code = 1
    reason = "error"
    interrupted = {"flag": False}

    def _on_signal(signum, _frame) -> None:
        interrupted["flag"] = True
        log(f"signal {signum}: tearing down")
        raise KeyboardInterrupt

    prev_int = signal.signal(signal.SIGINT, _on_signal)
    prev_term = signal.signal(signal.SIGTERM, _on_signal)
    try:
        procs["bag"] = start_bag(d, env)
        time.sleep(1.0)
        procs["mapping"] = start_proc(
            [sys.executable, str(APP_PKG / "thermal_mapping_node.py")],
            d / "thermal_mapping.log",
            env,
            d,
        )
        time.sleep(2.0)
        procs["generator"] = start_proc(
            [sys.executable, str(ROOT / "g8_thermal_generator.py"), str(d / "thermal_config.yaml")],
            d / "thermal_generator.log",
            env,
            d,
        )
        time.sleep(3.0)
        procs["battery"] = start_proc(
            [sys.executable, str(APP_PKG / "battery_manager_node.py")],
            d / "battery_manager.log",
            env,
            d,
        )
        time.sleep(1.0)
        procs["detection"] = start_proc(
            [sys.executable, str(APP_PKG / "thermal_detection_node.py")],
            d / "thermal_detection.log",
            env,
            d,
        )
        log("companion stack started (mapping, generator, battery, detection)")

        det = procs["detection"]
        det_log = d / "thermal_detection.log"
        finished_at = None
        while True:
            if interrupted["flag"]:
                raise KeyboardInterrupt
            rc = det.poll()
            if rc is not None:
                log(f"thermal_detection_node exited code={rc}")
                code = 0 if rc == 0 else rc
                reason = "detection_exit" if rc == 0 else f"detection_exit_{rc}"
                break
            if finished_at is None:
                try:
                    text = det_log.read_text(errors="ignore").rsplit("--- start", 1)[-1]
                    if "Finished at penultimate" in text:
                        finished_at = time.monotonic()
                        log("detection reported the seq-168 hold")
                except OSError:
                    pass
            elif time.monotonic() - finished_at > 30.0:
                log("detection still alive 30 s after the hold: stopping it")
                stop_pg(det, "detection")
                code, reason = 0, "detection_exit"
                break
            time.sleep(2.0)

        for name in ("telemetry_log_detection.csv",):
            src = d / name
            if src.is_file():
                log(f"have {name}")

    except KeyboardInterrupt:
        code, reason = 130, "interrupted"
        log("interrupted")
    except Exception as exc:
        code, reason = 1, "error"
        log(f"runner error: {exc}")
        (d / "error.txt").write_text(str(exc) + "\n")
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        for name in ("detection", "generator", "mapping", "battery", "bag"):
            stop_pg(procs.get(name), name)
        try:
            stop_all_stack()
        except Exception as exc:
            log(f"stop_all failed: {exc}")
            try:
                stop_sitl()
            except Exception as exc2:
                log(f"stop_sitl failed: {exc2}")
        ulog = None
        try:
            ulog = collect_ulog(d, start_epoch)
            if ulog is not None:
                extract(d, ulog)
        except Exception as exc:
            log(f"ulog/extract failed: {exc}")
        verdict = "COMPLETE" if (d / "metrics.csv").is_file() and ulog is not None else "INCOMPLETE"
        (d / "run_status.txt").write_text(f"{verdict} reason={reason} code={code}\n")
        log(f"RESULT {d.name}: {verdict} reason={reason}")
        process_log.close()
    return 0 if (d / "metrics.csv").is_file() else (code or 3)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    cfg = load_frozen()

    if args.execute and args.prepare_only:
        print("use either --execute or --prepare-only", file=sys.stderr)
        return 2

    if args.execute:
        return execute_run(cfg, args.seed, args.rep, pilot=args.pilot)

    d = prepare_run(cfg, args.seed, args.rep, pilot=args.pilot)
    print(f"PREPARED {d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
