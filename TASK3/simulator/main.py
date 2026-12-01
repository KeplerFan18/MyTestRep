"""Entry point: headless simulation run or web interface."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .core.sim import Simulation
from .data.input_data import DEFAULT_GEOTIFF
from .imaging.camera import CameraParameters
from .navigation import available_navigation_systems

NAV_CONFIG_DIR = Path(__file__).resolve().parents[1] / "nav_configs"
CURRENT_NAV_PATH = NAV_CONFIG_DIR / "_current.json"
FLIGHT_TASK_PATH = NAV_CONFIG_DIR / "flight_task.json"


def _load_saved_flight_task() -> dict | None:
    if not FLIGHT_TASK_PATH.exists():
        return None
    try:
        data = json.loads(FLIGHT_TASK_PATH.read_text())
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _nav_config_path(nav_name: str) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in nav_name)
    return NAV_CONFIG_DIR / f"{safe}.json"


def _load_current_nav() -> tuple[str | None, dict]:
    if not CURRENT_NAV_PATH.exists():
        return None, {}
    try:
        data = json.loads(CURRENT_NAV_PATH.read_text())
    except Exception:
        return None, {}
    name = data.get("nav") or None
    config = data.get("config") if isinstance(data.get("config"), dict) else {}
    return name, config


def _load_saved_nav_config(nav_name: str | None) -> dict:
    if not nav_name:
        return {}
    path = _nav_config_path(nav_name)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def main() -> None:
    p = argparse.ArgumentParser(prog="simulator", description="UAV camera simulation system")
    p.add_argument("--web", action="store_true", help="serve the web interface")
    p.add_argument("--port", type=int, default=8911)
    p.add_argument("--steps", type=int, default=200, help="headless simulation steps")
    p.add_argument("--speed", type=float, default=1.0, help="wall-clock time scale (web)")
    p.add_argument("--web-frame-every", type=int, default=1, help="render one camera frame every N web simulation steps")
    p.add_argument("--web-frame-skip", action="store_true", help="allow adaptive camera-frame skipping to maintain real-time")
    p.add_argument("--seed", type=int, default=0, help="simulation RNG seed for sensors, wind, controls, and sampler")
    p.add_argument("--mode", choices=["manual", "simulated", "task"], default="simulated")
    p.add_argument("--task-once", action="store_true", help="stop after the flight task completes instead of auto-resetting")
    p.add_argument("--start-pause", type=float, default=0.0, help="hold the UAV stationary for this many simulation seconds before normal control starts")
    p.add_argument("--record", metavar="PATH", help="record CSV telemetry/nav-input data and an mp4 video using this base path")
    p.add_argument("--shutter", choices=["global", "rolling"], default="rolling")
    p.add_argument(
        "--blur",
        type=float,
        default=None,
        help="motion blur exposure, s (default 1/(2*camera-fps))",
    )
    p.add_argument(
        "--rolling",
        type=float,
        default=None,
        help="rolling shutter readout, s (default 1/(2*camera-fps))",
    )
    p.add_argument("--camera-width", type=int, default=1920)
    p.add_argument("--camera-height", type=int, default=1080)
    p.add_argument(
        "--camera-fov-x",
        type=float,
        default=None,
        help="camera horizontal FOV, deg (default from --camera-f35)",
    )
    p.add_argument("--camera-f", type=float, default=35.0, help="reference focal length, mm")
    p.add_argument(
        "--camera-f35",
        type=float,
        default=19.4,
        help="35mm-equivalent focal length, mm; sets default FOV",
    )
    p.add_argument("--camera-fps", type=float, default=30.0, help="camera/simulation frame rate, fps")
    p.add_argument("--camera-noise", type=float, default=2.0, help="camera noise sigma in uint8 levels")
    p.add_argument("--sensor-accel-noise", type=float, default=0.1, help="accelerometer noise, m/s^2")
    p.add_argument("--sensor-gyro-noise", type=float, default=0.01, help="gyroscope noise, rad/s")
    p.add_argument("--sensor-baro-noise", type=float, default=0.5, help="barometer noise, m")
    p.add_argument("--sensor-airspeed-noise", type=float, default=0.5, help="differential baro airspeed noise, m/s")
    p.add_argument("--sensor-mag-noise", type=float, default=1.0, help="magnetometer noise, field units")
    p.add_argument("--sensor-mag-bias-deg", type=float, default=0.0, help="constant magnetometer heading bias, deg")
    p.add_argument("--sensor-mag-declination-deg", type=float, default=0.0, help="magnetic declination from east toward north, deg")
    p.add_argument("--sensor-mag-dip-deg", type=float, default=0.0, help="magnetic dip/inclination, positive downward, deg")
    p.add_argument("--sensor-mag-offset-deg", type=float, default=1.5, help="fixed random hard-iron magnetometer offset magnitude, deg")
    p.add_argument("--sensor-baro-bias-max-m", type=float, default=0.0, help="slow barometer terrain bias bound, m")
    p.add_argument("--sensor-baro-bias-rw", type=float, default=0.3, help="barometer bias random-walk density, m/sqrt(s)")
    p.add_argument("--baro-elevation-map", default=None, help="optional DEM path; baro bias = DEM(current ground) - DEM(start ground)")
    p.add_argument("--video", default=None, help="output mp4 path")
    p.add_argument("--geotiff", default=DEFAULT_GEOTIFF)
    p.add_argument("--target-gsd", type=float, default=0.29, help="sampling GSD in m/px (default matches the bundled FM)")
    p.add_argument("--nav", default=None, help="navigation plugin folder name under simulator/navigation")
    p.add_argument("--nav-no-gt", action="store_true", help="disable simulator GT output to navigation plugins")
    p.add_argument("--nav-no-truth", action="store_true", help="do not pass frame truth to the navigation plugin")
    p.add_argument("--gt-auto-disable-after", type=float, default=0.0, help="disable GT output after this many simulation seconds; 0 disables auto-disable")
    p.add_argument("--gt-disable-after-task-point", type=int, default=0, help="disable GT output after this 1-based flight-task point is reached; 0 disables")
    p.add_argument("--nav-config", default=None, help="JSON config passed to the navigation plugin; saved nav config fills missing values")
    p.add_argument("--target-speed", type=float, default=20.0, help="manual target speed, m/s")
    p.add_argument("--target-height", type=float, default=100.0, help="manual target altitude, m")
    p.add_argument("--target-yaw-deg", type=float, default=0.0, help="manual initial target yaw, deg")
    p.add_argument("--yaw-rate-deg", type=float, default=0.0, help="manual yaw rate for turning flight, deg/s")
    p.add_argument("--flight-altitude", type=float, default=309.0, help="simulated cruise/flight altitude, m")
    p.add_argument(
        "--flight-task",
        default=None,
        help='JSON flight task: {"points":[[lat,lon,alt],...], "speed":20}',
    )
    p.add_argument("--flight-task-file", default=None, help="JSON file containing a flight task")
    p.add_argument("--list-nav", action="store_true", help="list available navigation plugins")
    args = p.parse_args()

    if args.list_nav:
        for name in available_navigation_systems():
            print(name)
        return

    camera_fps = max(1.0, float(args.camera_fps))
    params = CameraParameters(
        width=args.camera_width,
        height=args.camera_height,
        fov_x=None if args.camera_fov_x is None else math.radians(args.camera_fov_x),
        shutter=args.shutter,
        motion_blur=args.blur if args.blur is not None else 1.0 / (2.0 * camera_fps),
        rolling_severity=args.rolling if args.rolling is not None else 1.0 / (2.0 * camera_fps),
        noise=args.camera_noise,
        focal_length_mm=args.camera_f,
        focal_length_35mm_equiv=args.camera_f35,
    )
    speed = args.speed if args.web else 1e9  # headless runs unpaced
    nav_name = args.nav
    current_config: dict = {}
    if nav_name == "none":
        nav_name = None
    elif nav_name is None:
        nav_name, current_config = _load_current_nav()
        if nav_name is not None and nav_name not in available_navigation_systems():
            nav_name = None
            current_config = {}

    nav_config = json.loads(args.nav_config) if args.nav_config is not None else {}
    if not isinstance(nav_config, dict):
        raise SystemExit("--nav-config must be a JSON object")
    nav_config = {**_load_saved_nav_config(nav_name), **current_config, **nav_config}
    if args.nav_no_truth:
        nav_config["provide_truth"] = False

    record_csv = None
    video_path = args.video
    if args.record:
        base = args.record
        for ext in (".csv", ".mp4"):
            if base.lower().endswith(ext):
                base = base[: -len(ext)]
                break
        record_csv = base + ".csv"
        if not video_path:
            video_path = base + ".mp4"

    sim = Simulation(
        geotiff=args.geotiff,
        camera_params=params,
        speed=speed,
        seed=args.seed,
        mode=args.mode,
        video_path=video_path,
        target_gsd=args.target_gsd,
        nav_name=nav_name,
        nav_config=nav_config,
        flight_altitude=args.flight_altitude,
        camera_fps=camera_fps,
        record_path=record_csv,
    )

    if args.nav_no_gt:
        sim.gt_output_enabled = False
    sim.gt_auto_disable_after = max(0.0, float(args.gt_auto_disable_after))
    sim.gt_disable_after_task_point = max(0, int(args.gt_disable_after_task_point))
    sim.task_auto_reset = not args.task_once
    sim.start_pause_seconds = max(0.0, float(args.start_pause))
    sim.sensors.accel_noise = args.sensor_accel_noise
    sim.sensors.gyro_noise = args.sensor_gyro_noise
    sim.sensors.baro_noise = args.sensor_baro_noise
    sim.sensors.airspeed_noise = args.sensor_airspeed_noise
    sim.sensors.mag_noise = args.sensor_mag_noise
    sim.sensors.mag_bias_rad = math.radians(args.sensor_mag_bias_deg)
    sim.sensors.mag_declination_rad = math.radians(args.sensor_mag_declination_deg)
    sim.sensors.mag_dip_rad = math.radians(args.sensor_mag_dip_deg)
    sim.sensors.set_mag_offset_deg(args.sensor_mag_offset_deg)
    sim.sensors.baro_bias_max_m = args.sensor_baro_bias_max_m
    sim.sensors.baro_bias_rw_m_sqrt_s = args.sensor_baro_bias_rw
    if args.baro_elevation_map:
        from .core.elevation import ElevationSampler

        sampler = ElevationSampler(args.baro_elevation_map, sim.input.center)
        sim.sensors.baro_elevation_map = args.baro_elevation_map
        sim.sensors.baro_elevation_sampler = sampler.elevation_m
        sim.sensors.baro_elevation_start_m = sampler.elevation_m(0.0, 0.0)
    sim.sensors.reset()
    sim.manual_command = {
        "target_speed": args.target_speed,
        "target_height": args.target_height,
        "target_orientation": (math.radians(args.target_yaw_deg), 0.0, 0.0),
    }

    task_data = None
    if args.flight_task_file:
        task_data = json.loads(Path(args.flight_task_file).read_text())
    elif args.flight_task:
        task_data = json.loads(args.flight_task)
    if not isinstance(task_data, dict) and task_data is not None:
        raise SystemExit("--flight-task must be a JSON object")

    if task_data is None:
        saved_task = _load_saved_flight_task()
        if saved_task is not None and sim.flight_task_in_bounds(saved_task):
            task_data = saved_task

    if task_data is not None:
        sim.set_flight_task(task_data)
        sim.control_mode.mode = "task"
        sim.control_source = "task"
    elif args.mode == "task":
        sim.set_flight_task({"points": []})
        sim.control_source = "task"

    if args.web:
        from .web.app import create_app

        app, ui = create_app(sim, frame_every=args.web_frame_every, adaptive=args.web_frame_skip)
        ui.yaw_rate_deg = args.yaw_rate_deg
        ui.yaw_base_deg = args.target_yaw_deg
        ui.start()
        try:
            app.run(host="127.0.0.1", port=args.port)
        finally:
            if sim.recorder is not None:
                sim.recorder.close()
    else:
        out = None
        errs: list[float] = []
        task_errs: list[float] = []
        track = 0.0
        prev_gt: tuple[float, float] | None = None
        steps_run = 0
        for _ in range(args.steps):
            if args.yaw_rate_deg:
                yaw = args.target_yaw_deg + args.yaw_rate_deg * sim.clock.sim_time
                sim.manual_command["target_orientation"] = (math.radians(yaw), 0.0, 0.0)
            out = sim.step()
            steps_run += 1
            if out.get("flight_task_complete"):
                break
            gt = out["gt"]
            est = out.get("est_latlon")
            if est is not None:
                ex, ey = sim.input.to_meters(float(est[1]), float(est[0]))
                errs.append(math.hypot(ex - gt[0], ey - gt[1]))
            if sim.flight_task is not None:
                st = sim.flight_task.status()
                cross = st.get("cross_track_m")
                if cross is not None and math.isfinite(cross):
                    task_errs.append(abs(float(cross)))
            if prev_gt is not None:
                track += math.hypot(gt[0] - prev_gt[0], gt[1] - prev_gt[1])
            prev_gt = (float(gt[0]), float(gt[1]))
        if sim.video is not None:
            sim.video.close()
        if sim.recorder is not None:
            sim.recorder.close()
        gt = out["gt"]
        est = out.get("est_latlon")
        est_s = f" est=({est[0]:.6f}, {est[1]:.6f})" if est else ""
        err_s = f" nav_error={out['nav_error']}" if "nav_error" in out else ""
        if errs:
            mean_e = sum(errs) / len(errs)
            max_e = max(errs)
            pct = (mean_e / track * 100.0) if track > 0 else 0.0
            err_s += f" | err mean={mean_e:.1f}m max={max_e:.1f}m n={len(errs)} track={track:.0f}m mean_pct={pct:.2f}%"
        if task_errs:
            mean_t = sum(task_errs) / len(task_errs)
            max_t = max(task_errs)
            err_s += f" | task_cross mean={mean_t:.1f}m max={max_t:.1f}m"
        print(
            f"steps={steps_run} sim_time={sim.clock.sim_time:.1f}s "
            f"pos=({gt[0]:.1f}, {gt[1]:.1f}, {gt[2]:.1f}) yaw={gt[3]:.2f} "
            f"baro={out['sensors']['baro']:.1f}m frames={sim.video.n_frames if sim.video else 0}{est_s}{err_s}"
        )


if __name__ == "__main__":
    main()
