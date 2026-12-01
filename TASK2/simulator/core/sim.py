"""Simulation: wires all graph nodes into the running algorithm."""
from __future__ import annotations

import math
import re

import numpy as np

from ..data.input_data import DEFAULT_GEOTIFF, InputData
from ..data.recorder import FlightRecorder
from ..data.video import VideoCreator
from ..imaging.camera import CameraParameters, ShutterMode
from ..imaging.frame_truth import FrameTruthWarp
from ..imaging.sampler import DataSampler
from ..navigation import available_navigation_systems, load_navigation_system
from ..navigation.async_runner import AsyncNavigationSystem
from ..navigation.base import NavigationInput
from .clock import SimulationClock
from .controls import ControlMode, SimulatedControls
from .flight_task import FlightTask
from .geometry import wrap_angle
from .motion import MotionEngine
from .sensors import SensorEngine
from .wind import WindModel


class Simulation:
    """The simulation loop: clock -> control mode -> motion engine ->
    sensors + data sampler -> video."""

    def __init__(
        self,
        geotiff: str = DEFAULT_GEOTIFF,
        camera_params: CameraParameters | None = None,
        speed: float = 1.0,
        mode: str = "manual",
        video_path: str | None = None,
        seed: int = 0,
        target_gsd: float | None = 0.29,
        nav_name: str | None = None,
        nav_config: dict | None = None,
        flight_altitude: float = 300.0,
        camera_fps: float = 30.0,
        record_path: str | None = None,
    ):
        self.flight_altitude = float(flight_altitude)
        self.geotiff = geotiff
        self.input = InputData(geotiff, target_gsd=target_gsd)
        self.camera = camera_params or CameraParameters()
        self.shutter_mode = ShutterMode()
        self.camera_fps = float(camera_fps) if float(camera_fps) > 0 else 30.0
        self.clock = SimulationClock(base_dt=1.0 / self.camera_fps, speed=speed)
        self.motion = MotionEngine(start_position=(0.0, 0.0, self.flight_altitude), max_altitude=500.0, min_altitude=max(0.5, self.flight_altitude - 100.0))
        self.sensors = SensorEngine(seed=seed)
        self.wind_model = WindModel(seed=seed + 1)
        self.sim_controls = SimulatedControls(
            seed=seed,
            bounds=self.input.extent_m,
            cruise_height=self.flight_altitude,
            height_range=(max(0.5, self.flight_altitude - 100.0), max(500.0, self.flight_altitude + 200.0)),
        )
        self.control_mode = ControlMode(mode=mode)
        self.flight_task: FlightTask | None = None
        self.control_source = "manual" if mode == "manual" else "simulated"
        self.sampler = DataSampler(
            self.input, self.camera, self.shutter_mode, rng=np.random.default_rng(seed), seed=seed
        )
        self.frame_truth = FrameTruthWarp(self.sampler)
        self.video = VideoCreator(video_path) if video_path else None
        self.recorder = FlightRecorder(record_path, fps=self.camera_fps) if record_path else None
        self.manual_command = {
            "target_speed": 0.0,
            "target_height": self.flight_altitude,
            "target_orientation": (0.0, 0.0, 0.0),
        }
        self.trail: list[tuple[float, float]] = []
        self.est_trail: list[tuple[float, float]] = []
        self.last_est_latlon: tuple[float, float] | None = None
        self._nav_dt: float = 0.0
        self.latest: dict = {}
        self.wind_enabled = True
        self.nav = None
        self.nav_name: str | None = None
        self.nav_config: dict = {}
        self.nav_provide_truth = True
        self.gt_output_enabled = True
        self.gt_auto_disable_after = 0.0
        self.gt_disable_after_task_point = 0
        self.task_auto_reset = True
        self.start_pause_seconds = 0.0
        self.nav_overlay_color = "#00ff88"
        self._task_resetting = False
        if nav_name:
            self.set_nav(nav_name, nav_config)

    def _nav_auto_config(self) -> dict:
        return {
            "fov_x_deg": math.degrees(self.camera.fov_x),
            "fov_y_deg": math.degrees(self.camera.fov_y),
            "width": int(self.camera.width),
            "height": int(self.camera.height),
            "gsd": float(self.input.gsd),
            "target_gsd": float(self.input.gsd),
            "aspect_ratio": float(self.camera.width) / float(self.camera.height),
            "fps": float(1.0 / self.clock.base_dt),
            "camera_fps": float(self.camera_fps),
            "sensor": self.camera.sensor,
            "sensor_width_mm": float(self.camera.sensor_width_mm),
            "sensor_height_mm": float(self.camera.sensor_height_mm),
            "pixel_size_um": float(self.camera.pixel_size_um),
            "f": float(self.camera.focal_length_mm),
            "f35": float(self.camera.focal_length_35mm_equiv),
            "shutter": self.camera.shutter,
            "rolling_severity": float(self.camera.rolling_severity),
            "provide_truth": self.nav_provide_truth,
        }

    def set_nav(self, name: str | None, config: dict | None = None) -> None:
        if self.nav is not None and hasattr(self.nav, "close"):
            self.nav.close()
        if name is None:
            self.nav = None
            self.nav_name = None
            self.nav_config = {}
            self.est_trail = []
            self.last_est_latlon = None
            self.latest.pop("est_latlon", None)
            self.latest.pop("nav_error", None)
            return
        merged = {**self._nav_auto_config(), **(config or {})}
        self.nav_provide_truth = bool(merged.get("provide_truth", True))
        self.nav_overlay_color = self._valid_hex_color(merged.get("overlay_color"), self.nav_overlay_color)
        inner = load_navigation_system(name, self, merged)
        if merged.get("sync", False):
            self.nav = inner
        else:
            self.nav = AsyncNavigationSystem(inner)
        self.nav_name = name
        self.nav_config = merged
        self.est_trail = []
        self.last_est_latlon = None
        self._nav_dt = 0.0
        self._sensor_attitude_filter = None
        self.latest.pop("est_latlon", None)
        self.latest.pop("nav_error", None)

    @staticmethod
    def _valid_hex_color(value, fallback: str = "#00ff88") -> str:
        if not isinstance(value, str):
            return fallback
        value = value.strip()
        if re.fullmatch(r"#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})", value):
            return value
        return fallback

    def _nav_geometry(self) -> list[dict]:
        if self.nav is None:
            return []
        raw = None
        candidates = [self.nav, getattr(self.nav, "inner", None)]
        for obj in candidates:
            if obj is None:
                continue
            for attr in ("latest_geometry", "geometry"):
                fn = getattr(obj, attr, None)
                if not callable(fn):
                    continue
                try:
                    raw = fn()
                except Exception:
                    raw = None
                if raw is not None:
                    break
            if raw is not None:
                break
        return self._normalize_nav_geometry(raw)

    def _normalize_nav_geometry(self, raw) -> list[dict]:
        if not raw:
            return []
        out: list[dict] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            typ = item.get("type")
            if typ not in {"point", "line", "polygon"}:
                continue

            coords_in = item.get("coords")
            if typ == "point" and coords_in is None and item.get("lat") is not None and item.get("lon") is not None:
                coords_in = [[item.get("lat"), item.get("lon")]]
            if not isinstance(coords_in, (list, tuple)) or len(coords_in) < (1 if typ == "point" else 2):
                continue

            coords: list[list[float]] = []
            for c in coords_in:
                if isinstance(c, dict):
                    lat, lon = c.get("lat"), c.get("lon")
                elif isinstance(c, (list, tuple)) and len(c) >= 2:
                    lat, lon = c[0], c[1]
                else:
                    continue
                try:
                    lat = float(lat)
                    lon = float(lon)
                except (TypeError, ValueError):
                    continue
                if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                    continue
                coords.append([lat, lon])

            if typ == "point" and len(coords) != 1:
                continue
            if typ in {"line", "polygon"} and len(coords) < 2:
                continue

            out.append(
                {
                    "type": typ,
                    "coords": coords,
                    "color": self._valid_hex_color(item.get("color"), self.nav_overlay_color),
                    "label": str(item.get("label", "")),
                    "style": item.get("style") if isinstance(item.get("style"), dict) else {},
                }
            )
            if len(out) >= 200:
                break
        return out

    def _task_point_to_meters(self, p, default_alt: float) -> tuple[float, float, float] | None:
        if isinstance(p, dict):
            if p.get("lat") is not None and p.get("lon") is not None:
                x, y = self.input.to_meters(float(p["lon"]), float(p["lat"]))
            elif p.get("x_m") is not None and p.get("y_m") is not None:
                x = float(p["x_m"])
                y = float(p["y_m"])
            elif p.get("x") is not None and p.get("y") is not None:
                x = float(p["x"])
                y = float(p["y"])
            else:
                return None
            z = float(p.get("altitude_m", p.get("altitude", default_alt)))
            return (x, y, z)
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            lat = float(p[0])
            lon = float(p[1])
            z = float(p[2]) if len(p) >= 3 else default_alt
            x, y = self.input.to_meters(lon, lat)
            return (x, y, z)
        return None

    def _meters_point_to_task(self, p: tuple[float, float, float]) -> list[float]:
        x, y, z = p
        lon, lat = self.input.to_deg(float(x), float(y))
        return [float(lat), float(lon), float(z)]

    def set_flight_task(self, task: dict | None) -> None:
        if task is None:
            self.flight_task = None
            return
        default_alt = float(task.get("altitude", task.get("altitude_m", self.flight_altitude)))
        raw_points = task.get("points") or []
        points: list[tuple[float, float, float]] = []
        for p in raw_points:
            point = self._task_point_to_meters(p, default_alt)
            if point is not None:
                points.append(point)

        self.flight_task = FlightTask(
            points=points,
            speed=float(task.get("speed", 20.0)),
            lookahead_min=float(task.get("lookahead_min", 50.0)),
            lookahead_gain=float(task.get("lookahead_gain", 3.0)),
            max_cross_angle_deg=float(task.get("max_cross_angle_deg", 30.0)),
            cross_deadband_m=float(task.get("cross_deadband_m", 1.0)),
            yaw_rate_limit_deg=float(task.get("yaw_rate_limit_deg", 15.0)),
            arrival_radius_m=float(task.get("arrival_radius_m", 100.0)),
            approach_radius_m=float(task.get("approach_radius_m", 150.0)),
            min_speed_factor=float(task.get("min_speed_factor", 1.0)),
            loop_turns=bool(task.get("loop_turns", False)),
            loop_radius_m=float(task.get("loop_radius_m", 0.0)),
            turn_radius_m=float(task.get("turn_radius_m", 0.0)),
            max_bank_deg=float(task.get("max_bank_deg", math.degrees(self.motion.max_roll))),
            max_angular_speed=float(task.get("max_angular_speed", self.motion.max_angular_speed)),
            loop_min_turn_deg=float(task.get("loop_min_turn_deg", 20.0)),
            loop_align_deg=float(task.get("loop_align_deg", 25.0)),
            loop_timeout_s=float(task.get("loop_timeout_s", 60.0)),
        )
        logical_points = self.flight_task.original_points
        if logical_points:
            self.motion.start_position = np.array(logical_points[0], dtype=np.float64)
            if self.clock.sim_time == 0.0:
                self.motion.position = self.motion.start_position.copy()
        if len(logical_points) >= 2:
            lane_yaw = math.atan2(logical_points[1][1] - logical_points[0][1], logical_points[1][0] - logical_points[0][0])
            self.motion.start_orientation = np.array([lane_yaw, 0.0, 0.0], dtype=np.float64)
            if self.clock.sim_time == 0.0:
                self.motion.orientation = self.motion.start_orientation.copy()
        self.flight_task.reset(self.motion.position)

    def add_flight_task_point(self, x: float, y: float, z: float | None = None) -> bool:
        if self.flight_task is None:
            self.set_flight_task({"points": []})
        if self.flight_task is None:
            return False
        self.flight_task.add_point(float(x), float(y), self.flight_altitude if z is None else float(z))
        self.flight_task.reset_at_position(self.motion.position)
        return True

    def flight_task_status(self) -> dict | None:
        if self.flight_task is None:
            return None
        status = self.flight_task.status()
        status["points"] = [self._meters_point_to_task(p) for p in self.flight_task.original_points]
        status["effective_points"] = [self._meters_point_to_task(p) for p in self.flight_task.points]
        status["control_source"] = self.control_source
        status["mode"] = self.control_mode.mode
        return status

    def flight_task_in_bounds(self, task: dict | None, margin_m: float = 0.0) -> bool:
        if not task:
            return False
        raw_points = task.get("points") or []
        if not raw_points:
            return False
        default_alt = float(task.get("altitude", task.get("altitude_m", self.flight_altitude)))
        minx, miny, maxx, maxy = self.input.extent_m
        margin = max(0.0, float(margin_m))
        for p in raw_points:
            point = self._task_point_to_meters(p, default_alt)
            if point is None:
                return False
            x, y, _ = point
            if not (minx - margin <= x <= maxx + margin and miny - margin <= y <= maxy + margin):
                return False
        return True

    def move_flight_task_point(self, index: int, x: float, y: float, z: float | None = None) -> bool:
        if self.flight_task is None or not self.flight_task.move_point(index, x, y, z):
            return False
        self.flight_task.reset_at_position(self.motion.position)
        return True

    def delete_flight_task_point(self, index: int) -> bool:
        if self.flight_task is None or not self.flight_task.delete_point(index):
            return False
        self.flight_task.reset_at_position(self.motion.position)
        return True

    def _control_position(self) -> tuple[tuple[float, float], str]:
        if self.nav_name is None:
            return (float(self.motion.position[0]), float(self.motion.position[1])), "gt"
        latlon = None
        if self.nav is not None and hasattr(self.nav, "latest"):
            latlon = self.nav.latest()
        inner = getattr(self.nav, "inner", self.nav)
        results = 0
        for attr in ("frames_results", "frames_processed"):
            if hasattr(inner, attr):
                try:
                    results = int(getattr(inner, attr))
                except Exception:
                    results = 0
                break
        if latlon is None or results == 0:
            return (float(self.motion.position[0]), float(self.motion.position[1])), "gt_fallback"
        x, y = self.input.to_meters(float(latlon[1]), float(latlon[0]))
        return (x, y), "nav"

    def _maybe_disable_gt_after_task_point(self, prev_segment: int | None) -> None:
        if (
            self.gt_disable_after_task_point <= 0
            or not self.gt_output_enabled
            or self.flight_task is None
            or prev_segment is None
        ):
            return
        point_no = int(self.gt_disable_after_task_point)
        point_count = len(self.flight_task.original_points)
        if point_no >= point_count:
            if self.flight_task.done:
                self.gt_output_enabled = False
        elif self.flight_task.logical_segment() >= point_no - 1:
            self.gt_output_enabled = False

    def step(self, sample_frame: bool = True) -> dict:
        if (
            self.control_mode.mode == "task"
            and self.flight_task is not None
            and self.flight_task.done
            and len(self.flight_task.points) >= 2
            and not self._task_resetting
        ):
            if not self.task_auto_reset:
                latest = dict(self.latest)
                latest["flight_task_complete"] = True
                latest["flight_task_reset"] = False
                self.latest = latest
                return latest
            self._task_resetting = True
            try:
                self.reset()
                latest = self.step(sample_frame=sample_frame)
                latest["flight_task_reset"] = True
                return latest
            finally:
                self._task_resetting = False

        prev_task_segment = self.flight_task.segment if self.flight_task is not None else None
        dt, sim_time = self.clock.step()
        self._nav_dt += dt
        if self.gt_auto_disable_after > 0.0 and self.gt_output_enabled and sim_time >= self.gt_auto_disable_after:
            self.gt_output_enabled = False
        wind = self.wind_model.step(dt)
        if not self.wind_enabled:
            wind = {"speed": 0.0, "dir": wind["dir"]}
        motion_wind = wind
        if self.start_pause_seconds > 0.0 and sim_time <= self.start_pause_seconds:
            self.control_source = "paused"
            self.motion.velocity = np.zeros(3, dtype=np.float64)
            command = {
                "target_speed": 0.0,
                "target_height": float(self.motion.position[2]),
                "target_orientation": tuple(self.motion.orientation),
            }
            motion_wind = None
        elif self.control_mode.mode == "task" and self.flight_task is not None:
            control_pos, source = self._control_position()
            command = self.flight_task.step(
                dt,
                control_pos,
                float(self.motion.position[2]),
                float(self.motion.orientation[0]),
                wind,
            )
            self.control_source = source
            self._maybe_disable_gt_after_task_point(prev_task_segment)
        else:
            command = self.control_mode.select(
                self.manual_command, self.sim_controls.step(dt, self.motion.position)
            )
            self.control_source = "simulated" if self.control_mode.mode == "simulated" else "manual"
        gt = self.motion.step(dt, command, motion_wind)
        readings = self.sensors.read(gt, dt, velocity=self.motion.velocity, wind=wind)
        start = self.motion.start_position
        start_lon, start_lat = self.input.to_deg(float(start[0]), float(start[1]))
        starting_point = {
            "lat": float(start_lat),
            "lon": float(start_lon),
            "alt": float(start[2]),
        }
        readings["starting_point"] = starting_point
        truth = self.frame_truth.step(gt, dt, sim_time)
        frame = self.sampler.sample(gt, dt) if sample_frame else None
        if frame is not None and self.video is not None:
            self.video.add(frame)
        self.trail.append((float(gt[0]), float(gt[1])))
        gt_lon, gt_lat = self.input.to_deg(float(gt[0]), float(gt[1]))
        self.latest = {
            "gt": gt, "sensors": readings, "wind": wind, "frame": frame, "sim_time": sim_time,
            "starting_point": starting_point,
            "gt_lat": float(gt_lat),
            "gt_lon": float(gt_lon),
            "control_source": self.control_source,
            "yaw_target": float(wrap_angle(command.get("target_orientation", (0.0, 0.0, 0.0))[0])),
            "target_speed": float(command.get("target_speed", 0.0)),
            "target_height": float(command.get("target_height", self.flight_altitude)),
            "frame_truth": truth,
        }
        if self.nav is not None:
            self.latest["nav_geometry"] = self._nav_geometry()
            if self.last_est_latlon is not None:
                self.latest["est_latlon"] = self.last_est_latlon
        nav_input = None
        if self.nav is not None and frame is not None:
            try:
                nav_dt = self._nav_dt
                self._nav_dt = 0.0
                inp = NavigationInput(
                    frame=frame.copy(),
                    time=sim_time,
                    dt=nav_dt,
                    sensors=dict(readings),
                    gt=np.asarray(gt, dtype=float).copy() if self.gt_output_enabled else None,
                    truth=dict(truth) if (truth is not None and self.nav_provide_truth) else None,
                )
                nav_input = inp
                if hasattr(self.nav, "submit"):
                    self.nav.submit(inp)
                    latlon = self.nav.latest() if hasattr(self.nav, "latest") else None
                    if hasattr(self.nav, "error"):
                        err = self.nav.error()
                        if err:
                            self.latest["nav_error"] = err
                else:
                    latlon = self.nav.update(inp)
                if latlon is not None and latlon != self.last_est_latlon:
                    lat, lon = latlon
                    ex, ey = self.input.to_meters(float(lon), float(lat))
                    self.est_trail.append((float(ex), float(ey)))
                    self.latest["est_latlon"] = (float(lat), float(lon))
                    self.last_est_latlon = latlon
                self.latest["nav_geometry"] = self._nav_geometry()
                nav_inner = getattr(self.nav, "inner", self.nav)
                if nav_inner is not None and getattr(nav_inner, "last_conf", None) is not None:
                    self.latest["nav_conf"] = float(getattr(nav_inner, "last_conf"))
            except Exception as e:
                import traceback

                self.latest["nav_error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        if self.flight_task is not None:
            self.latest["flight_task"] = self.flight_task_status()
        if self.recorder is not None:
            self.recorder.add(self.latest, nav_input=nav_input)
        return self.latest

    def _apply_task_spawn_point(self) -> None:
        if self.control_mode.mode != "task" or self.flight_task is None or not self.flight_task.original_points:
            return
        x, y, z = self.flight_task.original_points[0]
        self.motion.start_position = np.array([float(x), float(y), float(z)], dtype=np.float64)

    def reset(self) -> None:
        self._apply_task_spawn_point()
        self.clock.reset()
        self.motion.reset()
        self.sensors.reset()
        self.wind_model.reset()
        self.sim_controls.reset()
        self.sampler.reset()
        self.frame_truth.reset()
        self.trail = []
        self.est_trail = []
        self.last_est_latlon = None
        self._nav_dt = 0.0
        self._sensor_attitude_filter = None
        if self.gt_auto_disable_after > 0.0 or self.gt_disable_after_task_point > 0:
            self.gt_output_enabled = True
        self.latest = {}
        if self.flight_task is not None:
            self.flight_task.reset(self.motion.position)
        if self.nav is not None:
            self.nav.reset()
