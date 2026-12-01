"""Minimal dead-reckoning navigation from differential-baro airspeed + magnetometer heading.

This is intentionally simple and useful as a boilerplate navigation plugin:

- it reads simulated `airspeed` from the differential baro sensor;
- it reads `mag` from the magnetometer and derives heading naively;
- it integrates position in simulator local meters;
- it returns `(lat, lon)` to the simulator.

It does not use images or external servers. It is not a real navigation system;
it is a minimal example showing the required plugin shape.
"""
from __future__ import annotations

import math

from simulator.navigation.base import NavigationInput, NavigationSystem


class DiffBaroMagNav(NavigationSystem):
    name = "diff_baro_mag_nav"

    def __init__(self, sim, config: dict):
        self.sim = sim
        self.config = config

        self.initial_from_gt = bool(config.get("initial_from_gt", True))
        self.initial_from_sim_start = bool(config.get("initial_from_sim_start", True))
        self.start_x_m = config.get("start_x_m")
        self.start_y_m = config.get("start_y_m")

        self.airspeed_key = str(config.get("airspeed_key", "airspeed"))
        self.mag_key = str(config.get("mag_key", "mag"))

        self.heading_offset_rad = math.radians(float(config.get("heading_offset_deg", 0.0)))
        self.heading_sign = float(config.get("heading_sign", -1.0))
        self.heading_tau = float(config.get("heading_tau", 0.5))

        self.dt_scale = float(config.get("dt_scale", 1.0))
        self.max_dt = float(config.get("max_dt", 1.0))

        self.wind_east_mps = float(config.get("wind_east_mps", 0.0))
        self.wind_north_mps = float(config.get("wind_north_mps", 0.0))

        self.fallback_ground_speed = bool(config.get("fallback_ground_speed", True))

        self.overlay_color = str(config.get("overlay_color", "#00ff88"))
        self.draw_overlay = bool(config.get("draw_overlay", True))
        self.draw_trail = bool(config.get("draw_trail", False))
        self.overlay_trail_len = int(config.get("overlay_trail_len", 1000))
        self.overlay_heading_m = float(config.get("overlay_heading_m", 50.0))

        self.trail_latlon: list[tuple[float, float]] = []
        self.x_m: float | None = None
        self.y_m: float | None = None
        self.heading_sin: float | None = None
        self.heading_cos: float | None = None
        self.last_est: tuple[float, float] | None = None
        self.last_error: str | None = None
        self.last_airspeed: float | None = None
        self.last_heading_deg: float | None = None

        self.frames_offered = 0
        self.frames_processed = 0
        self.frames_results = 0
        self.last_conf: float | None = None
        self.last_status: int | None = None

    def reset(self) -> None:
        self.x_m = None
        self.y_m = None
        self.heading_sin = None
        self.heading_cos = None
        self.last_est = None
        self.trail_latlon = []
        self.last_error = None
        self.last_airspeed = None
        self.last_heading_deg = None
        self.frames_offered = 0
        self.frames_processed = 0
        self.frames_results = 0
        self.last_conf = None
        self.last_status = None

    def close(self) -> None:
        self.reset()

    def latest(self) -> tuple[float, float] | None:
        return self.last_est

    def error(self) -> str | None:
        return self.last_error

    def geometry(self) -> list[dict] | None:
        if not self.draw_overlay or self.last_est is None:
            return None
        lat, lon = self.last_est
        items: list[dict] = []
        if self.draw_trail and len(self.trail_latlon) >= 2:
            items.append(
                {
                    "type": "line",
                    "coords": [[float(t_lat), float(t_lon)] for t_lat, t_lon in self.trail_latlon],
                    "color": self.overlay_color,
                    "label": "",
                    "style": {"width": 2},
                }
            )
        items.append(
            {
                "type": "point",
                "lat": float(lat),
                "lon": float(lon),
                "color": self.overlay_color,
                "label": "nav",
            }
        )
        if (
            self.overlay_heading_m > 0.0
            and self.x_m is not None
            and self.y_m is not None
            and self.heading_cos is not None
            and self.heading_sin is not None
        ):
            hx = float(self.x_m) + self.overlay_heading_m * float(self.heading_cos)
            hy = float(self.y_m) + self.overlay_heading_m * float(self.heading_sin)
            hlon, hlat = self.sim.input.to_deg(hx, hy)
            items.append(
                {
                    "type": "line",
                    "coords": [[float(lat), float(lon)], [float(hlat), float(hlon)]],
                    "color": self.overlay_color,
                    "label": "heading",
                }
            )
        return items

    def _initialize_position(self, inp: NavigationInput) -> bool:
        if self.start_x_m is not None and self.start_y_m is not None:
            self.x_m = float(self.start_x_m)
            self.y_m = float(self.start_y_m)
            return True
        start = (inp.sensors or {}).get("starting_point")
        if isinstance(start, dict) and "lat" in start and "lon" in start:
            self.x_m, self.y_m = self.sim.input.to_meters(float(start["lon"]), float(start["lat"]))
            return True
        if self.initial_from_gt and inp.gt is not None:
            self.x_m = float(inp.gt[0])
            self.y_m = float(inp.gt[1])
            return True
        if self.initial_from_sim_start:
            try:
                start = self.sim.motion.start_position
                self.x_m = float(start[0])
                self.y_m = float(start[1])
                return True
            except Exception:
                pass
        return False

    def _heading_from_mag(self, inp: NavigationInput) -> float | None:
        mag = (inp.sensors or {}).get(self.mag_key)
        if not isinstance(mag, (list, tuple)) or len(mag) < 2:
            return None
        mx = float(mag[0])
        my = float(mag[1])
        if math.hypot(mx, my) < 1e-6:
            return None
        return self.heading_sign * math.atan2(my, mx) + self.heading_offset_rad

    def _smooth_heading(self, heading: float, dt: float) -> float:
        if self.heading_tau <= 0.0 or self.heading_sin is None or self.heading_cos is None:
            self.heading_sin = math.sin(heading)
            self.heading_cos = math.cos(heading)
            return heading

        alpha = 1.0 - math.exp(-max(dt, 1e-6) / max(self.heading_tau, 1e-6))
        s = (1.0 - alpha) * self.heading_sin + alpha * math.sin(heading)
        c = (1.0 - alpha) * self.heading_cos + alpha * math.cos(heading)
        norm = math.hypot(s, c)
        if norm < 1e-6:
            self.heading_sin = math.sin(heading)
            self.heading_cos = math.cos(heading)
            return heading
        self.heading_sin = s / norm
        self.heading_cos = c / norm
        return math.atan2(self.heading_sin, self.heading_cos)

    def update(self, inp: NavigationInput) -> tuple[float, float] | None:
        self.frames_offered += 1
        try:
            if self.x_m is None or self.y_m is None:
                if not self._initialize_position(inp):
                    self.last_error = "no initial position available"
                    return None

            dt = min(max(float(inp.dt), 0.0), self.max_dt) * self.dt_scale
            if dt <= 0.0:
                return self.last_est

            sensors = inp.sensors or {}
            airspeed = sensors.get(self.airspeed_key)
            if airspeed is None and self.fallback_ground_speed and inp.gt is not None and self.last_est is not None:
                # Very rough fallback only; the normal path is the airspeed sensor.
                airspeed = 0.0
            airspeed = max(0.0, float(airspeed or 0.0))

            heading = self._heading_from_mag(inp)
            if heading is None and inp.gt is not None:
                heading = float(inp.gt[3])
            if heading is None:
                self.last_error = "no heading available"
                return self.last_est

            heading = self._smooth_heading(heading, dt)

            vx = airspeed * math.cos(heading) + self.wind_east_mps
            vy = airspeed * math.sin(heading) + self.wind_north_mps

            self.x_m += vx * dt
            self.y_m += vy * dt

            lon, lat = self.sim.input.to_deg(self.x_m, self.y_m)
            self.last_est = (float(lat), float(lon))
            if not self.trail_latlon or self.trail_latlon[-1] != self.last_est:
                self.trail_latlon.append(self.last_est)
                if self.overlay_trail_len > 0 and len(self.trail_latlon) > self.overlay_trail_len:
                    self.trail_latlon = self.trail_latlon[-self.overlay_trail_len :]
            self.last_airspeed = airspeed
            self.last_heading_deg = math.degrees(heading)
            self.last_conf = 1.0
            self.last_status = 0
            self.last_error = None
            self.frames_processed += 1
            self.frames_results += 1
            return self.last_est

        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            return self.last_est


def create(sim, config: dict):
    return DiffBaroMagNav(sim, config)
