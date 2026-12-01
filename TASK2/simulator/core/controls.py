"""Simulated controls node (open-loop stochastic) and control mode decision."""
from __future__ import annotations

import math

import numpy as np

from .geometry import wrap_angle


class SimulatedControls:
    """Open-loop stochastic command generator producing realistic-looking
    motion: OU-smoothed speed, waypoint navigation inside the map bounds,
    and altitude hold with occasional target changes (climbs/descents are
    rare dwell-separated events, not continuous wander).
    No sensor feedback required (design decision 2026-10-22)."""

    def __init__(
        self,
        cruise_speed: float = 10.0,
        cruise_height: float = 50.0,
        tau: float = 8.0,
        yaw_rate_sigma: float = 0.15,
        bounds: tuple[float, float, float, float] | None = None,
        height_dwell: tuple[float, float] = (30.0, 90.0),
        height_range: tuple[float, float] = (30.0, 120.0),
        seed=None,
    ):
        self.rng = np.random.default_rng(seed)
        self.cruise_speed = cruise_speed
        self.cruise_height = cruise_height
        self.tau = tau
        self.yaw_rate_sigma = yaw_rate_sigma
        self.bounds = bounds
        self.height_dwell = height_dwell
        self.height_range = height_range
        self.reset()

    def reset(self) -> None:
        self.speed = self.cruise_speed
        self.height_target = self.cruise_height
        self.height_timeout = float(self.rng.uniform(*self.height_dwell))
        self.yaw = 0.0
        self.waypoint: tuple[float, float] | None = None
        self.wp_timeout = 0.0

    def _ou(self, value: float, mean: float, sigma: float, tau: float, dt: float) -> float:
        theta = dt / tau
        return value + theta * (mean - value) + sigma * np.sqrt(2.0 * theta) * self.rng.normal()

    def _new_waypoint(self, position: np.ndarray | None = None) -> None:
        minx, miny, maxx, maxy = self.bounds
        margin = min(150.0, (maxx - minx) / 4, (maxy - miny) / 4)
        for _ in range(20):
            wp = (
                float(self.rng.uniform(minx + margin, maxx - margin)),
                float(self.rng.uniform(miny + margin, maxy - margin)),
            )
            # never pick a waypoint right on top of the UAV: that re-triggers
            # selection every step and makes target_yaw jump wildly
            if position is None or math.hypot(wp[0] - position[0], wp[1] - position[1]) > 250.0:
                self.waypoint = wp
                break
        else:
            self.waypoint = wp
        self.wp_timeout = float(self.rng.uniform(20.0, 60.0))

    def step(self, dt: float, position: np.ndarray | None = None) -> dict:
        self.speed = float(np.clip(self._ou(self.speed, self.cruise_speed, 4.0, self.tau, dt), 0.0, 400.0 / 3.6))
        self.height_timeout -= dt
        if self.height_timeout <= 0.0:
            self.height_target = float(self.rng.uniform(*self.height_range))
            self.height_timeout = float(self.rng.uniform(*self.height_dwell))
        if self.bounds is not None and position is not None:
            dist_to_wp = (
                math.hypot(position[0] - self.waypoint[0], position[1] - self.waypoint[1])
                if self.waypoint
                else float("inf")
            )
            if self.waypoint is None or self.wp_timeout <= 0.0 or dist_to_wp < 30.0:
                self._new_waypoint(position)
            self.wp_timeout -= dt
            self.yaw = math.atan2(self.waypoint[1] - position[1], self.waypoint[0] - position[0])
        else:
            self.yaw = wrap_angle(self.yaw + self._ou(0.0, 0.0, self.yaw_rate_sigma, 1.0, dt))
        return {
            "target_speed": self.speed,
            "target_height": self.height_target,
            "target_orientation": (self.yaw, 0.0, 0.0),
        }


class ControlMode:
    """Decision: selects the command source — manual control panel or
    simulated controls."""

    def __init__(self, mode: str = "manual"):
        self.mode = mode

    def select(self, manual: dict, simulated: dict) -> dict:
        return simulated if self.mode == "simulated" else manual
