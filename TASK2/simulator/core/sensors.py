"""Sensor engine node: IMU, barometer, magnetometer from GT 6DOF with noise."""
from __future__ import annotations

import math

import numpy as np

from .geometry import euler_to_rot, wrap_angle

G = 9.81


class SensorEngine:
    """Simulates IMU (accelerometer + gyroscope), barometer and magnetometer
    from motion model outputs with respect to sensor noise."""

    def __init__(
        self,
        accel_noise: float = 0.1,
        gyro_noise: float = 0.01,
        baro_noise: float = 0.5,
        airspeed_noise: float = 0.5,
        mag_noise: float = 1.0,
        mag_field: float = 50.0,
        mag_bias_deg: float = 0.0,
        mag_declination_deg: float = 0.0,
        mag_dip_deg: float = 0.0,
        mag_offset_deg: float = 1.5,
        baro_bias_max_m: float = 0.0,
        baro_bias_rw_m_sqrt_s: float = 0.3,
        baro_elevation_map: str | None = None,
        seed=None,
    ):
        self.rng = np.random.default_rng(seed)
        self.accel_noise = accel_noise
        self.gyro_noise = gyro_noise
        self.baro_noise = baro_noise
        self.airspeed_noise = airspeed_noise
        self.mag_noise = mag_noise
        self.mag_field = mag_field
        self.mag_bias_rad = math.radians(mag_bias_deg)
        self.mag_declination_rad = math.radians(mag_declination_deg)
        self.mag_dip_rad = math.radians(mag_dip_deg)
        self.mag_offset_deg = float(mag_offset_deg)
        self._mag_offset_body = self._make_mag_offset_body()
        self.baro_bias_max_m = baro_bias_max_m
        self.baro_bias_rw_m_sqrt_s = baro_bias_rw_m_sqrt_s
        self.baro_elevation_map = baro_elevation_map
        self.baro_elevation_sampler = None
        self.baro_elevation_start_m = 0.0
        self._prev_gt: np.ndarray | None = None
        self._baro_bias_m = 0.0

    def _make_mag_offset_body(self) -> np.ndarray:
        if self.mag_offset_deg <= 0.0 or self.mag_field <= 0.0:
            return np.zeros(3, dtype=float)
        angle = self.rng.uniform(0.0, 2.0 * math.pi)
        offset_field = self.mag_field * math.tan(math.radians(min(self.mag_offset_deg, 89.0)))
        return np.array(
            [
                offset_field * math.cos(angle),
                offset_field * math.sin(angle),
                0.0,
            ],
            dtype=float,
        )

    def set_mag_offset_deg(self, mag_offset_deg: float) -> None:
        self.mag_offset_deg = float(mag_offset_deg)
        self._mag_offset_body = self._make_mag_offset_body()

    def reset(self) -> None:
        self._prev_gt = None
        self._baro_bias_m = 0.0

    def read(self, gt: np.ndarray, dt: float, velocity: np.ndarray | None = None, wind: dict | None = None) -> dict:
        pos, att = gt[:3], gt[3:6]
        if self._prev_gt is not None:
            lin_accel = (pos - self._prev_gt[:3]) / dt
            rates = np.array([wrap_angle(a - b) for a, b in zip(att, self._prev_gt[3:6])]) / dt
        else:
            lin_accel = np.zeros(3)
            rates = np.zeros(3)
        self._prev_gt = gt.copy()

        R = euler_to_rot(*att)
        # specific force in body frame: accelerometer reads +1g upward at rest
        accel_body = R.T @ (lin_accel + np.array([0.0, 0.0, G])) + self.rng.normal(0.0, self.accel_noise, 3)
        gyro = rates + self.rng.normal(0.0, self.gyro_noise, 3)
        if self.baro_elevation_sampler is not None:
            self._baro_bias_m = float(self.baro_elevation_sampler(pos[0], pos[1]) - self.baro_elevation_start_m)
        elif self.baro_bias_max_m > 0.0:
            self._baro_bias_m += self.rng.normal(0.0, self.baro_bias_rw_m_sqrt_s * math.sqrt(max(dt, 1e-6)))
            self._baro_bias_m = float(np.clip(self._baro_bias_m, -self.baro_bias_max_m, self.baro_bias_max_m))
        baro = float(pos[2] + self._baro_bias_m + self.rng.normal(0.0, self.baro_noise))
        # Reality-like magnetometer: the geomagnetic field is fixed in the
        # world/ENU frame, and the sensor reports it in the rotating body frame.
        # ENU axes: x east, y north, z up. Declination is measured from east
        # toward north; positive dip means the field points downward.
        decl = self.mag_declination_rad + self.mag_bias_rad
        dip = self.mag_dip_rad
        horizontal = self.mag_field * math.cos(dip)
        mag_world = np.array(
            [
                horizontal * math.cos(decl),
                horizontal * math.sin(decl),
                -self.mag_field * math.sin(dip),
            ],
            dtype=float,
        )
        mag = R.T @ mag_world + self._mag_offset_body + self.rng.normal(0.0, self.mag_noise, 3)
        if velocity is not None:
            airspeed = math.hypot(float(velocity[0]), float(velocity[1]))
        elif self._prev_gt is not None:
            ground = (pos - self._prev_gt[:3]) / max(float(dt), 1e-6)
            airspeed = math.hypot(float(ground[0]), float(ground[1]))
        else:
            airspeed = 0.0
        airspeed = max(0.0, airspeed + float(self.rng.normal(0.0, self.airspeed_noise)))
        return {
            "accel": accel_body.tolist(),
            "gyro": gyro.tolist(),
            "baro": baro,
            "mag": mag.tolist(),
            "airspeed": airspeed,
        }
