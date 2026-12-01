"""Motion engine node: constrained 6DOF motion responding to target commands."""
from __future__ import annotations

import math

import numpy as np

from .geometry import wrap_angle

G = 9.81


class MotionEngine:
    """Takes starting position/orientation/velocity plus kinematic constraints
    (max speed, max linear acceleration, max angular speed, max altitude) and,
    from runtime commands (target orientation, target speed, target height),
    transitions to them, outputting current GT_6DOF = [x, y, z, yaw, pitch, roll]."""

    def __init__(
        self,
        start_position=(0.0, 0.0, 50.0),
        start_orientation=(0.0, 0.0, 0.0),
        start_velocity=(0.0, 0.0, 0.0),
        max_speed: float = 400.0 / 3.6,
        max_linear_accel: float = 5.0,
        max_angular_speed: float = 0.3,
        max_altitude: float = 500.0,
        min_altitude: float = 1.0,
        max_vertical_speed: float = 3.0,
        max_vertical_accel: float | None = None,
        max_roll: float = math.radians(30.0),
        max_pitch: float = math.radians(20.0),
        turn_tau: float = 1.5,
    ):
        self.start_position = np.array(start_position, dtype=np.float64)
        self.start_orientation = np.array(start_orientation, dtype=np.float64)
        self.start_velocity = np.array(start_velocity, dtype=np.float64)
        self.max_speed = max_speed
        self.max_linear_accel = max_linear_accel
        self.max_angular_speed = max_angular_speed
        self.max_altitude = max_altitude
        self.min_altitude = min_altitude
        self.max_vertical_speed = max_vertical_speed
        self.max_vertical_accel = float(max_linear_accel if max_vertical_accel is None else max_vertical_accel)
        # attitude control severity (UAV-motion-model dependent):
        # max bank/pitch limit the coordinated-turn rate and climb pitch;
        # turn_tau is the heading-error response time of the guidance demand.
        self.max_roll = max_roll
        self.max_pitch = max_pitch
        self.turn_tau = turn_tau
        self.reset()

    def reset(self) -> None:
        self.position = self.start_position.copy()
        self.orientation = self.start_orientation.copy()  # yaw, pitch, roll
        self.velocity = self.start_velocity.copy()

    def step(self, dt: float, command: dict, wind: dict | None = None) -> np.ndarray:
        target_att = np.array(command.get("target_orientation", self.orientation), dtype=np.float64)
        target_speed = float(command.get("target_speed", 0.0))
        target_height = max(float(command.get("target_height", self.position[2])), self.min_altitude)
        v = max(float(np.linalg.norm(self.velocity[:2])), 0.5)

        # Guidance demand: heading error -> demanded turn rate over response
        # time turn_tau. The bank limit caps the achievable turn rate:
        # omega <= g*tan(max_roll)/v (coordinated turn).
        yaw_err = wrap_angle(target_att[0] - self.orientation[0])
        omega_max = min(self.max_angular_speed, G * math.tan(self.max_roll) / v)
        omega_cmd = float(np.clip(yaw_err / max(self.turn_tau, dt), -omega_max, omega_max))

        # Control commands (physics, not gains): coordinated-turn bank that
        # produces omega_cmd at speed v. Aviation sign convention: positive roll
        # is right-wing-down and produces a right/clockwise turn, i.e. negative
        # mathematical yaw rate. Climb/dive pitch = nose-up = negative euler
        # pitch (body forward z = -sin(pitch)).
        roll_cmd = -math.atan(omega_cmd * v / G)
        vz_cmd = float(np.clip(
            (target_height - self.position[2]) / max(dt * 5.0, 0.5),
            -self.max_vertical_speed,
            self.max_vertical_speed,
        ))
        pitch_cmd = float(np.clip(-math.atan2(vz_cmd, v), -self.max_pitch, self.max_pitch))

        # Attitude state: actuators slew roll/pitch toward the commands.
        max_step = self.max_angular_speed * dt
        self.orientation[2] += float(np.clip(roll_cmd - self.orientation[2], -max_step, max_step))
        self.orientation[1] += float(np.clip(pitch_cmd - self.orientation[1], -max_step, max_step))

        # Yaw FOLLOWS THE BANK (coordinated turn), it is not slewed directly:
        # this is the causal direction a real UAV flies, and it low-passes all
        # guidance wobble through the bank actuator instead of jittering the
        # trajectory (root cause of the roll/gyro jitter).
        omega = -G * math.tan(self.orientation[2]) / v
        self.orientation[0] = wrap_angle(self.orientation[0] + omega * dt)

        # Velocity tracks the body heading with limited acceleration. Horizontal
        # and vertical motion are limited separately so climbing does not steal
        # the commanded horizontal speed/acceleration budget.
        yaw = self.orientation[0]
        desired_h = np.array([math.cos(yaw) * target_speed, math.sin(yaw) * target_speed], dtype=float)
        accel_h = (desired_h - self.velocity[:2]) / dt
        a_h_norm = np.linalg.norm(accel_h)
        if a_h_norm > self.max_linear_accel:
            accel_h *= self.max_linear_accel / a_h_norm
        accel_v = float(np.clip((vz_cmd - self.velocity[2]) / dt, -self.max_vertical_accel, self.max_vertical_accel))
        self.velocity[:2] += accel_h * dt
        self.velocity[2] += accel_v * dt
        h_norm = np.linalg.norm(self.velocity[:2])
        if h_norm > self.max_speed:
            self.velocity[:2] *= self.max_speed / h_norm
        self.velocity[2] = float(np.clip(self.velocity[2], -self.max_vertical_speed, self.max_vertical_speed))

        self.position += self.velocity * dt
        if wind is not None and wind.get("speed", 0.0) > 0.0:
            # commanded velocity is airspeed; ground track drifts with wind.
            # wind dir = compass bearing (0 = north/+y, clockwise), blows toward dir
            d = wind["dir"]
            self.position += wind["speed"] * np.array([np.sin(d), np.cos(d), 0.0]) * dt
        if self.position[2] > self.max_altitude:
            self.position[2] = self.max_altitude
            if self.velocity[2] > 0.0:
                self.velocity[2] = 0.0
        if self.position[2] < self.min_altitude:
            self.position[2] = self.min_altitude
            if self.velocity[2] < 0.0:
                self.velocity[2] = 0.0

        return np.concatenate([self.position, self.orientation]).astype(np.float64)
