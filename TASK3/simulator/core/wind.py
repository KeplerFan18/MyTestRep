"""Wind model node: random-but-gradual wind state."""
from __future__ import annotations

import numpy as np

from .geometry import wrap_angle


class WindModel:
    """Wind via Ornstein-Uhlenbeck process: speed mean-reverts around
    mean_speed while diffusing; direction does a slow angular random walk,
    so both change gradually rather than jumping.

    dir is a compass bearing in radians: 0 = north (+y), clockwise,
    pointing the way the wind BLOWS TO."""

    def __init__(
        self,
        seed=None,
        mean_speed: float = 5.0,
        speed_theta: float = 0.05,  # 1/s mean reversion (time constant ~20 s)
        speed_sigma: float = 0.8,  # m/s/sqrt(s) diffusion
        dir_sigma: float = 0.12,  # rad/sqrt(s) directional wander
        min_speed: float = 0.5,
        max_speed: float = 15.0,
    ):
        self.rng = np.random.default_rng(seed)
        self.mean_speed = mean_speed
        self.speed_theta = speed_theta
        self.speed_sigma = speed_sigma
        self.dir_sigma = dir_sigma
        self.min_speed = min_speed
        self.max_speed = max_speed
        self.speed = mean_speed
        self.dir = 0.0

    def reset(self) -> None:
        self.speed = self.mean_speed
        self.dir = 0.0

    def step(self, dt: float) -> dict:
        self.speed += (
            self.speed_theta * (self.mean_speed - self.speed) * dt
            + self.speed_sigma * np.sqrt(dt) * self.rng.normal()
        )
        self.speed = float(np.clip(self.speed, self.min_speed, self.max_speed))
        self.dir = wrap_angle(self.dir + self.dir_sigma * np.sqrt(dt) * self.rng.normal())
        return {"speed": self.speed, "dir": float(self.dir)}
