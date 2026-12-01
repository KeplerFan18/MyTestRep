"""Simulation clock node: fixed sim timestep, wall-clock pacing by speed."""
from __future__ import annotations

import time


class SimulationClock:
    """Drives the simulation loop.

    dt is the fixed simulation timestep; sim_speed is a wall-clock time scale
    (1.0 = real time, >1 faster, <1 slower; very large values run unpaced).
    """

    def __init__(self, base_dt: float = 1.0 / 30.0, speed: float = 1.0):
        self.base_dt = base_dt
        self.speed = max(0.05, float(speed))
        self.sim_time = 0.0
        self._wall_next = time.monotonic()

    def set_speed(self, speed: float) -> None:
        self.speed = max(0.05, float(speed))

    def step(self) -> tuple[float, float]:
        """Advance simulation time, pace the wall clock, return (dt, sim_time)."""
        self.sim_time += self.base_dt
        self._wall_next += self.base_dt / self.speed
        delay = self._wall_next - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        return self.base_dt, self.sim_time

    def reset(self) -> None:
        self.sim_time = 0.0
        self._wall_next = time.monotonic()
