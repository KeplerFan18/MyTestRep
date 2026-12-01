"""Navigation plugin interface."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class NavigationInput:
    frame: np.ndarray | None
    time: float
    dt: float
    sensors: dict[str, Any]
    gt: np.ndarray | None = None
    truth: dict[str, Any] | None = None


class NavigationSystem:
    name: str = "base"

    def reset(self) -> None:
        pass

    def update(self, inp: NavigationInput) -> tuple[float, float] | None:
        """Return estimated (lat, lon), or None if no estimate yet."""
        raise NotImplementedError

    def geometry(self) -> list[dict] | None:
        """Optional geographic overlays for the simulator map.

        Return primitives in WGS84 coordinates, for example:
        {"type": "point", "lat": ..., "lon": ..., "color": "#00ff88"},
        {"type": "line", "coords": [[lat, lon], ...], "color": "#ff8800"},
        {"type": "polygon", "coords": [[lat, lon], ...], "color": "#0088ff"}.
        """
        return None
