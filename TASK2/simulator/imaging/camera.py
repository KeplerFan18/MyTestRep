"""Camera parameters (data node) and shutter mode (decision node)."""
from __future__ import annotations

import math
from dataclasses import dataclass

IMX678_SENSOR_WIDTH_MM = 7.712
IMX678_SENSOR_HEIGHT_MM = 4.352
IMX678_PIXEL_SIZE_UM = 2.0
IMX678_MAX_FPS = 72.0
IMX678_DEFAULT_FPS = 30.0


@dataclass
class CameraParameters:
    """Simulated camera: fov, shutter model, motion blur severity, sensor noise.

    Default preset is Sony IMX678: 1920x1080 readout, rolling shutter, 30 fps
    default (72 fps maximum), 2 um native pixels. The default FOV is kept from
    the current reference convention f=35, f35=19.4, i.e. fov_x = 2*atan(18/f35).

    fov_y is derived from fov_x and the sensor aspect ratio so ground
    sampling is isotropic (no stretch/squish); set fov_y explicitly to override.
    """

    width: int = 1920
    height: int = 1080
    fov_x: float | None = None
    fov_y: float | None = None  # derived from aspect in __post_init__ when None
    shutter: str = "rolling"  # 'global' | 'rolling'
    rolling_severity: float = 1.0 / (2.0 * IMX678_DEFAULT_FPS)  # readout time in seconds
    motion_blur: float = 1.0 / (2.0 * IMX678_DEFAULT_FPS)  # exposure time in seconds
    noise: float = 2.0  # sensor noise sigma in uint8 levels
    sensor: str = "imx678"
    sensor_width_mm: float = IMX678_SENSOR_WIDTH_MM
    sensor_height_mm: float = IMX678_SENSOR_HEIGHT_MM
    pixel_size_um: float = IMX678_PIXEL_SIZE_UM
    focal_length_mm: float = 35.0
    focal_length_35mm_equiv: float = 19.4

    def __post_init__(self) -> None:
        if self.fov_x is None:
            self.fov_x = 2.0 * math.atan(18.0 / self.focal_length_35mm_equiv)
        if self.fov_y is None:
            self.fov_y = 2.0 * math.atan(math.tan(self.fov_x / 2.0) * self.height / self.width)


class ShutterMode:
    """Decision: selects the frame sampling model from camera parameters."""

    def select(self, params: CameraParameters) -> str:
        return "rolling" if params.shutter == "rolling" else "global"
