"""Optional terrain elevation sampler for barometer terrain bias."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import rasterio


class ElevationSampler:
    """Samples terrain elevation from a GeoTIFF/VRT/HGT in EPSG:4326.

    The simulator motion frame is local ENU meters centered at ``center_lonlat``.
    """

    def __init__(self, path: str, center_lonlat: tuple[float, float]):
        self.path = Path(path)
        self.src = rasterio.open(self.path)
        self.center_lon, self.center_lat = center_lonlat
        self.mpd_lat = 111320.0
        self.mpd_lon = 111320.0 * math.cos(math.radians(self.center_lat))
        self.band = 1
        self.nodata = self.src.nodata

    def elevation_m(self, x_m: float, y_m: float) -> float:
        lon = self.center_lon + float(x_m) / self.mpd_lon
        lat = self.center_lat + float(y_m) / self.mpd_lat
        vals = list(self.src.sample([(lon, lat)], indexes=[self.band]))
        if not vals:
            return 0.0
        val = float(vals[0][0])
        if self.nodata is not None and (not math.isfinite(val) or val == self.nodata):
            return 0.0
        return val

    def bias_m(self, x_m: float, y_m: float, start_x_m: float = 0.0, start_y_m: float = 0.0) -> float:
        return self.elevation_m(x_m, y_m) - self.elevation_m(start_x_m, start_y_m)
