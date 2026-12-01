"""Minimal rasterio-based GeoTIFF/VRT reader for the simulator.

This replaces the external ``tiff_processing.GeoTif`` dependency with the small
subset of functionality needed by ``InputData``:

- bounds in the dataset CRS;
- native/target GSD;
- bbox sampling into an RGB uint8 array;
- whole-map overview sampling.

The simulator expects geographic datasets (EPSG:4326 lon/lat). If a projected
dataset is supplied, bounds are transformed to WGS84 for metadata, but sampling
still assumes the bbox is in the dataset CRS.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rasterio
import shapely
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds


class RasterioGeoTiff:
    def __init__(self, path: str | Path, target_gsd: float | None = None):
        self.path = Path(path)
        self.dataset = rasterio.open(str(self.path))
        self.target_gsd = float(target_gsd) if target_gsd is not None else None
        self.bounds = self._bounds_polygon()
        self.shape = (int(self.dataset.count), int(self.dataset.height), int(self.dataset.width))
        self.gsd = self._calculate_gsd()

    def _bounds_polygon(self) -> shapely.Polygon:
        left, bottom, right, top = self.dataset.bounds
        crs = self.dataset.crs
        if crs is not None and not crs.is_geographic:
            try:
                left, bottom, right, top = transform_bounds(crs, "EPSG:4326", left, bottom, right, top)
            except Exception:
                pass
        return shapely.box(left, bottom, right, top)

    def _calculate_gsd(self) -> float:
        if self.target_gsd is not None:
            return self.target_gsd
        res_x, res_y = self.dataset.res
        crs = self.dataset.crs
        if crs is not None and crs.is_geographic:
            lat = float(self.bounds.centroid.y)
            mpd_lat = 111320.0
            mpd_lon = 111320.0 * max(1e-6, abs(np.cos(np.radians(lat))))
            return float(max(abs(res_x) * mpd_lon, abs(res_y) * mpd_lat))
        return float(max(abs(res_x), abs(res_y)))

    def calculate_overviews(self) -> None:
        return None

    def sample_bbox(self, bbox: shapely.Polygon, out_shape: tuple[int, int] | None = None):
        left, bottom, right, top = bbox.bounds
        if out_shape is None:
            w = max(1, int(round((right - left) / max(self.gsd, 1e-9))))
            h = max(1, int(round((top - bottom) / max(self.gsd, 1e-9))))
        else:
            h, w = int(out_shape[0]), int(out_shape[1])
        window = from_bounds(left, bottom, right, top, self.dataset.transform)
        data = self.dataset.read(
            window=window,
            out_shape=(h, w),
            boundless=True,
            fill_value=0,
            resampling=Resampling.bilinear,
        )
        return SimpleNamespace(data=self._to_rgb(data))

    def get_overview(self, zoom: int = 21):
        zoom = int(zoom)
        scale = 2 ** max(0, 21 - zoom)
        w = max(1, int(self.dataset.width / scale))
        h = max(1, int(self.dataset.height / scale))
        data = self.dataset.read(
            out_shape=(h, w),
            boundless=True,
            fill_value=0,
            resampling=Resampling.bilinear,
        )
        return SimpleNamespace(data=self._to_rgb(data))

    def _to_rgb(self, data: np.ndarray) -> np.ndarray:
        if data.ndim == 2:
            data = data[np.newaxis, :, :]
        count = data.shape[0]
        if count == 1:
            data = np.repeat(data, 3, axis=0)
        elif count >= 3:
            data = data[:3]
        else:
            out = np.zeros((3, data.shape[1], data.shape[2]), dtype=data.dtype)
            out[:count] = data
            data = out

        if data.dtype != np.uint8:
            arr = data.astype(np.float32)
            finite = np.isfinite(arr)
            if finite.any():
                maxv = float(arr[finite].max())
                minv = float(arr[finite].min())
                if maxv <= 1.0:
                    arr *= 255.0
                elif maxv > 255.0:
                    span = max(maxv - minv, 1e-6)
                    arr = (arr - minv) / span * 255.0
            data = np.clip(arr, 0, 255).astype(np.uint8)
        return data

    def close(self) -> None:
        try:
            self.dataset.close()
        except Exception:
            pass
