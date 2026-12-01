"""Input data node: configurable GeoTIFF source + local ENU meter frame."""
from __future__ import annotations

import math
import os
import threading
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import shapely
from .geotiff_rasterio import RasterioGeoTiff

_DEFAULT_GEOTIFF = "/home/user/sim_data/google_36.738281_55.543770_18km.vrt"
_SIM_GEOTIFF = "/home/user/sim_data/ortho.tif"
DEFAULT_GEOTIFF = _SIM_GEOTIFF if Path(_SIM_GEOTIFF).exists() else _DEFAULT_GEOTIFF


class InputData:
    """GeoTIFF input opened via the built-in rasterio reader.

    Exposes the dataset in a local ENU frame (meters) centered on the map
    centroid so the motion engine works in meters while sampling happens in
    the dataset CRS (EPSG:4326).

    Sampling is served from a cache of large native-resolution blocks
    (TILE_M meters each, LRU-capped): per-frame reads crop out of cached
    blocks instead of hitting the VRT, which keeps 30 fps sampling cheap.
    """

    TILE_M = 128.0  # cached block size in meters
    TILE_CAP = 16  # max cached blocks (~55 MB)

    CACHE_M = float(os.environ.get("SIM_CACHE_M", 1024.0))
    CACHE_MARGIN_M = float(os.environ.get("SIM_CACHE_MARGIN_M", 256.0))
    CACHE_MAX_M = float(os.environ.get("SIM_CACHE_MAX_M", 1536.0))
    CACHE_PAD_M = float(os.environ.get("SIM_CACHE_PAD_M", 512.0))

    def __init__(self, geotiff_path: str = DEFAULT_GEOTIFF, target_gsd: float | None = None):
        self.geotiff_path = Path(geotiff_path)
        if target_gsd is None:
            env_gsd = os.environ.get("SIM_TARGET_GSD")
            target_gsd = float(env_gsd) if env_gsd else None
        self.target_gsd = target_gsd
        self.tif = RasterioGeoTiff(self.geotiff_path, target_gsd=target_gsd)
        self.tif.calculate_overviews()  # required before get_overview()
        self.bounds = self.tif.bounds  # shapely polygon in dataset CRS
        self._read_lock = threading.Lock()  # rasterio datasets are not thread-safe
        self._tiles: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._cache_box: tuple[float, float, float, float] | None = None
        self._cache_arr: np.ndarray | None = None
        self.bounds = self.tif.bounds  # shapely polygon in dataset CRS
        c = self.bounds.centroid
        self.center = (float(c.x), float(c.y))  # lon, lat
        self.mpd_lat = 111320.0
        self.mpd_lon = 111320.0 * math.cos(math.radians(self.center[1]))
        self.gsd = float(target_gsd) if target_gsd is not None else float(self.tif.gsd)  # m / px
        minx, miny, maxx, maxy = self.bounds.bounds
        self.extent_m = (
            (minx - self.center[0]) * self.mpd_lon,
            (miny - self.center[1]) * self.mpd_lat,
            (maxx - self.center[0]) * self.mpd_lon,
            (maxy - self.center[1]) * self.mpd_lat,
        )

    def to_deg(self, x: float, y: float) -> tuple[float, float]:
        """Local ENU meters -> (lon, lat) in dataset CRS."""
        return self.center[0] + x / self.mpd_lon, self.center[1] + y / self.mpd_lat

    def to_meters(self, lon: float, lat: float) -> tuple[float, float]:
        """(lon, lat) in dataset CRS -> local ENU meters."""
        return (lon - self.center[0]) * self.mpd_lon, (lat - self.center[1]) * self.mpd_lat

    def _tile(self, ix: int, iy: int) -> np.ndarray:
        """Cached native-resolution block covering [ix*TILE_M,(iy)*TILE_M) .. +TILE_M."""
        key = (ix, iy)
        tiles = self._tiles
        if key in tiles:
            tiles.move_to_end(key)
            return tiles[key]
        tp = int(round(self.TILE_M / self.gsd))
        tile = np.zeros((tp, tp, 3), dtype=np.uint8)
        x0, y0 = ix * self.TILE_M, iy * self.TILE_M
        ex0, ey0, ex1, ey1 = self.extent_m
        cx0, cy0 = max(x0, ex0), max(y0, ey0)
        cx1, cy1 = min(x0 + self.TILE_M, ex1), min(y0 + self.TILE_M, ey1)
        if cx1 > cx0 and cy1 > cy0:
            ax, ay = self.to_deg(cx0, cy0)
            bx, by = self.to_deg(cx1, cy1)
            poly = shapely.box(min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))
            w = int(round((cx1 - cx0) / self.gsd))
            h = int(round((cy1 - cy0) / self.gsd))
            with self._read_lock:
                patch = self.tif.sample_bbox(poly, out_shape=(h, w))
                arr = np.asarray(patch.data)  # (3, h, w)
            arr = np.transpose(arr, (1, 2, 0))
            ox = int(round((cx0 - x0) / self.gsd))
            oy = int(round((y0 + self.TILE_M - cy1) / self.gsd))  # rows run north->south
            th = min(arr.shape[0], tp - oy)
            tw = min(arr.shape[1], tp - ox)
            tile[oy : oy + th, ox : ox + tw] = arr[:th, :tw]
        tiles[key] = tile
        if len(tiles) > self.TILE_CAP:
            tiles.popitem(last=False)
        return tile

    def _read_region(self, minx: float, miny: float, maxx: float, maxy: float) -> tuple[np.ndarray | None, tuple[float, float, float, float]]:
        ex0, ey0, ex1, ey1 = self.extent_m
        cx0, cy0 = max(minx, ex0), max(miny, ey0)
        cx1, cy1 = min(maxx, ex1), min(maxy, ey1)
        if cx1 <= cx0 or cy1 <= cy0:
            return None, (cx0, cy0, cx1, cy1)
        ax, ay = self.to_deg(cx0, cy0)
        bx, by = self.to_deg(cx1, cy1)
        poly = shapely.box(min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))
        w = max(1, int(round((cx1 - cx0) / self.gsd)))
        h = max(1, int(round((cy1 - cy0) / self.gsd)))
        with self._read_lock:
            patch = self.tif.sample_bbox(poly, out_shape=(h, w))
            arr = np.asarray(patch.data)  # (3, h, w)
        return np.transpose(arr, (1, 2, 0)), (cx0, cy0, cx1, cy1)

    def _ensure_cache(self, minx: float, miny: float, maxx: float, maxy: float) -> bool:
        ex0, ey0, ex1, ey1 = self.extent_m
        qx0, qy0 = max(minx, ex0), max(miny, ey0)
        qx1, qy1 = min(maxx, ex1), min(maxy, ey1)
        if qx1 <= qx0 or qy1 <= qy0:
            return False

        with self._cache_lock:
            box = self._cache_box
            if box is not None and qx0 >= box[0] and qy0 >= box[1] and qx1 <= box[2] and qy1 <= box[3]:
                return True

            margin = self.CACHE_MARGIN_M
            req_w, req_h = qx1 - qx0, qy1 - qy0
            w = min(self.CACHE_MAX_M, max(self.CACHE_M, req_w + 2.0 * margin))
            h = min(self.CACHE_MAX_M, max(self.CACHE_M, req_h + 2.0 * margin))

            cx, cy = (qx0 + qx1) / 2.0, (qy0 + qy1) / 2.0
            x0, x1 = cx - w / 2.0, cx + w / 2.0
            y0, y1 = cy - h / 2.0, cy + h / 2.0

            if x0 < ex0:
                x0 = ex0
                x1 = min(ex1, x0 + w)
            if x1 > ex1:
                x1 = ex1
                x0 = max(ex0, x1 - w)
            if y0 < ey0:
                y0 = ey0
                y1 = min(ey1, y0 + h)
            if y1 > ey1:
                y1 = ey1
                y0 = max(ey0, y1 - h)

            if x0 > qx0:
                x0 = min(ex0, qx0)
                x1 = min(ex1, x0 + w)
            if x1 < qx1:
                x1 = max(ex1, qx1)
                x0 = max(ex0, x1 - w)
            if y0 > qy0:
                y0 = min(ey0, qy0)
                y1 = min(ey1, y0 + h)
            if y1 < qy1:
                y1 = max(ey1, qy1)
                y0 = max(ey0, y1 - h)

            arr, actual = self._read_region(x0, y0, x1, y1)
            if arr is None:
                return False
            self._cache_box = actual
            self._cache_arr = arr
            return True

    def _sample_cached(self, poly_m: shapely.Polygon, out_shape: tuple[int, int]) -> np.ndarray | None:
        minx, miny, maxx, maxy = poly_m.bounds
        ex0, ey0, ex1, ey1 = self.extent_m
        qx0, qy0 = max(minx, ex0), max(miny, ey0)
        qx1, qy1 = min(maxx, ex1), min(maxy, ey1)
        if qx1 <= qx0 or qy1 <= qy0:
            return np.zeros((out_shape[0], out_shape[1], 3), dtype=np.uint8)
        if not self._ensure_cache(minx, miny, maxx, maxy):
            return None

        with self._cache_lock:
            box = self._cache_box
            arr = self._cache_arr
            if box is None or arr is None:
                return None

            full_w = max(1, int(round((maxx - minx) / self.gsd)))
            full_h = max(1, int(round((maxy - miny) / self.gsd)))
            valid_w = max(1, int(round((qx1 - qx0) / self.gsd)))
            valid_h = max(1, int(round((qy1 - qy0) / self.gsd)))

            c0 = int(round((qx0 - box[0]) / self.gsd))
            c1 = c0 + valid_w
            r0 = int(round((box[3] - qy1) / self.gsd))
            r1 = r0 + valid_h
            c0 = max(0, min(arr.shape[1], c0))
            c1 = max(0, min(arr.shape[1], c1))
            r0 = max(0, min(arr.shape[0], r0))
            r1 = max(0, min(arr.shape[0], r1))
            valid = arr[r0:r1, c0:c1]
            if valid.size == 0:
                return np.zeros((out_shape[0], out_shape[1], 3), dtype=np.uint8)

            if full_w <= valid_w and full_h <= valid_h:
                crop = valid[:full_h, :full_w]
            else:
                crop = np.zeros((full_h, full_w, 3), dtype=np.uint8)
                ox = max(0, min(full_w, int(round((qx0 - minx) / self.gsd))))
                oy = max(0, min(full_h, int(round((maxy - qy1) / self.gsd))))
                th = min(valid.shape[0], full_h - oy)
                tw = min(valid.shape[1], full_w - ox)
                if th > 0 and tw > 0:
                    crop[oy:oy + th, ox:ox + tw] = valid[:th, :tw]

            return cv2.resize(crop, (out_shape[1], out_shape[0]), interpolation=cv2.INTER_LINEAR)

    def _sample_tiles(self, poly_m: shapely.Polygon, out_shape: tuple[int, int]) -> np.ndarray:
        minx, miny, maxx, maxy = poly_m.bounds
        if not shapely.box(minx, miny, maxx, maxy).intersects(shapely.box(*self.extent_m)):
            return np.zeros((out_shape[0], out_shape[1], 3), dtype=np.uint8)
        tp = int(round(self.TILE_M / self.gsd))
        ix0, ix1 = math.floor(minx / self.TILE_M), math.floor(maxx / self.TILE_M)
        iy0, iy1 = math.floor(miny / self.TILE_M), math.floor(maxy / self.TILE_M)
        rows = []
        for iy in range(iy1, iy0 - 1, -1):  # top (north) block row first
            rows.append(np.hstack([self._tile(ix, iy) for ix in range(ix0, ix1 + 1)]))
        region = np.vstack(rows)
        base_x, top_y = ix0 * self.TILE_M, (iy1 + 1) * self.TILE_M
        c0 = max(0, int(round((minx - base_x) / self.gsd)))
        c1 = min(region.shape[1], int(round((maxx - base_x) / self.gsd)))
        r0 = max(0, int(round((top_y - maxy) / self.gsd)))
        r1 = min(region.shape[0], int(round((top_y - miny) / self.gsd)))
        crop = region[r0:r1, c0:c1]
        if crop.size == 0:
            return np.zeros((out_shape[0], out_shape[1], 3), dtype=np.uint8)
        return cv2.resize(crop, (out_shape[1], out_shape[0]), interpolation=cv2.INTER_LINEAR)

    def sample(self, poly_m: shapely.Polygon, out_shape: tuple[int, int]) -> np.ndarray:
        """Sample geotiff over a polygon given in local ENU meters -> (H, W, 3) uint8.

        Uses a large contiguous RAM cache window. The window is re-read only
        when the requested footprint leaves the cached box. Near the GeoTIFF
        border the box is clamped to the real extent, so border footprints do
        not force a re-read on every frame.
        """
        cached = self._sample_cached(poly_m, out_shape) if os.environ.get("SIM_CACHE_DISABLE") != "1" else None
        if cached is not None:
            return cached
        return self._sample_tiles(poly_m, out_shape)

    def overview(self, max_dim: int = 800) -> np.ndarray:
        """Whole-map minimap (H, W, 3) uint8 via a decimated overview zoom."""
        full_max = max(self.tif.shape[1], self.tif.shape[2])
        zoom = max(0, 21 - int(math.ceil(math.log2(max(full_max / max_dim, 1.0)))))
        with self._read_lock:
            arr = self.tif.get_overview(zoom=zoom)
        arr = np.asarray(arr.data if hasattr(arr, "data") else arr)  # (3, H, W)
        return np.transpose(arr, (1, 2, 0))

    def meters_to_overview_px(self, x: float, y: float, out_shape: tuple[int, int]) -> tuple[float, float]:
        """Local ENU meters -> (col, row) pixel in the overview image."""
        minx, miny, maxx, maxy = self.extent_m
        h, w = out_shape
        col = (x - minx) / (maxx - minx) * w
        row = (maxy - y) / (maxy - miny) * h  # image rows run north -> south
        return col, row
