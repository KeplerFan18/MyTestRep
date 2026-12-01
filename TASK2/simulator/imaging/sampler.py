"""Data sampler node: renders simulated camera frames from geotiff + pose."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import shapely

from ..core.geometry import euler_to_rot, wrap_angle


@dataclass
class WarpSpec:
    """Render mapping (2x3 affine or 3x3 homography), patch geometry, and the
    exact ground->pixel homography for GT flow decomposition."""

    render: np.ndarray
    pw: int
    ph: int
    poly: shapely.Polygon
    s: float
    minx: float
    maxy: float
    perspective: bool
    g2p: np.ndarray


class DataSampler:
    """Samples simulated camera frames from the geotiff using GT UAV 6DOF,
    camera parameters and the shutter mode decision (global vs rolling),
    including motion blur and sensor noise."""

    def __init__(self, input_data, camera_params, shutter_mode, rng: np.random.Generator | None = None, seed: int | None = None):
        self.input = input_data
        self.params = camera_params
        self.shutter_mode = shutter_mode
        self.seed = 0 if seed is None else int(seed)
        self.rng = rng or np.random.default_rng(self.seed)
        self._prev_gt: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_gt = None
        self.rng = np.random.default_rng(self.seed)
        cv2.setRNGSeed(self.seed)

    def _camera_axes(self, gt: np.ndarray):
        """Camera frame in ENU: optical (center ray), cam_x (image columns),
        cam_y (image rows, down). Image up = body forward, so forward flight
        flows the scene downward and yaw rotates the scene."""
        pos, att = gt[:3], gt[3:6]
        R = euler_to_rot(*att)
        optical = R @ np.array([0.0, 0.0, -1.0])  # nadir at zero attitude
        cam_x = R @ np.array([0.0, -1.0, 0.0])  # body right
        cam_y = R @ np.array([-1.0, 0.0, 0.0])  # opposite of body forward
        return pos, optical, cam_x, cam_y

    def _footprint(self, gt: np.ndarray) -> shapely.Polygon:
        """Ground footprint polygon (ENU meters) for pose gt."""
        pos, optical, cam_x, cam_y = self._camera_axes(gt)
        W, H = self.params.width, self.params.height
        fx = (W / 2.0) / np.tan(self.params.fov_x / 2.0)
        fy = (H / 2.0) / np.tan(self.params.fov_y / 2.0)
        pts = []
        for u in (-W / 2.0, W / 2.0):
            for v in (-H / 2.0, H / 2.0):
                d = optical + (u / fx) * cam_x + (v / fy) * cam_y
                if d[2] >= -1e-6:  # ray misses the ground: clamp toward nadir
                    d = optical - 1e-3 * cam_x
                    d = d / np.linalg.norm(d)
                t = -pos[2] / d[2]
                g = pos + t * d
                pts.append((float(g[0]), float(g[1])))
        ring = [pts[0], pts[1], pts[3], pts[2]]  # corner loop in consistent order
        poly = shapely.Polygon(ring)
        if not poly.is_valid or poly.area <= 0.0:
            poly = shapely.Polygon(ring).convex_hull
        return poly

    def warp(self, gt: np.ndarray) -> WarpSpec:
        """Warp spec for pose gt: render mapping (affine patch->output near
        nadir, 3x3 homography when pitch/roll nonzero), patch size, footprint
        polygon, sampling scale, patch-origin anchors, and the ground->pixel
        homography (exact for both paths). Public: frame_truth_warp rebuilds
        the exact same mapping for GT decomposition."""
        poly = self._footprint(gt)
        W, H = self.params.width, self.params.height
        alt = max(gt[2], 1.0)
        margin_m = max(2.0, alt * 0.01)
        poly = poly.buffer(margin_m, cap_style=3, join_style=2)
        minx, miny, maxx, maxy = poly.bounds
        # per-axis camera scales (output px per ground meter) from each fov
        alt = max(gt[2], 1.0)
        sx = (W / 2.0) / max(alt * np.tan(self.params.fov_x / 2.0), 1e-3)
        sy = (H / 2.0) / max(alt * np.tan(self.params.fov_y / 2.0), 1e-3)
        s = max(sx, sy)  # patch sampling scale
        pw = max(2, int(round((maxx - minx) * s)))
        ph = max(2, int(round((maxy - miny) * s)))
        if pw > 4096 or ph > 4096:
            s = min(4096.0 / max(maxx - minx, 1e-6), 4096.0 / max(maxy - miny, 1e-6))
            pw = max(2, int(round((maxx - minx) * s)))
            ph = max(2, int(round((maxy - miny) * s)))
        # map camera axes onto patch axes (patch cols->east, rows->south)
        pos, optical, cam_x, cam_y = self._camera_axes(gt)
        # ground(z=0)->pixel homography: u = fx*(d.cam_x)/depth + W/2,
        # depth = d.optical > 0 toward the ground (d = g - pos). Each row is
        # the linear functional l on (g - pos): [l0, l1, -l.pos].
        fx = (W / 2.0) / max(np.tan(self.params.fov_x / 2.0), 1e-3)
        fy = (H / 2.0) / max(np.tan(self.params.fov_y / 2.0), 1e-3)

        def _row(l):
            return [l[0], l[1], -l @ pos]

        g2p = np.array(
            [
                _row(fx * cam_x + (W / 2.0) * optical),
                _row(fy * cam_y + (H / 2.0) * optical),
                _row(optical),
            ]
        )
        perspective = abs(gt[4]) > 1e-3 or abs(gt[5]) > 1e-3
        if perspective:
            # patch(px,py) -> ground(minx+px/s, maxy-py/s) -> pixel
            m_pg = np.array([[1 / s, 0, minx], [0, -1 / s, maxy], [0, 0, 1]])
            render = g2p @ m_pg
        else:
            # near-nadir affine path (yaw warp + footprint crop)
            kx, ky = sx / s, sy / s
            m00, m01 = kx * cam_x[0], -kx * cam_x[1]  # camera col axis in (east, south) coords
            m10, m11 = ky * cam_y[0], -ky * cam_y[1]  # camera row axis in (east, south) coords
            cx, cy = (pos[0] - minx) * s, (maxy - pos[1]) * s  # nadir in patch coords
            dx, dy = W / 2.0, H / 2.0  # output (dst) center
            render = np.array(
                [[m00, m01, dx - m00 * cx - m01 * cy],
                 [m10, m11, dy - m10 * cx - m11 * cy]]
            )
        return WarpSpec(render, pw, ph, poly, s, minx, maxy, perspective, g2p)

    def _sample_at(self, gt: np.ndarray) -> np.ndarray:
        """Render the camera frame for pose gt by sampling the footprint AABB
        at camera scale, then mapping it to the output frame — affine yaw warp
        near nadir, perspective homography when pitch/roll nonzero."""
        spec = self.warp(gt)
        patch = self.input.sample(spec.poly, (spec.ph, spec.pw))
        W, H = self.params.width, self.params.height
        if spec.perspective:
            return cv2.warpPerspective(patch, spec.render, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.warpAffine(patch, spec.render, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def _compose_common_render(self, spec: WarpSpec, minx: float, maxy: float, s: float) -> np.ndarray:
        """Map a common patch (minx, maxy, s) through a per-pose warp spec."""
        scale = spec.s / s
        common_to_spec = np.array(
            [
                [scale, 0.0, (minx - spec.minx) * spec.s],
                [0.0, scale, (spec.maxy - maxy) * spec.s],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        if spec.perspective:
            return spec.render @ common_to_spec
        return (np.vstack([spec.render, [0.0, 0.0, 1.0]]) @ common_to_spec)[:2]

    def _warp_patch_to_output(self, patch: np.ndarray, render: np.ndarray, perspective: bool) -> np.ndarray:
        W, H = self.params.width, self.params.height
        if perspective:
            return cv2.warpPerspective(patch, render, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.warpAffine(patch, render, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def _rolling_frame(self, pose_at, readout: float, exposure: float, dt: float) -> np.ndarray:
        """Rolling shutter fast path for exposure <= dt: sample one common
        footprint patch, then warp it once for the top-row and bottom-row poses."""
        top_gt = pose_at(-0.5 * readout)
        bottom_gt = pose_at(0.5 * readout)
        top_spec = self.warp(top_gt)
        bottom_spec = self.warp(bottom_gt)
        tb = top_spec.poly.bounds
        bb = bottom_spec.poly.bounds
        minx = min(tb[0], bb[0])
        miny = min(tb[1], bb[1])
        maxx = max(tb[2], bb[2])
        maxy = max(tb[3], bb[3])
        s = max(top_spec.s, bottom_spec.s)
        pw = max(2, int(round((maxx - minx) * s)))
        ph = max(2, int(round((maxy - miny) * s)))
        if pw > 4096 or ph > 4096:
            s = min(4096.0 / max(maxx - minx, 1e-6), 4096.0 / max(maxy - miny, 1e-6))
            pw = max(2, int(round((maxx - minx) * s)))
            ph = max(2, int(round((maxy - miny) * s)))

        patch = self.input.sample(shapely.box(minx, miny, maxx, maxy), (ph, pw))
        top_render = self._compose_common_render(top_spec, minx, maxy, s)
        bottom_render = self._compose_common_render(bottom_spec, minx, maxy, s)
        top = self._warp_patch_to_output(patch, top_render, top_spec.perspective).astype(np.float32)
        bottom = self._warp_patch_to_output(patch, bottom_render, bottom_spec.perspective).astype(np.float32)
        w = np.linspace(0.0, 1.0, self.params.height, dtype=np.float32)[:, None, None]
        return (1.0 - w) * top + w * bottom

    def _motion_blur_frame(self, pose_at, center_t: float, exposure: float, dt: float) -> np.ndarray:
        if exposure <= dt:
            return self._sample_at(pose_at(center_t)).astype(np.float64)
        n = max(2, int(round(exposure / dt)))
        frame = np.zeros((self.params.height, self.params.width, 3), dtype=np.float64)
        for i in range(n):
            frame += self._sample_at(pose_at(center_t + exposure * ((i + 0.5) / n - 0.5)))
        return frame / n

    def sample(self, gt: np.ndarray, dt: float) -> np.ndarray:
        """Simulated frame (H, W, 3) uint8 for pose gt.

        Motion blur averages sub-exposure renders at fully advanced poses
        (translation + angular rates), so pixels farther from the rotation
        center smear more during yaw turns. Rolling shutter is modeled as a
        row-dependent exposure center: the top row is read earlier and the
        bottom row later, with motion blur applied around each row's center."""
        mode = self.shutter_mode.select(self.params)
        if self._prev_gt is not None:
            vel = (gt[:3] - self._prev_gt[:3]) / dt
            rates = np.array(
                [wrap_angle(a - b) for a, b in zip(gt[3:6], self._prev_gt[3:6])]
            ) / dt
        else:
            vel = np.zeros(3)
            rates = np.zeros(3)
        self._prev_gt = gt.copy()

        def pose_at(t: float) -> np.ndarray:
            p = gt.copy()
            p[:3] += vel * t
            p[3:6] = [wrap_angle(a + r * t) for a, r in zip(gt[3:6], rates)]
            return p

        exposure = max(self.params.motion_blur, 0.0)
        readout = max(self.params.rolling_severity, 0.0) if mode == "rolling" else 0.0

        if exposure <= dt and readout == 0.0 and self.params.noise == 0.0:
            return self._sample_at(gt)

        if mode == "rolling" and readout > 0.0 and exposure <= dt:
            # Treat gt as the center of the rolling readout: top rows are read
            # at -readout/2, bottom rows at +readout/2. Each row keeps its own
            # motion blur instead of mixing a blurred frame with a sharp end pose.
            frame = self._rolling_frame(pose_at, readout, exposure, dt)
        elif mode == "rolling" and readout > 0.0:
            top = self._motion_blur_frame(pose_at, -0.5 * readout, exposure, dt)
            bottom = self._motion_blur_frame(pose_at, 0.5 * readout, exposure, dt)
            w = np.linspace(0.0, 1.0, self.params.height)[:, None, None]
            frame = (1.0 - w) * top + w * bottom
        else:
            frame = self._motion_blur_frame(pose_at, 0.0, exposure, dt)

        if self.params.noise > 0.0:
            noise = np.zeros(frame.shape, dtype=np.float32)
            cv2.randn(noise, np.zeros(3, dtype=np.float32), np.full(3, self.params.noise, dtype=np.float32))
            frame = frame.astype(np.float32, copy=False) + noise
        return np.clip(frame, 0.0, 255.0).astype(np.uint8)
