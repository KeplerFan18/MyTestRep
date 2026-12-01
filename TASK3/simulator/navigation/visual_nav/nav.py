"""Visual-inertial navigation plugin with return-to-home, route overlay, and ideal reference point."""

import math
import threading
from dataclasses import dataclass

import cv2
import numpy as np
import shapely

from simulator.navigation.base import NavigationInput, NavigationSystem


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class ReferencePatch:
    name: str
    center_x: float
    center_y: float
    minx: float
    maxy: float
    gsd: float
    gray: np.ndarray
    keypoints: list
    descriptors: np.ndarray | None


@dataclass
class Keyframe:
    x_m: float
    y_m: float
    gsd: float
    width: int
    height: int
    keypoints: list
    descriptors: np.ndarray


class VisualNav(NavigationSystem):
    name = "visual_nav"

    def __init__(self, sim, config: dict):
        self.sim = sim
        self.config = config
        self._lock = threading.Lock()

        # Sensor / dead-reckoning parameters
        self.heading_sign = float(config.get("heading_sign", -1.0))
        self.heading_offset_rad = math.radians(float(config.get("heading_offset_deg", 0.0)))
        self.mag_comp_alpha = float(config.get("mag_comp_alpha", 0.05))
        self.max_dt = float(config.get("max_dt", 1.0))
        self.default_altitude_m = float(config.get("default_altitude_m", getattr(sim, "flight_altitude", 309.0)))

        # Visual odometry & wind estimation (tuned for urban wind compensation)
        self.use_visual_odometry = bool(config.get("use_visual_odometry", True))
        self.vo_scale_width = int(config.get("vo_scale_width", 320))
        self.vo_pos_alpha = float(config.get("vo_pos_alpha", 0.85))
        self.wind_alpha = float(config.get("wind_alpha", 0.25))
        self.max_wind_mps = float(config.get("max_wind_mps", 25.0))

        # GeoTIFF reference & keyframe matching (strong snap for tight path tracking)
        self.ref_gsd = float(config.get("ref_gsd", 1.0))
        self.ref_patch_radius_m = float(config.get("ref_patch_radius_m", 260.0))
        self.target_search_radius_m = float(config.get("target_search_radius_m", 360.0))
        self.min_match_inliers = int(config.get("min_match_inliers", 8))
        self.ref_snap_alpha = float(config.get("ref_snap_alpha", 0.92))
        self.kf_snap_alpha = float(config.get("kf_snap_alpha", 0.75))
        self.max_snap_jump_m = float(config.get("max_snap_jump_m", 160.0))
        self.keyframe_spacing_m = float(config.get("keyframe_spacing_m", 65.0))
        self.keyframe_search_radius_m = float(config.get("keyframe_search_radius_m", 160.0))
        self.match_every_n_frames = max(1, int(config.get("match_every_n_frames", 3)))

        # Mission, Return-to-Home & Auto-stop at HOME (60m on return leg only)
        self.auto_return_home = bool(config.get("auto_return_home", True))
        self.stop_on_home_arrival = bool(config.get("stop_on_home_arrival", True))
        self.home_stop_radius_m = float(config.get("home_stop_radius_m", 60.0))
        self.home_departure_min_m = float(config.get("home_departure_min_m", 120.0))

        # Ideal reference trajectory settings (kinematic, no wind/sensor/motor error, no GT)
        self.show_ideal_point = bool(config.get("show_ideal_point", True))
        self.ideal_speed_mps = float(config.get("ideal_speed_mps", 0.0))
        self.ideal_color = str(config.get("ideal_color", "#33bbff"))

        # Map overlay settings
        self.overlay_color = str(config.get("overlay_color", "#00ff88"))
        self.home_color = str(config.get("home_color", "#ffcc00"))
        self.route_color = str(config.get("route_color", "#ff66cc"))
        self.draw_overlay = bool(config.get("draw_overlay", True))
        self.draw_trail = bool(config.get("draw_trail", True))
        self.draw_route_to_next = bool(config.get("draw_route_to_next", True))
        self.overlay_trail_len = int(config.get("overlay_trail_len", 1500))

        # Camera intrinsics
        self.fov_x = math.radians(float(config.get("fov_x_deg", math.degrees(sim.camera.fov_x))))
        self.fov_y = math.radians(float(config.get("fov_y_deg", math.degrees(sim.camera.fov_y))))

        self._orb = cv2.ORB_create(nfeatures=700, fastThreshold=14)
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        self._init_state()

    def _init_state(self) -> None:
        self.x_m: float | None = None
        self.y_m: float | None = None
        self.heading_rad: float | None = None
        self.wind_east_mps: float = 0.0
        self.wind_north_mps: float = 0.0

        self.start_xy: tuple[float, float] | None = None
        self.mission_points_xy: list[tuple[float, float]] = []
        self.waypoint_refs: dict[int, ReferencePatch] = {}
        self.home_ref: ReferencePatch | None = None
        self._return_home_appended: bool = False
        self._stopped_on_home: bool = False
        self._left_home_zone: bool = False
        self.max_dist_from_home_m: float = 0.0

        self.ideal_x_m: float | None = None
        self.ideal_y_m: float | None = None
        self.ideal_seg_idx: int = 0
        self.ideal_done: bool = False
        self.ideal_trail_latlon: list[tuple[float, float]] = []

        self.prev_vo_gray: np.ndarray | None = None
        self.keyframes: list[Keyframe] = []
        self.last_kf_xy: tuple[float, float] | None = None
        self.match_points_latlon: list[tuple[float, float, str]] = []

        self.trail_latlon: list[tuple[float, float]] = []
        self.last_est: tuple[float, float] | None = None
        self.last_error: str | None = None
        self.last_conf: float | None = None
        self.last_status: int | None = None
        self.frames_offered = 0
        self.frames_processed = 0
        self.frames_results = 0

    def reset(self) -> None:
        with self._lock:
            self._init_state()

    def close(self) -> None:
        self.reset()

    def latest(self) -> tuple[float, float] | None:
        with self._lock:
            return self.last_est

    def error(self) -> str | None:
        with self._lock:
            return self.last_error

    def _extract_geotiff_reference(self, name: str, cx: float, cy: float) -> ReferencePatch | None:
        r = self.ref_patch_radius_m
        minx, maxx = cx - r, cx + r
        miny, maxy = cy - r, cy + r
        poly = shapely.box(minx, miny, maxx, maxy)
        px_size = max(64, int(round((2.0 * r) / self.ref_gsd)))
        patch_rgb = self.sim.input.sample(poly, (px_size, px_size))
        if patch_rgb is None or patch_rgb.size == 0:
            return None
        gray = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY)
        kp, des = self._orb.detectAndCompute(gray, None)
        return ReferencePatch(
            name=name,
            center_x=cx,
            center_y=cy,
            minx=minx,
            maxy=maxy,
            gsd=(2.0 * r) / float(px_size),
            gray=gray,
            keypoints=list(kp) if kp else [],
            descriptors=des,
        )

    def _append_return_home_to_task(self, ft, p0: tuple[float, float, float]) -> None:
        try:
            if hasattr(self.sim, "add_flight_task_point"):
                self.sim.add_flight_task_point(float(p0[0]), float(p0[1]), float(p0[2]))
            else:
                ft.add_point(float(p0[0]), float(p0[1]), float(p0[2]))
                ft.reset_at_position((self.x_m or float(p0[0]), self.y_m or float(p0[1]), float(p0[2])))
            self._return_home_appended = True
        except Exception:
            pass

    def _sync_mission_and_return_home(self, inp: NavigationInput) -> bool:
        sensors = inp.sensors or {}
        start = sensors.get("starting_point")
        if isinstance(start, dict) and "lat" in start and "lon" in start:
            sx, sy = self.sim.input.to_meters(float(start["lon"]), float(start["lat"]))
        elif inp.gt is not None:
            sx, sy = float(inp.gt[0]), float(inp.gt[1])
        else:
            pos = self.sim.motion.start_position
            sx, sy = float(pos[0]), float(pos[1])

        self.x_m = float(sx)
        self.y_m = float(sy)
        self.start_xy = (self.x_m, self.y_m)

        ft = getattr(self.sim, "flight_task", None)
        if ft is not None and len(getattr(ft, "original_points", [])) >= 1:
            orig = list(ft.original_points)
            if math.hypot(float(orig[0][0]) - sx, float(orig[0][1]) - sy) > 15.0:
                alt0 = float(orig[0][2])
                ft.set_points([(sx, sy, alt0)] + orig)
                ft.reset_at_position((sx, sy, alt0))
                orig = list(ft.original_points)

            p0 = orig[0]
            self.start_xy = (float(p0[0]), float(p0[1]))
            self.x_m, self.y_m = self.start_xy

            if len(orig) >= 2:
                last_p = orig[-1]
                dist_last_to_home = math.hypot(float(last_p[0]) - float(p0[0]), float(last_p[1]) - float(p0[1]))
                if self.auto_return_home and dist_last_to_home > 5.0 and not self._return_home_appended:
                    self._append_return_home_to_task(ft, p0)

            self.mission_points_xy = [(float(p[0]), float(p[1])) for p in ft.original_points]
        else:
            self.mission_points_xy = [self.start_xy]

        self.ideal_x_m, self.ideal_y_m = self.start_xy
        self.ideal_seg_idx = 0
        self.ideal_done = len(self.mission_points_xy) < 2

        self.home_ref = self._extract_geotiff_reference("HOME", self.start_xy[0], self.start_xy[1])
        self.waypoint_refs.clear()
        for idx, (wx, wy) in enumerate(self.mission_points_xy):
            if idx == 0:
                if self.home_ref is not None:
                    self.waypoint_refs[idx] = self.home_ref
                continue
            if math.hypot(wx - self.start_xy[0], wy - self.start_xy[1]) <= 5.0 and self.home_ref is not None:
                self.waypoint_refs[idx] = self.home_ref
            else:
                ref = self._extract_geotiff_reference(f"wp_{idx}", wx, wy)
                if ref is not None:
                    self.waypoint_refs[idx] = ref

        return True

    def _ensure_dynamic_task_updates(self) -> None:
        ft = getattr(self.sim, "flight_task", None)
        if ft is None or self.start_xy is None:
            return
        orig = list(getattr(ft, "original_points", []))
        if len(orig) >= 1 and math.hypot(float(orig[0][0]) - self.start_xy[0], float(orig[0][1]) - self.start_xy[1]) > 15.0:
            alt0 = float(orig[0][2])
            ft.set_points([(self.start_xy[0], self.start_xy[1], alt0)] + orig)
            ft.reset_at_position((self.x_m or self.start_xy[0], self.y_m or self.start_xy[1], alt0))
            orig = list(ft.original_points)

        if len(orig) >= 2:
            p0 = orig[0]
            last_p = orig[-1]
            dist_last_to_home = math.hypot(float(last_p[0]) - float(p0[0]), float(last_p[1]) - float(p0[1]))
            if self.auto_return_home and dist_last_to_home > 5.0 and not self._return_home_appended:
                self._append_return_home_to_task(ft, p0)
                orig = list(ft.original_points)

            if len(orig) != len(self.mission_points_xy):
                self.mission_points_xy = [(float(p[0]), float(p[1])) for p in orig]
                self.ideal_done = len(self.mission_points_xy) < 2
                for idx, (wx, wy) in enumerate(self.mission_points_xy):
                    if idx not in self.waypoint_refs:
                        ref = self._extract_geotiff_reference(f"wp_{idx}", wx, wy)
                        if ref is not None:
                            self.waypoint_refs[idx] = ref

    def _step_ideal_point(self, dt: float) -> None:
        if not self.show_ideal_point or self.ideal_x_m is None or self.ideal_y_m is None:
            return
        if self.ideal_done or len(self.mission_points_xy) < 2:
            return

        ft = getattr(self.sim, "flight_task", None)
        speed = self.ideal_speed_mps if self.ideal_speed_mps > 0.0 else (float(ft.speed) if ft is not None else 20.0)
        rem_dist = max(0.0, speed * dt)

        while rem_dist > 1e-6 and self.ideal_seg_idx < len(self.mission_points_xy) - 1:
            tx, ty = self.mission_points_xy[self.ideal_seg_idx + 1]
            dx = tx - self.ideal_x_m
            dy = ty - self.ideal_y_m
            dist = math.hypot(dx, dy)
            if dist <= 1e-6:
                self.ideal_seg_idx += 1
                continue
            if rem_dist >= dist:
                self.ideal_x_m = tx
                self.ideal_y_m = ty
                rem_dist -= dist
                self.ideal_seg_idx += 1
            else:
                self.ideal_x_m += (dx / dist) * rem_dist
                self.ideal_y_m += (dy / dist) * rem_dist
                rem_dist = 0.0

        if self.ideal_seg_idx >= len(self.mission_points_xy) - 1:
            self.ideal_done = True

        ilon, ilat = self.sim.input.to_deg(self.ideal_x_m, self.ideal_y_m)
        pt = (float(ilat), float(ilon))
        if not self.ideal_trail_latlon or self.ideal_trail_latlon[-1] != pt:
            self.ideal_trail_latlon.append(pt)
            if self.overlay_trail_len > 0 and len(self.ideal_trail_latlon) > self.overlay_trail_len:
                self.ideal_trail_latlon = self.ideal_trail_latlon[-self.overlay_trail_len :]

    def _heading_from_mag(self, sensors: dict) -> float | None:
        mag = sensors.get("mag")
        if not isinstance(mag, (list, tuple)) or len(mag) < 2:
            return None
        mx, my = float(mag[0]), float(mag[1])
        if math.hypot(mx, my) < 1e-6:
            return None
        return _wrap_angle(self.heading_sign * math.atan2(my, mx) + self.heading_offset_rad)

    def _update_heading(self, sensors: dict, dt: float, gt: np.ndarray | None) -> float | None:
        mag_h = self._heading_from_mag(sensors)
        gyro = sensors.get("gyro")
        yaw_rate = float(gyro[0]) if isinstance(gyro, (list, tuple)) and len(gyro) >= 1 else 0.0

        if self.heading_rad is None:
            if mag_h is not None:
                self.heading_rad = mag_h
            elif gt is not None:
                self.heading_rad = float(gt[3])
            return self.heading_rad

        pred_h = _wrap_angle(self.heading_rad + yaw_rate * dt)
        if mag_h is not None:
            err = _wrap_angle(mag_h - pred_h)
            self.heading_rad = _wrap_angle(pred_h + self.mag_comp_alpha * err)
        else:
            self.heading_rad = pred_h
        return self.heading_rad

    def _estimate_vo_displacement(
        self, frame: np.ndarray, altitude_m: float, heading_rad: float
    ) -> tuple[float, float] | None:
        h, w = frame.shape[:2]
        scale = self.vo_scale_width / float(w)
        sw = max(64, int(round(w * scale)))
        sh = max(64, int(round(h * scale)))
        gray = cv2.cvtColor(cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)

        if self.prev_vo_gray is None:
            self.prev_vo_gray = gray
            return None

        pts_prev = cv2.goodFeaturesToTrack(
            self.prev_vo_gray, maxCorners=110, qualityLevel=0.02, minDistance=10, blockSize=7
        )
        if pts_prev is None or len(pts_prev) < 10:
            self.prev_vo_gray = gray
            return None

        pts_curr, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_vo_gray, gray, pts_prev, None, winSize=(19, 19), maxLevel=3
        )
        self.prev_vo_gray = gray
        if pts_curr is None or status is None:
            return None

        mask = status.ravel() == 1
        p0 = pts_prev[mask].reshape(-1, 2)
        p1 = pts_curr[mask].reshape(-1, 2)
        if len(p0) < 8:
            return None

        M, inliers = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.5)
        if M is None or inliers is None or int(inliers.sum()) < 7:
            return None

        cx, cy = sw / 2.0, sh / 2.0
        du = float(M[0, 0] * cx + M[0, 1] * cy + M[0, 2] - cx)
        dv = float(M[1, 0] * cx + M[1, 1] * cy + M[1, 2] - cy)

        fx = (sw / 2.0) / max(math.tan(self.fov_x / 2.0), 1e-3)
        fy = (sh / 2.0) / max(math.tan(self.fov_y / 2.0), 1e-3)

        dx_body = (altitude_m / fy) * dv
        dy_body = -(altitude_m / fx) * du

        c, s = math.cos(heading_rad), math.sin(heading_rad)
        dx_enu = dx_body * c - dy_body * s
        dy_enu = dx_body * s + dy_body * c
        return dx_enu, dy_enu

    def _prepare_north_up_frame(
        self, frame: np.ndarray, altitude_m: float, heading_rad: float
    ) -> np.ndarray:
        ground_w_m = 2.0 * altitude_m * math.tan(self.fov_x / 2.0)
        ground_h_m = 2.0 * altitude_m * math.tan(self.fov_y / 2.0)
        tw = max(64, int(round(ground_w_m / self.ref_gsd)))
        th = max(64, int(round(ground_h_m / self.ref_gsd)))

        gray = cv2.cvtColor(cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)

        angle_deg = math.degrees(heading_rad - math.pi / 2.0)
        diag = int(math.ceil(math.hypot(tw, th)))
        M = cv2.getRotationMatrix2D((tw / 2.0, th / 2.0), angle_deg, 1.0)
        M[0, 2] += (diag - tw) / 2.0
        M[1, 2] += (diag - th) / 2.0
        return cv2.warpAffine(gray, M, (diag, diag), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def _match_descriptors(self, kp_src, des_src, kp_dst, des_dst) -> tuple[np.ndarray, int] | None:
        if des_src is None or des_dst is None or len(kp_src) < 10 or len(kp_dst) < 10:
            return None
        matches = self._bf.knnMatch(des_src, des_dst, k=2)
        good = [pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < 0.76 * pair[1].distance]
        if len(good) < self.min_match_inliers:
            return None

        src_pts = np.float32([kp_src[m.queryIdx].pt for m in good])
        dst_pts = np.float32([kp_dst[m.trainIdx].pt for m in good])
        M, inliers = cv2.estimateAffinePartial2D(
            src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=4.5
        )
        if M is None or inliers is None:
            return None
        n_inliers = int(inliers.sum())
        if n_inliers < self.min_match_inliers:
            return None

        scale = math.hypot(float(M[0, 0]), float(M[0, 1]))
        if not (0.75 <= scale <= 1.35):
            return None
        return M, n_inliers

    def _match_against_reference(
        self, north_gray: np.ndarray, kp_cam, des_cam, ref: ReferencePatch
    ) -> tuple[float, float, int] | None:
        res = self._match_descriptors(kp_cam, des_cam, ref.keypoints, ref.descriptors)
        if res is None:
            return None
        M, n_inliers = res
        ch, cw = north_gray.shape[:2]
        px = float(M[0, 0] * (cw / 2.0) + M[0, 1] * (ch / 2.0) + M[0, 2])
        py = float(M[1, 0] * (cw / 2.0) + M[1, 1] * (ch / 2.0) + M[1, 2])
        est_x = ref.minx + px * ref.gsd
        est_y = ref.maxy - py * ref.gsd
        return est_x, est_y, n_inliers

    def _match_against_keyframes(
        self, north_gray: np.ndarray, kp_cam, des_cam
    ) -> tuple[float, float, int] | None:
        if not self.keyframes or self.x_m is None or self.y_m is None:
            return None

        candidates = sorted(
            self.keyframes,
            key=lambda kf: math.hypot(kf.x_m - self.x_m, kf.y_m - self.y_m),
        )
        best: tuple[float, float, int] | None = None
        ch, cw = north_gray.shape[:2]

        for kf in candidates[:3]:
            if math.hypot(kf.x_m - self.x_m, kf.y_m - self.y_m) > self.keyframe_search_radius_m:
                break
            res = self._match_descriptors(kp_cam, des_cam, kf.keypoints, kf.descriptors)
            if res is None:
                continue
            M, n_inliers = res
            px = float(M[0, 0] * (cw / 2.0) + M[0, 1] * (ch / 2.0) + M[0, 2])
            py = float(M[1, 0] * (cw / 2.0) + M[1, 1] * (ch / 2.0) + M[1, 2])
            dx_m = (px - kf.width / 2.0) * kf.gsd
            dy_m = (kf.height / 2.0 - py) * kf.gsd
            est_x = kf.x_m + dx_m
            est_y = kf.y_m + dy_m
            if best is None or n_inliers > best[2]:
                best = (est_x, est_y, n_inliers)
        return best

    def _update_home_departure_state(self, gt: np.ndarray | None) -> None:
        if self.start_xy is None:
            return
        hx, hy = self.start_xy
        dists = []
        if self.x_m is not None and self.y_m is not None:
            dists.append(math.hypot(self.x_m - hx, self.y_m - hy))
        if gt is not None and len(gt) >= 2:
            dists.append(math.hypot(float(gt[0]) - hx, float(gt[1]) - hy))
        if dists:
            cur_max = max(dists)
            if cur_max > self.max_dist_from_home_m:
                self.max_dist_from_home_m = cur_max
            if self.max_dist_from_home_m >= self.home_departure_min_m:
                self._left_home_zone = True

    def _is_returning_leg(self) -> bool:
        if not self._left_home_zone:
            return False
        ft = getattr(self.sim, "flight_task", None)
        if ft is None or not self._return_home_appended:
            return len(self.mission_points_xy) >= 3 and self.ideal_seg_idx >= len(self.mission_points_xy) - 2
        n_orig = len(getattr(ft, "original_points", []))
        # Return leg starts on the final segment leading back to HOME
        return n_orig >= 3 and (ft.logical_segment() >= n_orig - 2 or self.ideal_seg_idx >= n_orig - 2)

    def _stop_simulation_on_home_return(self, gt: np.ndarray | None) -> None:
        if not self.stop_on_home_arrival or self._stopped_on_home or self.start_xy is None:
            return
        if not self._is_returning_leg():
            return
        if gt is None or len(gt) < 2:
            return

        hx, hy = self.start_xy
        gt_dist_home = math.hypot(float(gt[0]) - hx, float(gt[1]) - hy)

        if gt_dist_home <= self.home_stop_radius_m:
            self._stopped_on_home = True
            if hasattr(self.sim, "paused"):
                self.sim.paused = True
            elif hasattr(self.sim, "pause") and callable(self.sim.pause):
                self.sim.pause()

    def update(self, inp: NavigationInput) -> tuple[float, float] | None:
        with self._lock:
            self.frames_offered += 1
            try:
                if self.x_m is None or self.y_m is None:
                    if not self._sync_mission_and_return_home(inp):
                        self.last_error = "no initial position available"
                        return None
                else:
                    self._ensure_dynamic_task_updates()

                dt = min(max(float(inp.dt), 0.0), self.max_dt)
                if dt <= 0.0:
                    return self.last_est

                self._step_ideal_point(dt)

                sensors = inp.sensors or {}
                airspeed = max(0.0, float(sensors.get("airspeed") or 0.0))
                altitude_m = max(10.0, float(sensors.get("baro") or self.default_altitude_m))

                heading = self._update_heading(sensors, dt, inp.gt)
                if heading is None:
                    self.last_error = "no heading available"
                    return self.last_est

                vx_air = airspeed * math.cos(heading)
                vy_air = airspeed * math.sin(heading)
                dx_dr = (vx_air + self.wind_east_mps) * dt
                dy_dr = (vy_air + self.wind_north_mps) * dt

                dx_step, dy_step = dx_dr, dy_dr
                if self.use_visual_odometry and inp.frame is not None:
                    vo_disp = self._estimate_vo_displacement(inp.frame, altitude_m, heading)
                    if vo_disp is not None:
                        vo_dx, vo_dy = vo_disp
                        if math.hypot(vo_dx, vo_dy) / max(dt, 1e-3) < 60.0:
                            w_e = vo_dx / dt - vx_air
                            w_n = vo_dy / dt - vy_air
                            if math.hypot(w_e, w_n) <= self.max_wind_mps:
                                self.wind_east_mps += self.wind_alpha * (w_e - self.wind_east_mps)
                                self.wind_north_mps += self.wind_alpha * (w_n - self.wind_north_mps)
                            dx_step = (1.0 - self.vo_pos_alpha) * dx_dr + self.vo_pos_alpha * vo_dx
                            dy_step = (1.0 - self.vo_pos_alpha) * dy_dr + self.vo_pos_alpha * vo_dy

                self.x_m += dx_step
                self.y_m += dy_step
                self._update_home_departure_state(inp.gt)

                conf = 0.65
                returning = self._is_returning_leg()
                if inp.frame is not None and (self.frames_offered % self.match_every_n_frames == 0):
                    north_gray = self._prepare_north_up_frame(inp.frame, altitude_m, heading)
                    kp_cam, des_cam = self._orb.detectAndCompute(north_gray, None)

                    if not returning and des_cam is not None and len(kp_cam) >= 18:
                        if (
                            self.last_kf_xy is None
                            or math.hypot(self.x_m - self.last_kf_xy[0], self.y_m - self.last_kf_xy[1])
                            >= self.keyframe_spacing_m
                        ):
                            kh, kw = north_gray.shape[:2]
                            self.keyframes.append(
                                Keyframe(
                                    x_m=self.x_m,
                                    y_m=self.y_m,
                                    gsd=self.ref_gsd,
                                    width=kw,
                                    height=kh,
                                    keypoints=list(kp_cam),
                                    descriptors=des_cam,
                                )
                            )
                            self.last_kf_xy = (self.x_m, self.y_m)

                    for idx, ref in self.waypoint_refs.items():
                        if idx == 0 and not returning:
                            continue
                        dist_ref = math.hypot(self.x_m - ref.center_x, self.y_m - ref.center_y)
                        if dist_ref <= self.target_search_radius_m:
                            match = self._match_against_reference(north_gray, kp_cam, des_cam, ref)
                            if match is not None:
                                mx, my, n_inl = match
                                jump = math.hypot(mx - self.x_m, my - self.y_m)
                                if jump <= self.max_snap_jump_m:
                                    self.x_m += self.ref_snap_alpha * (mx - self.x_m)
                                    self.y_m += self.ref_snap_alpha * (my - self.y_m)
                                    conf = min(1.0, 0.75 + n_inl / 100.0)
                                    mlon, mlat = self.sim.input.to_deg(mx, my)
                                    self.match_points_latlon.append((float(mlat), float(mlon), ref.name))
                                    break

                    if returning:
                        kf_match = self._match_against_keyframes(north_gray, kp_cam, des_cam)
                        if kf_match is not None:
                            mx, my, n_inl = kf_match
                            jump = math.hypot(mx - self.x_m, my - self.y_m)
                            if jump <= self.max_snap_jump_m:
                                self.x_m += self.kf_snap_alpha * (mx - self.x_m)
                                self.y_m += self.kf_snap_alpha * (my - self.y_m)
                                conf = min(1.0, 0.75 + n_inl / 100.0)
                                mlon, mlat = self.sim.input.to_deg(mx, my)
                                self.match_points_latlon.append((float(mlat), float(mlon), "kf"))

                if len(self.match_points_latlon) > 25:
                    self.match_points_latlon = self.match_points_latlon[-25:]

                lon, lat = self.sim.input.to_deg(self.x_m, self.y_m)
                self.last_est = (float(lat), float(lon))
                if not self.trail_latlon or self.trail_latlon[-1] != self.last_est:
                    self.trail_latlon.append(self.last_est)
                    if self.overlay_trail_len > 0 and len(self.trail_latlon) > self.overlay_trail_len:
                        self.trail_latlon = self.trail_latlon[-self.overlay_trail_len :]

                self._stop_simulation_on_home_return(inp.gt)

                self.last_conf = conf
                self.last_status = 1 if returning else 0
                self.last_error = None
                self.frames_processed += 1
                self.frames_results += 1
                return self.last_est

            except Exception as e:
                self.last_error = f"{type(e).__name__}: {e}"
                return self.last_est

    def geometry(self) -> list[dict] | None:
        with self._lock:
            if not self.draw_overlay or self.last_est is None:
                return None
            lat, lon = self.last_est
            items: list[dict] = []

            if self.start_xy is not None:
                hlon, hlat = self.sim.input.to_deg(self.start_xy[0], self.start_xy[1])
                items.append(
                    {
                        "type": "point",
                        "lat": float(hlat),
                        "lon": float(hlon),
                        "color": self.home_color,
                        "label": "HOME",
                        "style": {"radius": 6},
                    }
                )

            if self.draw_route_to_next and len(self.mission_points_xy) >= 2:
                ft = getattr(self.sim, "flight_task", None)
                next_idx = 1
                if ft is not None:
                    next_idx = min(len(self.mission_points_xy) - 1, ft.logical_segment() + 1)
                route_coords = [[float(lat), float(lon)]]
                for wx, wy in self.mission_points_xy[next_idx:]:
                    wlon, wlat = self.sim.input.to_deg(wx, wy)
                    route_coords.append([float(wlat), float(wlon)])
                if len(route_coords) >= 2:
                    items.append(
                        {
                            "type": "line",
                            "coords": route_coords,
                            "color": self.route_color,
                            "label": "route",
                            "style": {"width": 2, "dashed": True},
                        }
                    )

            if self.show_ideal_point and self.ideal_x_m is not None and self.ideal_y_m is not None:
                if len(self.ideal_trail_latlon) >= 2:
                    items.append(
                        {
                            "type": "line",
                            "coords": [[t_lat, t_lon] for t_lat, t_lon in self.ideal_trail_latlon],
                            "color": self.ideal_color,
                            "label": "",
                            "style": {"width": 1.5, "dashed": True},
                        }
                    )
                ilon, ilat = self.sim.input.to_deg(self.ideal_x_m, self.ideal_y_m)
                items.append(
                    {
                        "type": "point",
                        "lat": float(ilat),
                        "lon": float(ilon),
                        "color": self.ideal_color,
                        "label": "ideal",
                        "style": {"radius": 5},
                    }
                )

            if self.draw_trail and len(self.trail_latlon) >= 2:
                items.append(
                    {
                        "type": "line",
                        "coords": [[t_lat, t_lon] for t_lat, t_lon in self.trail_latlon],
                        "color": self.overlay_color,
                        "label": "",
                        "style": {"width": 2},
                    }
                )

            items.append(
                {
                    "type": "point",
                    "lat": float(lat),
                    "lon": float(lon),
                    "color": self.overlay_color,
                    "label": "nav",
                    "style": {"radius": 4},
                }
            )

            for mlat, mlon, kind in self.match_points_latlon[-6:]:
                items.append(
                    {
                        "type": "point",
                        "lat": mlat,
                        "lon": mlon,
                        "color": "#ff8800" if kind != "kf" else "#00ccff",
                        "label": kind,
                        "style": {"radius": 3},
                    }
                )

            return items


def create(sim, config: dict):
    return VisualNav(sim, config)