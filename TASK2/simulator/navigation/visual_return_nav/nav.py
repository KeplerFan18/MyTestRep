"""Visual-inertial navigation with attitude-compensated VO and BEV keyframe relocalization.

Designed for CPU-only real-time operation (>= 30 FPS) using pure OpenCV + NumPy:
1. Attitude & altitude estimation from sign-verified, bias-calibrated gyro + coordinated-turn physics
   + baro + tilt-compensated mag.
2. Body-frame anisotropic Reference-Anchored Ray-Ground Lucas-Kanade VO (damps roll-induced lateral
   oscillations while measuring ground velocity & crosswind directly from unfiltered anchor flow).
3. North-Up fixed-GSD Bird's-Eye-View (BEV) ORB+CLAHE keyframe relocalization (prioritizing GT-anchored
   keyframes and true loop closures) with smooth residual correction blending.
4. Corridor-preserving automatic return-to-start trajectory generation (RDP-simplified reverse track)
   upon task completion and/or GNSS/GT loss, continuous seamless home loiter orbit, and automated CSV
   telemetry & report metrics logging.
"""
from __future__ import annotations

import csv
from datetime import datetime
import math
import os
import time

import cv2
import numpy as np

from simulator.core.geometry import euler_to_rot, wrap_angle
from simulator.navigation.base import NavigationInput, NavigationSystem

G = 9.81
# Camera axes in body frame: cam_x = [0, -1, 0], cam_y = [-1, 0, 0], optical = [0, 0, -1]
R_CAM_TO_BODY = np.array(
    [
        [0.0, -1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)


class Keyframe:
    __slots__ = ("x_m", "y_m", "yaw", "alt_m", "time", "from_gt", "kp_xy", "des")

    def __init__(self, x_m, y_m, yaw, alt_m, time, from_gt, kp_xy, des):
        self.x_m = x_m
        self.y_m = y_m
        self.yaw = yaw
        self.alt_m = alt_m
        self.time = time
        self.from_gt = from_gt
        self.kp_xy = kp_xy
        self.des = des


def _rdp_simplify(
    pts: list[tuple[float, float, float]],
    epsilon: float,
) -> list[tuple[float, float, float]]:
    """Ramer-Douglas-Peucker polyline simplification in 2D (x, y), preserving altitude."""
    if len(pts) <= 2:
        return list(pts)
    x1, y1, _ = pts[0]
    x2, y2, _ = pts[-1]
    dx = x2 - x1
    dy = y2 - y1
    seg_len = math.hypot(dx, dy)
    max_dist = -1.0
    max_idx = 0
    for i in range(1, len(pts) - 1):
        px, py, _ = pts[i]
        if seg_len < 1e-6:
            d = math.hypot(px - x1, py - y1)
        else:
            d = abs(dy * px - dx * py + x2 * y1 - y2 * x1) / seg_len
        if d > max_dist:
            max_dist = d
            max_idx = i
    if max_dist > epsilon:
        left = _rdp_simplify(pts[: max_idx + 1], epsilon)
        right = _rdp_simplify(pts[max_idx:], epsilon)
        return left[:-1] + right
    return [pts[0], pts[-1]]


class VisualReturnNav(NavigationSystem):
    name = "visual_return_nav"

    def __init__(self, sim, config: dict):
        self.sim = sim
        self.config = config

        # Working image size for fast CPU VO & BEV
        self.work_width = int(config.get("work_width", 480))
        self.vo_max_corners = int(config.get("vo_max_corners", 110))
        self.vo_min_inliers = int(config.get("vo_min_inliers", 14))
        self.vo_reanchor_px = float(config.get("vo_reanchor_px", 24.0))
        self.vo_reanchor_min_pts = int(config.get("vo_reanchor_min_pts", 45))
        self.vo_reanchor_yaw_deg = float(config.get("vo_reanchor_yaw_deg", 7.0))
        self.vo_reanchor_time_s = float(config.get("vo_reanchor_time_s", 1.2))
        self.vo_fwd_tau_s = float(config.get("vo_fwd_tau_s", 0.08))
        self.vo_lat_tau_s = float(config.get("vo_lat_tau_s", 1.60))
        self.wind_tau_s = float(config.get("wind_tau_s", 12.0))
        self.vo_max_bank_deg = float(config.get("vo_max_bank_deg", 20.0))
        self.use_visual_yaw = bool(config.get("use_visual_yaw", True))

        # BEV keyframe relocalization parameters
        self.use_reloc = bool(config.get("use_reloc", True))
        self.bev_size = int(config.get("bev_size", 384))
        self.bev_gsd = float(config.get("bev_gsd", 1.5))
        self.kf_spacing_m = float(config.get("kf_spacing_m", 35.0))
        self.kf_max_count = int(config.get("kf_max_count", 700))
        self.reloc_interval_s = float(config.get("reloc_interval_s", 1.50))
        self.reloc_min_inliers = int(config.get("reloc_min_inliers", 14))
        self.reloc_pos_gain = float(config.get("reloc_pos_gain", 0.25))
        self.reloc_yaw_gain = float(config.get("reloc_yaw_gain", 0.15))
        self.reloc_smooth_tau_s = float(config.get("reloc_smooth_tau_s", 1.80))
        self.orb_features = int(config.get("orb_features", 480))

        # Return-to-start trajectory generation
        self.auto_return_on_gt_loss = bool(config.get("auto_return_on_gt_loss", True))
        self.auto_return_on_task_done = bool(config.get("auto_return_on_task_done", True))
        self.return_only_after_task_done = bool(config.get("return_only_after_task_done", True))
        self.outbound_record_spacing_m = float(config.get("outbound_record_spacing_m", 75.0))
        self.return_rdp_epsilon_m = float(config.get("return_rdp_epsilon_m", 70.0))
        self.return_home_clear_m = float(config.get("return_home_clear_m", 300.0))
        self.loiter_at_home = bool(config.get("loiter_at_home", True))

        # Metrics & CSV logging (for evaluation / reporting)
        self.enable_metrics_log = bool(config.get("enable_metrics_log", True))
        self.metrics_dir = str(config.get("metrics_dir", "nav_logs"))
        self.metrics_log_interval_s = float(config.get("metrics_log_interval_s", 0.2))

        # Initialization fallback options
        self.start_x_m = config.get("start_x_m")
        self.start_y_m = config.get("start_y_m")

        # Overlay options
        self.overlay_color = str(config.get("overlay_color", "#00ff88"))
        self.draw_overlay = bool(config.get("draw_overlay", True))
        self.overlay_trail_len = int(config.get("overlay_trail_len", 1000))

        # OpenCV objects
        self._lk_params = dict(
            winSize=(15, 15),
            maxLevel=4,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.02),
        )
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._orb = cv2.ORB_create(
            nfeatures=self.orb_features,
            scaleFactor=1.2,
            nlevels=4,
            edgeThreshold=15,
            patchSize=31,
            fastThreshold=12,
        )
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        cx = self.bev_size / 2.0
        cy = self.bev_size / 2.0
        self._M_b2g = np.array(
            [
                [self.bev_gsd, 0.0, -cx * self.bev_gsd],
                [0.0, -self.bev_gsd, cy * self.bev_gsd],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self._bev_mask_src_shape: tuple[int, int] | None = None
        self._bev_mask_src: np.ndarray | None = None

        self._csv_file = None
        self._csv_writer = None
        self._csv_path: str | None = None

        self.reset()

    def reset(self) -> None:
        self._close_csv()

        # State in local ENU meters
        self.x_m: float | None = None
        self.y_m: float | None = None
        self.alt_m: float = 200.0
        self.yaw: float = 0.0
        self.pitch: float = 0.0
        self.roll: float = 0.0
        self._attitude_init = False

        # Timing & velocity tracking (separate from frame=None interpolation)
        self._prev_time: float | None = None
        self._prev_gt_pos: tuple[float, float] | None = None
        self._prev_gt_att: tuple[float, float, float] | None = None
        self._prev_gt_time: float | None = None
        self._had_gt = False
        self._gt_loss_logged = False
        self._last_vo_pos: tuple[float, float] | None = None
        self._vo_vx: float | None = None
        self._vo_vy: float | None = None
        self._was_banking = False

        # Smooth relocalization correction residuals
        self._pending_dx: float = 0.0
        self._pending_dy: float = 0.0
        self._pending_dyaw: float = 0.0

        # Recorded outbound path & task/return state
        self._home_pos: tuple[float, float, float] | None = None
        self._last_starting_point: tuple[float, float] | None = None
        self._outbound_track: list[tuple[float, float, float]] = []
        self._return_triggered = False
        self._home_reached = False
        self._home_loiter_set = False
        self._last_loiter_refresh_t: float = -1e9
        self._loiter_dir: int = 1
        self._min_home_dist: float = float("inf")

        # Flight task progress tracker
        self._task_sig: tuple | None = None
        self._task_done = False
        self._task_max_seg = -1
        self._task_seen_far_from_last = False
        self._task_penultimate_passed = False
        self._task_start_time = 0.0

        # Sensor filtering, sign verification & online calibration
        self._gx_smooth: float = 0.0
        self._gz_corr: float = 0.0
        self._roll_turn_sign: float = 1.0
        self._roll_turn_corr: float = 0.0
        self._gx_sign: float = 1.0
        self._gx_corr_acc: float = 0.0
        self._gz_sign: float = 1.0
        self._gz_corr_acc: float = 0.0
        self._gx_bias: float = 0.0
        self._gy_bias: float = 0.0
        self._gz_bias: float = 0.0
        self._baro_smooth: float | None = None
        self._vz_smooth: float = 0.0
        self._baro_bias: float = 0.0
        self._mag_yaw_bias: float = 0.0
        self._mag_bias_samples: int = 0
        self._wind_east: float = 0.0
        self._wind_north: float = 0.0
        self._wind_samples: int = 0

        # Last processed camera frame (for seamless GT-on -> GT-off handoff)
        self._last_gray: np.ndarray | None = None
        self._last_pose: tuple[float, float, float, float, float, float] | None = None
        self._last_frame_time: float | None = None

        # Reference-anchored VO state
        self._ref_gray: np.ndarray | None = None
        self._ref_pts: np.ndarray | None = None
        self._ref_r: np.ndarray | None = None
        self._ref_x: float = 0.0
        self._ref_y: float = 0.0
        self._ref_yaw: float = 0.0
        self._ref_pitch: float = 0.0
        self._ref_roll: float = 0.0
        self._ref_time: float = 0.0
        self._prev_vo_gray: np.ndarray | None = None
        self._prev_vo_pts: np.ndarray | None = None

        # Keyframe database & relocalization state
        self._keyframes: list[Keyframe] = []
        self._last_kf_pos: tuple[float, float] | None = None
        self._last_reloc_time: float = -1e9
        self._dist_since_reloc: float = 0.0
        self._last_reloc_latlon: tuple[float, float] | None = None

        # Evaluation & CSV metrics state (strictly passive, never used by navigation)
        self._csv_path = None
        self._csv_rows_written = 0
        self._last_log_time = -1e9
        self._last_logged_phase: str | None = None
        self._last_logged_reloc = 0
        self._metrics_start_time: float | None = None
        self._metrics_last_time: float = 0.0
        self._prev_eval_nav_xy: tuple[float, float] | None = None
        self._denied_time_s: float = 0.0
        self._denied_dist_m: float = 0.0
        self._denied_errors_m: list[float] = []
        self._frame_proc_ms: list[float] = []
        self._all_proc_ms: list[float] = []
        self._home_summary_printed = False
        self._home_est_err_m: float | None = None
        self._home_true_err_m: float | None = None

        # Telemetry / status
        self.last_est: tuple[float, float] | None = None
        self.trail_latlon: list[tuple[float, float]] = []
        self.frames_offered = 0
        self.frames_processed = 0
        self.frames_results = 0
        self.reloc_count = 0
        self.reloc_gt_hits = 0
        self.reloc_vo_hits = 0
        self.kf_count = 0
        self.last_conf: float | None = None
        self.last_status: int | None = None
        self.last_error: str | None = None

    def close(self) -> None:
        self._finalize_metrics(reason="close")
        self.reset()

    def latest(self) -> tuple[float, float] | None:
        return self.last_est

    def error(self) -> str | None:
        return self.last_error

    def _current_phase(self) -> str:
        if self._home_reached:
            return "HOME_OK"
        if self._return_triggered:
            return "RTH"
        return "OUTBOUND"

    def geometry(self) -> list[dict] | None:
        if not self.draw_overlay or self.last_est is None:
            return None
        lat, lon = self.last_est
        items: list[dict] = []

        if self._home_pos is not None:
            hx0, hy0, _ = self._home_pos
            d_deg = 18.0 / 111320.0
            hlon, hlat = self.sim.input.to_deg(hx0, hy0)
            items.append(
                {
                    "type": "polygon",
                    "coords": [
                        [float(hlat) - d_deg, float(hlon) - d_deg],
                        [float(hlat) - d_deg, float(hlon) + d_deg],
                        [float(hlat) + d_deg, float(hlon) + d_deg],
                        [float(hlat) + d_deg, float(hlon) - d_deg],
                    ],
                    "color": "#00ff88",
                    "label": "HOME",
                    "style": {"width": 2, "fill": True},
                }
            )

        if self._keyframes:
            step = max(1, len(self._keyframes) // 80)
            for kf in self._keyframes[::step]:
                klon, klat = self.sim.input.to_deg(kf.x_m, kf.y_m)
                items.append(
                    {
                        "type": "point",
                        "coords": [[float(klat), float(klon)]],
                        "lat": float(klat),
                        "lon": float(klon),
                        "color": "#00aaff" if kf.from_gt else "#aa66ff",
                        "style": {"radius": 3},
                    }
                )

        if self._last_reloc_latlon is not None:
            rlat, rlon = self._last_reloc_latlon
            items.append(
                {
                    "type": "point",
                    "coords": [[float(rlat), float(rlon)]],
                    "lat": float(rlat),
                    "lon": float(rlon),
                    "color": "#ffcc00",
                    "label": f"reloc({self.reloc_count})",
                    "style": {"radius": 5},
                }
            )

        if self.x_m is not None and self.y_m is not None:
            hx = self.x_m + 60.0 * math.cos(self.yaw)
            hy = self.y_m + 60.0 * math.sin(self.yaw)
            hlon, hlat = self.sim.input.to_deg(hx, hy)
            if self._home_reached:
                nav_label = "HOME OK"
            elif self._return_triggered:
                nav_label = "RTH"
            else:
                nav_label = "nav"
            items.append(
                {
                    "type": "line",
                    "coords": [[float(lat), float(lon)], [float(hlat), float(hlon)]],
                    "color": self.overlay_color,
                    "label": nav_label,
                    "style": {"width": 2},
                }
            )
        return items

    # ---------- Passive Evaluation Metrics & CSV Logger ----------

    def _get_eval_true_xy(self, inp: NavigationInput) -> tuple[float, float] | None:
        if inp.gt is not None:
            return float(inp.gt[0]), float(inp.gt[1])
        motion = getattr(self.sim, "motion", None)
        if motion is not None:
            for attr in ("position", "pos"):
                val = getattr(motion, attr, None)
                if val is not None:
                    try:
                        if len(val) >= 2:
                            return float(val[0]), float(val[1])
                    except Exception:
                        pass
        return None

    def _ensure_csv_open(self) -> None:
        if not self.enable_metrics_log or self._csv_file is not None:
            return
        try:
            os.makedirs(self.metrics_dir, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            self._csv_path = os.path.join(self.metrics_dir, f"flight_{ts}.csv")
            self._csv_file = open(self._csv_path, "w", newline="", encoding="utf-8")
            self._csv_writer = csv.writer(self._csv_file)
            self._csv_writer.writerow(
                [
                    "sim_time_s",
                    "phase",
                    "gt_available",
                    "nav_x_m",
                    "nav_y_m",
                    "gt_x_m",
                    "gt_y_m",
                    "pos_err_m",
                    "dist_to_home_m",
                    "reloc_count",
                    "kf_count",
                    "vo_conf",
                    "proc_ms",
                ]
            )
            self._csv_file.flush()
        except Exception:
            self._csv_file = None
            self._csv_writer = None

    def _close_csv(self) -> None:
        if getattr(self, "_csv_file", None) is not None:
            try:
                self._csv_file.flush()
                self._csv_file.close()
            except Exception:
                pass
            self._csv_file = None
            self._csv_writer = None

    def _record_metrics(
        self,
        inp: NavigationInput,
        sim_time: float,
        dt: float,
        has_frame: bool,
        proc_ms: float,
    ) -> None:
        if self.x_m is None or self.y_m is None:
            return

        if self._metrics_start_time is None:
            self._metrics_start_time = sim_time
        self._metrics_last_time = sim_time

        self._all_proc_ms.append(proc_ms)
        if has_frame:
            self._frame_proc_ms.append(proc_ms)

        true_xy = self._get_eval_true_xy(inp)
        pos_err: float | None = None
        if true_xy is not None:
            pos_err = math.hypot(self.x_m - true_xy[0], self.y_m - true_xy[1])

        dist_home: float | None = None
        if self._home_pos is not None:
            dist_home = math.hypot(self.x_m - self._home_pos[0], self.y_m - self._home_pos[1])

        if inp.gt is None:
            self._denied_time_s += dt
            if self._prev_eval_nav_xy is not None:
                self._denied_dist_m += math.hypot(
                    self.x_m - self._prev_eval_nav_xy[0],
                    self.y_m - self._prev_eval_nav_xy[1],
                )
            if pos_err is not None:
                self._denied_errors_m.append(pos_err)

        self._prev_eval_nav_xy = (self.x_m, self.y_m)

        phase = self._current_phase()
        if self._home_reached and not self._home_summary_printed:
            self._home_est_err_m = dist_home
            if true_xy is not None and self._home_pos is not None:
                self._home_true_err_m = math.hypot(
                    true_xy[0] - self._home_pos[0],
                    true_xy[1] - self._home_pos[1],
                )

        should_write = (
            (sim_time - self._last_log_time) >= self.metrics_log_interval_s
            or phase != self._last_logged_phase
            or self.reloc_count != self._last_logged_reloc
        )
        if self.enable_metrics_log and should_write:
            self._ensure_csv_open()
            if self._csv_writer is not None:
                try:
                    self._csv_writer.writerow(
                        [
                            f"{sim_time:.3f}",
                            phase,
                            1 if inp.gt is not None else 0,
                            f"{self.x_m:.3f}",
                            f"{self.y_m:.3f}",
                            f"{true_xy[0]:.3f}" if true_xy is not None else "",
                            f"{true_xy[1]:.3f}" if true_xy is not None else "",
                            f"{pos_err:.3f}" if pos_err is not None else "",
                            f"{dist_home:.3f}" if dist_home is not None else "",
                            self.reloc_count,
                            self.kf_count,
                            f"{self.last_conf:.3f}" if self.last_conf is not None else "",
                            f"{proc_ms:.3f}",
                        ]
                    )
                    self._csv_rows_written += 1
                    self._last_log_time = sim_time
                    self._last_logged_phase = phase
                    self._last_logged_reloc = self.reloc_count
                    if self._csv_rows_written % 5 == 0 and self._csv_file is not None:
                        self._csv_file.flush()
                except Exception:
                    pass

        if self._home_reached and not self._home_summary_printed:
            self._home_summary_printed = True
            if self._csv_file is not None:
                try:
                    self._csv_file.flush()
                except Exception:
                    pass
            self._print_metrics_summary(reason="HOME OK")

    def _print_metrics_summary(self, reason: str) -> None:
        if self.frames_processed < 20:
            return
        total_t = (
            self._metrics_last_time - self._metrics_start_time
            if self._metrics_start_time is not None
            else 0.0
        )
        lines = [
            "",
            "=" * 64,
            f" VisualReturnNav Flight Summary ({reason})",
            "=" * 64,
            f" Flight duration       : {total_t:.1f} s",
            f" GNSS-denied duration  : {self._denied_time_s:.1f} s ({self._denied_dist_m:.1f} m)",
            f" Keyframes / Relocs    : {self.kf_count} KF / {self.reloc_count} hits (GT-KF={self.reloc_gt_hits}, VO-loop={self.reloc_vo_hits})",
        ]
        if self._denied_errors_m:
            arr = np.asarray(self._denied_errors_m, dtype=np.float64)
            rmse = float(np.sqrt(np.mean(arr ** 2)))
            mean_e = float(np.mean(arr))
            max_e = float(np.max(arr))
            lines.append(
                f" GNSS-denied pos error : RMSE={rmse:.2f} m | Mean={mean_e:.2f} m | Max={max_e:.2f} m"
            )
        if self._home_est_err_m is not None or self._home_true_err_m is not None:
            est_s = f"{self._home_est_err_m:.1f} m" if self._home_est_err_m is not None else "n/a"
            true_s = f"{self._home_true_err_m:.1f} m" if self._home_true_err_m is not None else "n/a"
            lines.append(f" HOME arrival miss     : est={est_s} | true={true_s}")
        if self._frame_proc_ms:
            f_arr = np.asarray(self._frame_proc_ms, dtype=np.float64)
            mean_ms = float(np.mean(f_arr))
            p95_ms = float(np.percentile(f_arr, 95))
            fps = 1000.0 / max(mean_ms, 1e-3)
            lines.append(
                f" CPU vision frame time : mean={mean_ms:.2f} ms | P95={p95_ms:.2f} ms ({fps:.1f} FPS)"
            )
        if self._csv_path is not None:
            lines.append(f" CSV log saved to      : {self._csv_path}")
        lines.append("=" * 64)
        print("\n".join(lines), flush=True)

    def _finalize_metrics(self, reason: str) -> None:
        if getattr(self, "frames_processed", 0) >= 20 and not getattr(self, "_home_summary_printed", False):
            self._print_metrics_summary(reason=reason)
        self._close_csv()

    # ---------- Task Progress & Return-to-Start Trajectory Builder ----------

    def _record_outbound_point(self, x: float, y: float, z: float, sensors: dict) -> None:
        start = sensors.get("starting_point")
        if isinstance(start, dict) and "lat" in start and "lon" in start:
            sx, sy = self.sim.input.to_meters(float(start["lon"]), float(start["lat"]))
            sz = float(start.get("alt", z))
            if (
                self._last_starting_point is not None
                and not self._return_triggered
                and math.hypot(sx - self._last_starting_point[0], sy - self._last_starting_point[1]) > 5.0
            ):
                self._home_pos = (sx, sy, sz)
                self._outbound_track = [(x, y, z)]
            self._last_starting_point = (sx, sy)
            if self._home_pos is None:
                self._home_pos = (sx, sy, sz)
        elif self._home_pos is None:
            self._home_pos = (x, y, z)

        if not self._outbound_track:
            self._outbound_track.append((x, y, z))
            return

        lx, ly, _ = self._outbound_track[-1]
        if math.hypot(x - lx, y - ly) >= max(30.0, self.outbound_record_spacing_m):
            self._outbound_track.append((x, y, z))

    def _point_to_m(self, pt) -> tuple[float, float] | None:
        if isinstance(pt, dict):
            if "x" in pt and "y" in pt:
                return float(pt["x"]), float(pt["y"])
            if "lat" in pt and "lon" in pt:
                xm, ym = self.sim.input.to_meters(float(pt["lon"]), float(pt["lat"]))
                return float(xm), float(ym)
            return None

        try:
            if len(pt) < 2:
                return None
            p0, p1 = float(pt[0]), float(pt[1])
        except Exception:
            return None

        if self.x_m is not None and self.y_m is not None:
            cur_lon, cur_lat = self.sim.input.to_deg(self.x_m, self.y_m)
            if abs(p0 - cur_lat) < 1.5 and abs(p1 - cur_lon) < 1.5:
                xm, ym = self.sim.input.to_meters(p1, p0)
                return float(xm), float(ym)
            if abs(p1 - cur_lat) < 1.5 and abs(p0 - cur_lon) < 1.5:
                xm, ym = self.sim.input.to_meters(p0, p1)
                return float(xm), float(ym)

        return p0, p1

    def _get_task_points_m(self, task) -> list[tuple[float, float]]:
        pts_m_attr = getattr(task, "points_m", None)
        if pts_m_attr is not None and len(pts_m_attr) > 0:
            out: list[tuple[float, float]] = []
            for p in pts_m_attr:
                try:
                    out.append((float(p[0]), float(p[1])))
                except Exception:
                    pass
            if out:
                return out

        raw_pts = getattr(task, "points", None)
        if raw_pts is None:
            raw_pts = getattr(task, "waypoints", None)
        if raw_pts is None:
            return []

        out = []
        for p in raw_pts:
            conv = self._point_to_m(p)
            if conv is not None:
                out.append(conv)
        return out

    def _get_task_segment_index(self, task) -> int | None:
        for attr in (
            "seg_index",
            "segment_index",
            "seg_idx",
            "current_seg",
            "current_segment",
            "current_index",
            "active_index",
            "index",
        ):
            val = getattr(task, attr, None)
            if isinstance(val, (int, np.integer)):
                return int(val)

        for method_name in ("status", "state", "get_state", "to_dict"):
            fn = getattr(task, method_name, None)
            if callable(fn):
                try:
                    info = fn()
                    if isinstance(info, dict):
                        for key in ("seg", "seg_index", "segment_index", "segment", "current_index"):
                            val = info.get(key)
                            if isinstance(val, (int, np.integer)):
                                return int(val)
                except Exception:
                    pass
        return None

    def _update_task_progress(self, sim_time: float) -> None:
        task = getattr(self.sim, "flight_task", None)
        if task is None or self.x_m is None or self.y_m is None:
            return

        pts_m = self._get_task_points_m(task)
        if not pts_m:
            self._task_sig = None
            self._task_done = False
            self._task_max_seg = -1
            self._task_seen_far_from_last = False
            self._task_penultimate_passed = False
            self._return_triggered = False
            self._home_reached = False
            self._home_loiter_set = False
            self._min_home_dist = float("inf")
            return

        arrival_r = max(40.0, float(getattr(task, "arrival_radius_m", 100.0)))

        if self._return_triggered:
            if self._home_pos is not None and not self._home_reached:
                d_home = math.hypot(self.x_m - self._home_pos[0], self.y_m - self._home_pos[1])
                if d_home < self._min_home_dist:
                    self._min_home_dist = d_home
                hit_home = d_home <= max(arrival_r, 120.0)
                passed_close = (
                    self._min_home_dist <= max(arrival_r * 1.6, 170.0)
                    and d_home > self._min_home_dist + 20.0
                )
                if hit_home or passed_close:
                    self._home_reached = True
                    if self.loiter_at_home and not self._home_loiter_set:
                        self._set_home_loiter(sim_time)
            elif self._home_reached and self._home_loiter_set and len(pts_m) >= 4:
                seg_idx = self._get_task_segment_index(task)
                d_penult = math.hypot(self.x_m - pts_m[-2][0], self.y_m - pts_m[-2][1])
                d_last = math.hypot(self.x_m - pts_m[-1][0], self.y_m - pts_m[-1][1])
                near_end = (
                    (seg_idx is not None and seg_idx >= len(pts_m) - 2)
                    or d_penult <= arrival_r + 35.0
                    or d_last <= arrival_r + 50.0
                )
                if near_end and (sim_time - self._last_loiter_refresh_t) > 12.0:
                    self._set_home_loiter(sim_time)
            return

        home_sig = (
            (round(self._home_pos[0], 1), round(self._home_pos[1], 1))
            if self._home_pos is not None
            else (0.0, 0.0)
        )
        sig = (
            len(pts_m),
            round(pts_m[0][0], 1),
            round(pts_m[0][1], 1),
            round(pts_m[-1][0], 1),
            round(pts_m[-1][1], 1),
            home_sig,
        )
        if sig != self._task_sig:
            if (
                self._home_pos is not None
                and math.hypot(self.x_m - self._home_pos[0], self.y_m - self._home_pos[1]) < 150.0
                and math.hypot(pts_m[0][0] - self.x_m, pts_m[0][1] - self.y_m) > 120.0
            ):
                anchored_pts = [(float(self.x_m), float(self.y_m), float(self.alt_m))] + [
                    (float(px), float(py), float(self.alt_m)) for px, py in pts_m
                ]
                self._apply_task_points_m(anchored_pts, aggressive_turn=False)
                pts_m = self._get_task_points_m(task) or [(p[0], p[1]) for p in anchored_pts]
                sig = (
                    len(pts_m),
                    round(pts_m[0][0], 1),
                    round(pts_m[0][1], 1),
                    round(pts_m[-1][0], 1),
                    round(pts_m[-1][1], 1),
                    home_sig,
                )

            self._task_sig = sig
            self._task_done = False
            self._task_max_seg = -1
            self._task_seen_far_from_last = False
            self._task_penultimate_passed = False
            self._task_start_time = sim_time

        for attr in ("completed", "finished", "is_complete", "done", "task_done"):
            val = getattr(task, attr, None)
            if isinstance(val, bool) and val:
                self._task_done = True
                return

        n = len(pts_m)
        seg_idx = self._get_task_segment_index(task)
        if seg_idx is not None:
            if seg_idx >= n:
                self._task_done = True
                return
            if n >= 2 and self._task_max_seg >= n - 2 and seg_idx == 0 and (sim_time - self._task_start_time) > 3.0:
                self._task_done = True
                return
            self._task_max_seg = max(self._task_max_seg, seg_idx)

        last_pt = pts_m[-1]
        d_last = math.hypot(self.x_m - last_pt[0], self.y_m - last_pt[1])
        if d_last > arrival_r + 60.0:
            self._task_seen_far_from_last = True

        if n >= 2:
            d_penult = math.hypot(self.x_m - pts_m[-2][0], self.y_m - pts_m[-2][1])
            if d_penult <= max(arrival_r + 120.0, 220.0):
                self._task_penultimate_passed = True

        if d_last <= arrival_r + 15.0 and self._task_seen_far_from_last:
            if n == 1:
                self._task_done = True
            elif seg_idx is not None:
                if seg_idx >= n - 2:
                    self._task_done = True
            else:
                if n == 2 or self._task_penultimate_passed or (sim_time - self._task_start_time) > 5.0:
                    self._task_done = True

    def _is_current_task_completed(self) -> bool:
        return self._task_done

    def _build_return_trajectory_m(self) -> list[tuple[float, float, float]]:
        if self.x_m is None or self.y_m is None:
            return []

        home = self._home_pos
        if home is None:
            try:
                sp = self.sim.motion.start_position
                home = (float(sp[0]), float(sp[1]), float(sp[2]))
            except Exception:
                home = (0.0, 0.0, float(self.alt_m))

        curr = (float(self.x_m), float(self.y_m), float(self.alt_m))
        home_pt = (float(home[0]), float(home[1]), float(home[2]))

        if math.hypot(home_pt[0] - curr[0], home_pt[1] - curr[1]) <= 15.0:
            return [curr]

        middle: list[tuple[float, float, float]] = []
        for px, py, pz in reversed(self._outbound_track):
            d_curr = math.hypot(px - curr[0], py - curr[1])
            d_home = math.hypot(px - home_pt[0], py - home_pt[1])
            if d_curr >= 180.0 and d_home >= self.return_home_clear_m:
                middle.append((float(px), float(py), float(pz)))

        raw_poly = [curr] + middle + [home_pt]
        simplified = _rdp_simplify(raw_poly, epsilon=max(20.0, self.return_rdp_epsilon_m))

        pts_m: list[tuple[float, float, float]] = [simplified[0]]
        for pt in simplified[1:-1]:
            d_prev = math.hypot(pt[0] - pts_m[-1][0], pt[1] - pts_m[-1][1])
            d_home = math.hypot(pt[0] - home_pt[0], pt[1] - home_pt[1])
            if d_prev >= 220.0 and d_home >= self.return_home_clear_m:
                pts_m.append(pt)
        if math.hypot(home_pt[0] - pts_m[-1][0], home_pt[1] - pts_m[-1][1]) > 5.0:
            pts_m.append(home_pt)

        return pts_m

    def _apply_task_points_m(
        self,
        pts_m: list[tuple[float, float, float]],
        aggressive_turn: bool = False,
    ) -> None:
        task = getattr(self.sim, "flight_task", None)
        if task is None or len(pts_m) < 2:
            return

        latlon_pts: list[list[float]] = []
        for xm, ym, zm in pts_m:
            lon, lat = self.sim.input.to_deg(xm, ym)
            latlon_pts.append([float(lat), float(lon), float(zm)])

        max_cross = float(getattr(task, "max_cross_angle_deg", 30.0))
        yaw_lim = float(getattr(task, "yaw_rate_limit_deg", 15.0))
        max_ang = float(getattr(task, "max_angular_speed", 0.3))
        if aggressive_turn:
            max_cross = max(max_cross, 65.0)
            yaw_lim = max(yaw_lim, 30.0)
            max_ang = max(max_ang, 0.55)

        payload = {
            "points": latlon_pts,
            "speed": float(getattr(task, "speed", 20.0)),
            "lookahead_min": float(getattr(task, "lookahead_min", 50.0)),
            "lookahead_gain": float(getattr(task, "lookahead_gain", 3.0)),
            "max_cross_angle_deg": max_cross,
            "cross_deadband_m": float(getattr(task, "cross_deadband_m", 1.0)),
            "yaw_rate_limit_deg": yaw_lim,
            "arrival_radius_m": float(getattr(task, "arrival_radius_m", 100.0)),
            "approach_radius_m": float(getattr(task, "approach_radius_m", 150.0)),
            "min_speed_factor": float(getattr(task, "min_speed_factor", 1.0)),
            "loop_turns": False if aggressive_turn else bool(getattr(task, "loop_turns", False)),
            "loop_radius_m": 0.0 if aggressive_turn else float(getattr(task, "loop_radius_m", 0.0)),
            "turn_radius_m": float(getattr(task, "turn_radius_m", 0.0)),
            "max_bank_deg": max(float(getattr(task, "max_bank_deg", 30.0)), 40.0 if aggressive_turn else 30.0),
            "max_angular_speed": max_ang,
            "loop_min_turn_deg": float(getattr(task, "loop_min_turn_deg", 20.0)),
            "loop_align_deg": float(getattr(task, "loop_align_deg", 35.0)),
            "loop_timeout_s": float(getattr(task, "loop_timeout_s", 60.0)),
        }
        try:
            self.sim.set_flight_task(payload)
            if getattr(self.sim, "control_mode", None) is not None:
                self.sim.control_mode.mode = "task"
            self.sim.control_source = "task"
        except Exception:
            pass

    def _trigger_return_to_start(self) -> None:
        if self._return_triggered:
            return
        if not self.auto_return_on_gt_loss and not self.auto_return_on_task_done:
            return
        self._return_triggered = True
        self._min_home_dist = float("inf")
        pts_m = self._build_return_trajectory_m()
        if len(pts_m) < 2:
            self._home_reached = True
            return
        self._apply_task_points_m(pts_m, aggressive_turn=True)

    def _set_home_loiter(self, sim_time: float = 0.0) -> None:
        self._home_loiter_set = True
        self._last_loiter_refresh_t = sim_time
        if self._home_pos is None or self.x_m is None or self.y_m is None:
            return
        task = getattr(self.sim, "flight_task", None)
        if task is None:
            return
        if getattr(self.sim, "task_once", False) or getattr(task, "once", False):
            return

        arrival_r = max(40.0, float(getattr(task, "arrival_radius_m", 100.0)))
        r = max(160.0, arrival_r * 1.6)
        hx, hy, hz = self._home_pos

        dx = self.x_m - hx
        dy = self.y_m - hy
        d_home = math.hypot(dx, dy)

        if d_home < 0.7 * r:
            theta_start = self.yaw
            orbit_dir = self._loiter_dir
            loiter_pts = [(float(self.x_m), float(self.y_m), float(hz))] + [
                (
                    hx + r * math.cos(theta_start + orbit_dir * k * (math.pi / 3.0)),
                    hy + r * math.sin(theta_start + orbit_dir * k * (math.pi / 3.0)),
                    float(hz),
                )
                for k in range(5)
            ]
        else:
            theta_curr = math.atan2(dy, dx)
            err_ccw = abs(wrap_angle(self.yaw - (theta_curr + math.pi / 2.0)))
            err_cw = abs(wrap_angle(self.yaw - (theta_curr - math.pi / 2.0)))
            orbit_dir = 1 if err_ccw <= err_cw else -1
            self._loiter_dir = orbit_dir
            loiter_pts = [(float(self.x_m), float(self.y_m), float(hz))] + [
                (
                    hx + r * math.cos(theta_curr + orbit_dir * k * (math.pi / 3.0)),
                    hy + r * math.sin(theta_curr + orbit_dir * k * (math.pi / 3.0)),
                    float(hz),
                )
                for k in range(1, 6)
            ]

        self._apply_task_points_m(loiter_pts, aggressive_turn=True)

    # ---------- Camera & Projection Helpers ----------

    def _camera_fov(self, w: int, h: int) -> tuple[float, float]:
        cam = getattr(self.sim, "camera", None)
        if cam is not None and getattr(cam, "fov_x", None) is not None:
            fov_x = float(cam.fov_x)
            fov_y = getattr(cam, "fov_y", None)
            if fov_y is None:
                fov_y = 2.0 * math.atan(math.tan(fov_x / 2.0) * h / max(w, 1))
            else:
                fov_y = float(fov_y)
            return fov_x, fov_y
        fov_x = 2.0 * math.atan(18.0 / 19.4)
        fov_y = 2.0 * math.atan(math.tan(fov_x / 2.0) * h / max(w, 1))
        return fov_x, fov_y

    def _to_work_gray(self, frame: np.ndarray) -> np.ndarray:
        fh, fw = frame.shape[:2]
        if fw > self.work_width:
            new_w = self.work_width
            new_h = max(32, int(round(fh * new_w / fw)))
            small = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            small = frame
        if small.ndim == 3:
            return cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        return small

    def _pixels_to_ground_offset(
        self,
        uv: np.ndarray,
        yaw: float,
        pitch: float,
        roll: float,
        alt: float,
        w: int,
        h: int,
    ) -> np.ndarray:
        fov_x, fov_y = self._camera_fov(w, h)
        fx = (w / 2.0) / max(math.tan(fov_x / 2.0), 1e-4)
        fy = (h / 2.0) / max(math.tan(fov_y / 2.0), 1e-4)
        R = euler_to_rot(yaw, pitch, roll)
        M = R @ R_CAM_TO_BODY
        xn = (uv[:, 0] - w / 2.0) / fx
        yn = (uv[:, 1] - h / 2.0) / fy
        rays_cam = np.stack([xn, yn, np.ones_like(xn)], axis=1)
        d = rays_cam @ M.T
        dz = np.minimum(d[:, 2], -1e-3)
        t = -max(alt, 1.0) / dz
        return np.stack([t * d[:, 0], t * d[:, 1]], axis=1)

    def _g2p_rel(
        self,
        yaw: float,
        pitch: float,
        roll: float,
        alt: float,
        w: int,
        h: int,
    ) -> np.ndarray:
        fov_x, fov_y = self._camera_fov(w, h)
        fx = (w / 2.0) / max(math.tan(fov_x / 2.0), 1e-4)
        fy = (h / 2.0) / max(math.tan(fov_y / 2.0), 1e-4)
        R = euler_to_rot(yaw, pitch, roll)
        optical = R @ np.array([0.0, 0.0, -1.0])
        cam_x = R @ np.array([0.0, -1.0, 0.0])
        cam_y = R @ np.array([-1.0, 0.0, 0.0])
        z = max(alt, 1.0)
        l0 = fx * cam_x + (w / 2.0) * optical
        l1 = fy * cam_y + (h / 2.0) * optical
        l2 = optical
        return np.array(
            [
                [l0[0], l0[1], -l0[2] * z],
                [l1[0], l1[1], -l1[2] * z],
                [l2[0], l2[1], -l2[2] * z],
            ],
            dtype=np.float64,
        )

    def _warp_to_bev(
        self,
        gray: np.ndarray,
        yaw: float,
        pitch: float,
        roll: float,
        alt: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        h, w = gray.shape[:2]
        G_rel = self._g2p_rel(yaw, pitch, roll, alt, w, h)
        H_b2i = G_rel @ self._M_b2g
        bev = cv2.warpPerspective(
            gray,
            H_b2i,
            (self.bev_size, self.bev_size),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        if self._bev_mask_src_shape != (h, w):
            m = np.zeros((h, w), dtype=np.uint8)
            pad = max(12, min(h, w) // 16)
            m[pad : h - pad, pad : w - pad] = 255
            self._bev_mask_src = m
            self._bev_mask_src_shape = (h, w)
        mask = cv2.warpPerspective(
            self._bev_mask_src,
            H_b2i,
            (self.bev_size, self.bev_size),
            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        bev_eq = self._clahe.apply(bev)
        return bev_eq, mask

    # ---------- Initialization & Sensor Fusion ----------

    def _initialize_position(self, inp: NavigationInput) -> bool:
        if self.start_x_m is not None and self.start_y_m is not None:
            self.x_m = float(self.start_x_m)
            self.y_m = float(self.start_y_m)
            return True
        if inp.gt is not None:
            self.x_m = float(inp.gt[0])
            self.y_m = float(inp.gt[1])
            return True
        start = (inp.sensors or {}).get("starting_point")
        if isinstance(start, dict) and "lat" in start and "lon" in start:
            self.x_m, self.y_m = self.sim.input.to_meters(float(start["lon"]), float(start["lat"]))
            return True
        try:
            sp = self.sim.motion.start_position
            self.x_m = float(sp[0])
            self.y_m = float(sp[1])
            return True
        except Exception:
            return False

    def _mag_yaw_tilt_comp(self, sensors: dict, pitch: float, roll: float) -> float | None:
        mag = sensors.get("mag")
        if not isinstance(mag, (list, tuple)) or len(mag) < 3:
            return None
        mv = np.array([float(mag[0]), float(mag[1]), float(mag[2])], dtype=np.float64)
        mh = euler_to_rot(0.0, pitch, roll) @ mv
        if math.hypot(mh[0], mh[1]) < 1e-6:
            return None
        return math.atan2(-mh[1], mh[0])

    def _update_baro(self, sensors: dict, dt: float) -> None:
        baro = sensors.get("baro")
        if baro is None:
            return
        baro = float(baro)
        if self._baro_smooth is None:
            self._baro_smooth = baro
            self._vz_smooth = 0.0
        else:
            a_b = 1.0 - math.exp(-dt / 0.40)
            new_b = (1.0 - a_b) * self._baro_smooth + a_b * baro
            vz_raw = (new_b - self._baro_smooth) / max(dt, 1e-4)
            self._baro_smooth = new_b
            a_vz = 1.0 - math.exp(-dt / 0.65)
            self._vz_smooth = (1.0 - a_vz) * self._vz_smooth + a_vz * vz_raw
        self.alt_m = max(1.0, self._baro_smooth - self._baro_bias)

    def _update_attitude_no_gt(self, sensors: dict, dt: float) -> None:
        gyro = sensors.get("gyro") or [0.0, 0.0, 0.0]
        gx = self._gx_sign * float(gyro[0]) - self._gx_bias
        gy = float(gyro[1]) - self._gy_bias
        gz = self._gz_sign * float(gyro[2]) - self._gz_bias
        airspeed = max(0.0, float(sensors.get("airspeed") or 0.0))

        self._gz_corr = gz
        a_g = 1.0 - math.exp(-dt / 0.10)
        self._gx_smooth = (1.0 - a_g) * self._gx_smooth + a_g * gx

        if not self._attitude_init:
            yaw_mag = self._mag_yaw_tilt_comp(sensors, 0.0, 0.0)
            if yaw_mag is not None:
                self.yaw = wrap_angle(yaw_mag + self._mag_yaw_bias)
            else:
                try:
                    self.yaw = float(self.sim.motion.start_orientation[0])
                except Exception:
                    self.yaw = 0.0
            self.pitch = 0.0
            self.roll = 0.0
            self._attitude_init = True
            return

        self.roll = float(np.clip(self.roll + gz * dt, -1.2, 1.2))
        if airspeed > 3.0:
            roll_meas = self._roll_turn_sign * math.atan(self._gx_smooth * airspeed / G)
            a_r = 1.0 - math.exp(-dt / 0.25)
            self.roll = (1.0 - a_r) * self.roll + a_r * roll_meas

        self.pitch = float(np.clip(self.pitch + gy * dt, -0.7, 0.7))
        if airspeed > 3.0:
            pitch_meas = -math.atan2(self._vz_smooth, airspeed)
            a_p = 1.0 - math.exp(-dt / 1.8)
            self.pitch = (1.0 - a_p) * self.pitch + a_p * pitch_meas

        self.yaw = wrap_angle(self.yaw + gx * dt)
        if abs(self.roll) < math.radians(15.0):
            yaw_mag = self._mag_yaw_tilt_comp(sensors, self.pitch, self.roll)
            if yaw_mag is not None:
                yaw_mag_corr = wrap_angle(yaw_mag + self._mag_yaw_bias)
                tau_y = 12.0 if self._had_gt else 3.5
                a_y = 1.0 - math.exp(-dt / tau_y)
                self.yaw = wrap_angle(self.yaw + a_y * wrap_angle(yaw_mag_corr - self.yaw))

    # ---------- Body-Frame Anisotropic Ray-Ground Visual Odometry ----------

    def _detect_features(self, gray: np.ndarray) -> np.ndarray | None:
        h, w = gray.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        mx = max(10, int(w * 0.06))
        my = max(10, int(h * 0.06))
        mask[my : h - my, mx : w - mx] = 255
        pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.vo_max_corners,
            qualityLevel=0.015,
            minDistance=20,
            mask=mask,
        )
        if pts is None or len(pts) < self.vo_min_inliers:
            return None
        return pts.reshape(-1, 2).astype(np.float32)

    def _set_vo_anchor(
        self,
        gray: np.ndarray,
        x: float,
        y: float,
        alt: float,
        yaw: float,
        pitch: float,
        roll: float,
        sim_time: float,
    ) -> bool:
        pts = self._detect_features(gray)
        if pts is None:
            self._ref_gray = None
            self._ref_pts = None
            return False
        h, w = gray.shape[:2]
        self._ref_gray = gray
        self._ref_pts = pts
        self._ref_r = self._pixels_to_ground_offset(pts, yaw, pitch, roll, alt, w, h)
        self._ref_x = x
        self._ref_y = y
        self._ref_yaw = yaw
        self._ref_pitch = pitch
        self._ref_roll = roll
        self._ref_time = sim_time
        self._prev_vo_gray = gray
        self._prev_vo_pts = pts.copy()
        return True

    def _step_vo(
        self,
        gray: np.ndarray,
        sim_time: float,
        dt_frame: float,
        airspeed: float,
    ) -> tuple[bool, float]:
        h, w = gray.shape[:2]

        is_banking = (
            abs(self.roll) > math.radians(self.vo_max_bank_deg)
            or abs(self._gx_smooth) > math.radians(16.0)
        )
        if is_banking:
            self._was_banking = True
            self._ref_gray = None
            self._ref_pts = None
            return False, 0.55

        if self._was_banking:
            if abs(self.roll) < math.radians(12.0) and abs(self._gx_smooth) < math.radians(9.0):
                self._was_banking = False
                self._set_vo_anchor(gray, self.x_m, self.y_m, self.alt_m, self.yaw, self.pitch, self.roll, sim_time)
            return False, 0.6

        if self._ref_gray is None or self._ref_pts is None or self._prev_vo_gray is None or self._prev_vo_pts is None:
            if self._last_gray is not None and self._last_pose is not None:
                lx, ly, la, lyaw, lp, lr = self._last_pose
                if abs(lr) < math.radians(12.0):
                    self._set_vo_anchor(
                        self._last_gray,
                        lx,
                        ly,
                        la,
                        lyaw,
                        lp,
                        lr,
                        self._last_frame_time if self._last_frame_time is not None else sim_time,
                    )
                else:
                    self._set_vo_anchor(gray, self.x_m, self.y_m, self.alt_m, self.yaw, self.pitch, self.roll, sim_time)
                    return False, 0.5
            else:
                self._set_vo_anchor(gray, self.x_m, self.y_m, self.alt_m, self.yaw, self.pitch, self.roll, sim_time)
                return False, 0.5

        if self._ref_gray is None or self._ref_pts is None:
            return False, 0.3

        p_in = self._prev_vo_pts.reshape(-1, 1, 2)
        p_curr, st1, err1 = cv2.calcOpticalFlowPyrLK(self._prev_vo_gray, gray, p_in, None, **self._lk_params)
        if p_curr is None or st1 is None:
            self._set_vo_anchor(gray, self.x_m, self.y_m, self.alt_m, self.yaw, self.pitch, self.roll, sim_time)
            return False, 0.3

        valid = (st1.ravel() == 1) & (err1.ravel() < 15.0)
        pc = p_curr.reshape(-1, 2)
        valid &= (pc[:, 0] >= 4.0) & (pc[:, 0] <= w - 5.0) & (pc[:, 1] >= 4.0) & (pc[:, 1] <= h - 5.0)

        if int(valid.sum()) < self.vo_min_inliers:
            self._set_vo_anchor(gray, self.x_m, self.y_m, self.alt_m, self.yaw, self.pitch, self.roll, sim_time)
            return False, 0.3

        ref_pts_v = self._ref_pts[valid]
        ref_r_v = self._ref_r[valid]
        curr_pts_v = pc[valid]

        p_ref_track, st2, err2 = cv2.calcOpticalFlowPyrLK(
            self._ref_gray,
            gray,
            ref_pts_v.reshape(-1, 1, 2),
            curr_pts_v.reshape(-1, 1, 2).copy(),
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            **self._lk_params,
        )
        if p_ref_track is not None and st2 is not None:
            v2 = (st2.ravel() == 1) & (err2.ravel() < 15.0)
            pr2 = p_ref_track.reshape(-1, 2)
            v2 &= (pr2[:, 0] >= 4.0) & (pr2[:, 0] <= w - 5.0) & (pr2[:, 1] >= 4.0) & (pr2[:, 1] <= h - 5.0)
            if int(v2.sum()) >= self.vo_min_inliers:
                ref_pts_v = ref_pts_v[v2]
                ref_r_v = ref_r_v[v2]
                curr_pts_v = pr2[v2]

        r_curr = self._pixels_to_ground_offset(curr_pts_v, self.yaw, self.pitch, self.roll, self.alt_m, w, h)
        dps = ref_r_v - r_curr

        med = np.median(dps, axis=0)
        res = np.hypot(dps[:, 0] - med[0], dps[:, 1] - med[1])
        mad = float(np.median(res))
        thresh = max(1.4, 2.8 * mad)
        inl = res <= thresh
        n_inl = int(inl.sum())

        if n_inl < self.vo_min_inliers:
            self._set_vo_anchor(gray, self.x_m, self.y_m, self.alt_m, self.yaw, self.pitch, self.roll, sim_time)
            return False, 0.3

        if (
            self.use_visual_yaw
            and n_inl >= 35
            and abs(self.roll) < math.radians(4.0)
            and abs(self._gz_corr) < math.radians(2.0)
            and abs(self.pitch) < math.radians(6.0)
        ):
            Ac = ref_r_v[inl] - ref_r_v[inl].mean(axis=0)
            Bc = r_curr[inl] - r_curr[inl].mean(axis=0)
            c_val = float(np.sum(Bc[:, 0] * Ac[:, 0] + Bc[:, 1] * Ac[:, 1]))
            s_val = float(np.sum(Bc[:, 0] * Ac[:, 1] - Bc[:, 1] * Ac[:, 0]))
            d_theta = math.atan2(s_val, c_val)
            if abs(d_theta) < math.radians(1.2):
                self.yaw = wrap_angle(self.yaw + 0.08 * d_theta)
                r_curr = self._pixels_to_ground_offset(curr_pts_v, self.yaw, self.pitch, self.roll, self.alt_m, w, h)
                dps = ref_r_v - r_curr

        dp = dps[inl].mean(axis=0)
        raw_x = self._ref_x + float(dp[0])
        raw_y = self._ref_y + float(dp[1])

        prev_x, prev_y = self._last_vo_pos if self._last_vo_pos is not None else (self.x_m, self.y_m)
        step_dist = math.hypot(raw_x - prev_x, raw_y - prev_y)
        max_step_m = max(airspeed + 25.0, 45.0) * max(dt_frame, 0.05) + 10.0
        if step_dist > max_step_m:
            self._set_vo_anchor(gray, self.x_m, self.y_m, self.alt_m, self.yaw, self.pitch, self.roll, sim_time)
            return False, 0.3

        # 1) Measure ground velocity & crosswind directly from UNFILTERED anchor displacement
        dt_ref = sim_time - self._ref_time
        if dt_ref >= 0.15 and 0.005 < dt_frame < 0.5:
            vx_anchor = float(dp[0]) / dt_ref
            vy_anchor = float(dp[1]) / dt_ref
            if math.hypot(vx_anchor, vy_anchor) < airspeed + 25.0:
                if self._vo_vx is None or self._vo_vy is None:
                    self._vo_vx, self._vo_vy = vx_anchor, vy_anchor
                else:
                    a_v = 1.0 - math.exp(-dt_frame / 0.25)
                    self._vo_vx = (1.0 - a_v) * self._vo_vx + a_v * vx_anchor
                    self._vo_vy = (1.0 - a_v) * self._vo_vy + a_v * vy_anchor

                if (
                    airspeed > 5.0
                    and n_inl >= 35
                    and abs(self.roll) < math.radians(5.0)
                    and abs(self.pitch) < math.radians(4.0)
                    and abs(self._gz_corr) < math.radians(2.5)
                ):
                    wx_obs = vx_anchor - airspeed * math.cos(self.yaw)
                    wy_obs = vy_anchor - airspeed * math.sin(self.yaw)
                    if math.hypot(wx_obs, wy_obs) < 15.0:
                        a_w = 1.0 - math.exp(-dt_frame / max(self.wind_tau_s, 1.0))
                        self._wind_east = (1.0 - a_w) * self._wind_east + a_w * wx_obs
                        self._wind_north = (1.0 - a_w) * self._wind_north + a_w * wy_obs

        # 2) Body-frame anisotropic position update:
        #    Fast along-track, damped cross-track to kill roll-induced waves while preserving wind drift.
        dr_vx = airspeed * math.cos(self.yaw) + self._wind_east
        dr_vy = airspeed * math.sin(self.yaw) + self._wind_north
        vx_pred = 0.50 * self._vo_vx + 0.50 * dr_vx if self._vo_vx is not None else dr_vx
        vy_pred = 0.50 * self._vo_vy + 0.50 * dr_vy if self._vo_vy is not None else dr_vy

        dt_eff = max(dt_frame, 1e-3)
        pred_x = prev_x + vx_pred * dt_eff
        pred_y = prev_y + vy_pred * dt_eff

        err_x = raw_x - pred_x
        err_y = raw_y - pred_y
        cos_y = math.cos(self.yaw)
        sin_y = math.sin(self.yaw)
        e_fwd = err_x * cos_y + err_y * sin_y
        e_lat = -err_x * sin_y + err_y * cos_y

        roll_activity = abs(self.roll) / math.radians(6.0) + abs(self._gz_corr) / math.radians(4.0)
        alpha_fwd = 1.0 - math.exp(-dt_eff / max(self.vo_fwd_tau_s, 0.02))
        tau_lat = max(self.vo_lat_tau_s, 0.5) * (1.0 + 1.5 * roll_activity)
        alpha_lat = 1.0 - math.exp(-dt_eff / tau_lat)

        corr_fwd = alpha_fwd * e_fwd
        corr_lat = float(np.clip(alpha_lat * e_lat, -1.2, 1.2))

        cand_x = pred_x + corr_fwd * cos_y - corr_lat * sin_y
        cand_y = pred_y + corr_fwd * sin_y + corr_lat * cos_y

        self.x_m = cand_x
        self.y_m = cand_y
        self._last_vo_pos = (cand_x, cand_y)
        self._dist_since_reloc += math.hypot(cand_x - prev_x, cand_y - prev_y)

        self._ref_pts = ref_pts_v[inl]
        self._ref_r = ref_r_v[inl]
        self._prev_vo_gray = gray
        self._prev_vo_pts = curr_pts_v[inl]

        px_shift = float(
            np.median(np.hypot(curr_pts_v[inl, 0] - ref_pts_v[inl, 0], curr_pts_v[inl, 1] - ref_pts_v[inl, 1]))
        )
        need_reanchor = (
            n_inl < self.vo_reanchor_min_pts
            or px_shift > self.vo_reanchor_px
            or abs(wrap_angle(self.yaw - self._ref_yaw)) > math.radians(self.vo_reanchor_yaw_deg)
            or abs(self.roll - self._ref_roll) > math.radians(6.0)
            or abs(self.pitch - self._ref_pitch) > math.radians(5.0)
            or (sim_time - self._ref_time) > self.vo_reanchor_time_s
        )
        urgent_reanchor = n_inl < (self.vo_min_inliers + 8) or px_shift > 36.0
        if need_reanchor and (urgent_reanchor or abs(self._gz_corr) < math.radians(5.0)):
            self._set_vo_anchor(gray, self.x_m, self.y_m, self.alt_m, self.yaw, self.pitch, self.roll, sim_time)

        conf = min(1.0, max(0.3, n_inl / 55.0))
        return True, conf

    # ---------- BEV Keyframe Database & Visual Relocalization ----------

    def _maybe_store_keyframe(self, gray: np.ndarray, sim_time: float, from_gt: bool) -> None:
        if not self.use_reloc or self.x_m is None or self.y_m is None:
            return
        if len(self._keyframes) >= self.kf_max_count:
            return
        if self._last_kf_pos is not None:
            dist = math.hypot(self.x_m - self._last_kf_pos[0], self.y_m - self._last_kf_pos[1])
            if dist < self.kf_spacing_m:
                return
        if abs(self.roll) > math.radians(12.0):
            return

        bev, mask = self._warp_to_bev(gray, self.yaw, self.pitch, self.roll, self.alt_m)
        kps, des = self._orb.detectAndCompute(bev, mask)
        if des is None or len(kps) < 22:
            return
        kp_xy = np.array([kp.pt for kp in kps], dtype=np.float32)
        self._keyframes.append(
            Keyframe(
                x_m=float(self.x_m),
                y_m=float(self.y_m),
                yaw=float(self.yaw),
                alt_m=float(self.alt_m),
                time=float(sim_time),
                from_gt=bool(from_gt),
                kp_xy=kp_xy,
                des=des,
            )
        )
        self._last_kf_pos = (float(self.x_m), float(self.y_m))
        self.kf_count = len(self._keyframes)

    def _apply_pending_reloc_correction(self, dt: float) -> None:
        if (
            abs(self._pending_dx) < 1e-4
            and abs(self._pending_dy) < 1e-4
            and abs(self._pending_dyaw) < 1e-5
        ):
            return
        if self.x_m is None or self.y_m is None:
            return

        if self.reloc_smooth_tau_s <= 1e-3:
            a = 1.0
        else:
            a = 1.0 - math.exp(-dt / self.reloc_smooth_tau_s)

        sdx = a * self._pending_dx
        sdy = a * self._pending_dy
        sdyaw = a * self._pending_dyaw

        self.x_m += sdx
        self.y_m += sdy
        self._ref_x += sdx
        self._ref_y += sdy
        if self._last_vo_pos is not None:
            self._last_vo_pos = (self._last_vo_pos[0] + sdx, self._last_vo_pos[1] + sdy)
        self.yaw = wrap_angle(self.yaw + sdyaw)

        self._pending_dx -= sdx
        self._pending_dy -= sdy
        self._pending_dyaw -= sdyaw

    def _maybe_relocalize(self, gray: np.ndarray, sim_time: float) -> bool:
        if not self.use_reloc or not self._keyframes or self.x_m is None or self.y_m is None:
            return False
        if (sim_time - self._last_reloc_time) < self.reloc_interval_s:
            return False
        if abs(self.roll) > math.radians(8.0):
            return False
        self._last_reloc_time = sim_time

        gt_search_r = min(750.0, max(350.0, 220.0 + 0.20 * self._dist_since_reloc))
        gt_cands: list[tuple[float, Keyframe]] = []
        vo_cands: list[tuple[float, Keyframe]] = []
        for kf in self._keyframes:
            age = sim_time - kf.time
            if age <= 25.0:
                continue
            d = math.hypot(kf.x_m - self.x_m, kf.y_m - self.y_m)
            if kf.from_gt:
                if d <= gt_search_r:
                    gt_cands.append((d, kf))
            elif abs(self.roll) < math.radians(5.0):
                if d <= 120.0 and age > 45.0:
                    vo_cands.append((d, kf))

        cands = gt_cands if gt_cands else vo_cands
        if not cands:
            return False
        cands.sort(key=lambda item: item[0])
        cands = cands[:6]
        active_search_r = gt_search_r if gt_cands else 160.0

        bev, mask = self._warp_to_bev(gray, self.yaw, self.pitch, self.roll, self.alt_m)
        kps, des = self._orb.detectAndCompute(bev, mask)
        if des is None or len(kps) < 22:
            return False
        curr_xy = np.array([kp.pt for kp in kps], dtype=np.float32)

        cx = self.bev_size / 2.0
        cy = self.bev_size / 2.0
        best = None

        for _, kf in cands:
            if kf.des is None or len(kf.des) < 10:
                continue
            raw = self._bf.knnMatch(des, kf.des, k=2)
            good = []
            for pair in raw:
                if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance:
                    good.append(pair[0])
            if len(good) < self.reloc_min_inliers:
                continue

            pts_curr = np.array([curr_xy[m.queryIdx] for m in good], dtype=np.float32)
            pts_kf = np.array([kf.kp_xy[m.trainIdx] for m in good], dtype=np.float32)

            A, inl_mask = cv2.estimateAffinePartial2D(
                pts_curr,
                pts_kf,
                method=cv2.RANSAC,
                ransacReprojThreshold=4.0,
                maxIters=1000,
                confidence=0.99,
            )
            if A is None or inl_mask is None:
                continue
            n_inl = int(inl_mask.sum())
            ratio = n_inl / max(len(good), 1)
            if n_inl < self.reloc_min_inliers or ratio < 0.28:
                continue

            scale = math.hypot(float(A[0, 0]), float(A[1, 0]))
            phi = math.atan2(float(A[1, 0]), float(A[0, 0]))
            if not (0.93 <= scale <= 1.07) or abs(phi) > math.radians(12.0):
                continue

            mapped_u = float(A[0, 0] * cx + A[0, 1] * cy + A[0, 2])
            mapped_v = float(A[1, 0] * cx + A[1, 1] * cy + A[1, 2])
            x_rec = kf.x_m + (mapped_u - cx) * self.bev_gsd
            y_rec = kf.y_m - (mapped_v - cy) * self.bev_gsd

            if math.hypot(x_rec - self.x_m, y_rec - self.y_m) > active_search_r:
                continue

            if best is None or n_inl > best[0]:
                best = (n_inl, x_rec, y_rec, phi, kf.from_gt)

        if best is None:
            return False

        n_inl, x_rec, y_rec, phi, from_gt = best
        gain_p = self.reloc_pos_gain if from_gt else 0.10
        gain_y = self.reloc_yaw_gain if from_gt else 0.05

        eff_x = self.x_m + self._pending_dx
        eff_y = self.y_m + self._pending_dy
        self._pending_dx += gain_p * (x_rec - eff_x)
        self._pending_dy += gain_p * (y_rec - eff_y)
        self._pending_dyaw = wrap_angle(self._pending_dyaw - gain_y * phi)

        self._dist_since_reloc = 0.0
        self.reloc_count += 1
        if from_gt:
            self.reloc_gt_hits += 1
        else:
            self.reloc_vo_hits += 1
        rlon, rlat = self.sim.input.to_deg(x_rec, y_rec)
        self._last_reloc_latlon = (float(rlat), float(rlon))
        return True

    # ---------- Main Step ----------

    def update(self, inp: NavigationInput) -> tuple[float, float] | None:
        t_start = time.perf_counter()
        try:
            sim_time = float(inp.time)
            if self._prev_time is not None and sim_time < self._prev_time - 0.5:
                self._finalize_metrics(reason="reset")
                self.reset()

            self.frames_offered += 1
            if self._prev_time is None:
                dt = max(float(inp.dt), 1e-4)
            else:
                dt = float(np.clip(sim_time - self._prev_time, 1e-4, 1.0))
            self._prev_time = sim_time

            sensors = inp.sensors or {}
            airspeed = max(0.0, float(sensors.get("airspeed") or 0.0))
            self._update_baro(sensors, dt)

            gray = self._to_work_gray(inp.frame) if inp.frame is not None else None

            if inp.gt is not None:
                # ---- GNSS / GT AVAILABLE PHASE ----
                self._had_gt = True
                self._gt_loss_logged = False
                self._was_banking = False
                self._gz_corr = 0.0
                self._pending_dx = 0.0
                self._pending_dy = 0.0
                self._pending_dyaw = 0.0

                gx, gy, gz = float(inp.gt[0]), float(inp.gt[1]), float(inp.gt[2])
                gyaw, gpitch, groll = float(inp.gt[3]), float(inp.gt[4]), float(inp.gt[5])

                if self._prev_gt_pos is not None and self._prev_gt_time is not None:
                    dt_gt = sim_time - self._prev_gt_time
                    if 0.005 < dt_gt < 1.0:
                        vx_gt = (gx - self._prev_gt_pos[0]) / dt_gt
                        vy_gt = (gy - self._prev_gt_pos[1]) / dt_gt
                        self._vo_vx, self._vo_vy = vx_gt, vy_gt
                        if airspeed > 3.0:
                            wx_obs = vx_gt - airspeed * math.cos(gyaw)
                            wy_obs = vy_gt - airspeed * math.sin(gyaw)
                            if math.hypot(wx_obs, wy_obs) < 30.0:
                                a_w = 1.0 - math.exp(-dt_gt / 3.0) if self._wind_samples > 0 else 1.0
                                self._wind_east = (1.0 - a_w) * self._wind_east + a_w * wx_obs
                                self._wind_north = (1.0 - a_w) * self._wind_north + a_w * wy_obs
                                self._wind_samples += 1

                # Auto-verify sign conventions of gyro & coordinated-turn roll, and calibrate static biases
                gyro = sensors.get("gyro") or [0.0, 0.0, 0.0]
                if self._prev_gt_att is not None and self._prev_gt_time is not None:
                    dt_gt = sim_time - self._prev_gt_time
                    if 0.005 < dt_gt < 0.35:
                        dyaw_gt = wrap_angle(gyaw - self._prev_gt_att[0]) / dt_gt
                        dpitch_gt = (gpitch - self._prev_gt_att[1]) / dt_gt
                        droll_gt = (groll - self._prev_gt_att[2]) / dt_gt

                        if abs(groll) > 0.06 and abs(dyaw_gt) > 0.03 and airspeed > 5.0:
                            self._roll_turn_corr += groll * dyaw_gt
                            self._roll_turn_sign = 1.0 if self._roll_turn_corr >= 0.0 else -1.0

                        gx_raw, gy_raw, gz_raw = float(gyro[0]), float(gyro[1]), float(gyro[2])
                        if abs(dyaw_gt) > 0.05 and abs(gx_raw) > 0.05:
                            self._gx_corr_acc += gx_raw * dyaw_gt
                            self._gx_sign = 1.0 if self._gx_corr_acc >= 0.0 else -1.0
                        if abs(droll_gt) > 0.06 and abs(gz_raw) > 0.06:
                            self._gz_corr_acc += gz_raw * droll_gt
                            self._gz_sign = 1.0 if self._gz_corr_acc >= 0.0 else -1.0

                        if abs(dyaw_gt) < 0.15 and abs(dpitch_gt) < 0.15 and abs(droll_gt) < 0.15:
                            a_gb = 1.0 - math.exp(-dt_gt / 3.0)
                            self._gx_bias = float(
                                np.clip(
                                    (1.0 - a_gb) * self._gx_bias + a_gb * (self._gx_sign * gx_raw - dyaw_gt),
                                    -0.05,
                                    0.05,
                                )
                            )
                            self._gy_bias = float(
                                np.clip(
                                    (1.0 - a_gb) * self._gy_bias + a_gb * (gy_raw - dpitch_gt),
                                    -0.05,
                                    0.05,
                                )
                            )
                            self._gz_bias = float(
                                np.clip(
                                    (1.0 - a_gb) * self._gz_bias + a_gb * (self._gz_sign * gz_raw - droll_gt),
                                    -0.05,
                                    0.05,
                                )
                            )

                self._prev_gt_pos = (gx, gy)
                self._prev_gt_att = (gyaw, gpitch, groll)
                self._prev_gt_time = sim_time

                if self._baro_smooth is not None:
                    a_bb = 1.0 - math.exp(-dt / 2.0)
                    self._baro_bias = (1.0 - a_bb) * self._baro_bias + a_bb * (self._baro_smooth - gz)
                yaw_mag = self._mag_yaw_tilt_comp(sensors, gpitch, groll)
                if yaw_mag is not None:
                    bias_obs = wrap_angle(gyaw - yaw_mag)
                    a_mb = 1.0 - math.exp(-dt / 2.0) if self._mag_bias_samples > 0 else 1.0
                    self._mag_yaw_bias = wrap_angle(self._mag_yaw_bias + a_mb * wrap_angle(bias_obs - self._mag_yaw_bias))
                    self._mag_bias_samples += 1

                self.x_m, self.y_m, self.alt_m = gx, gy, max(1.0, gz)
                self.yaw, self.pitch, self.roll = gyaw, gpitch, groll
                self._attitude_init = True
                self._dist_since_reloc = 0.0

                if not self._return_triggered:
                    self._record_outbound_point(self.x_m, self.y_m, self.alt_m, sensors)

                self._ref_gray = None
                self._ref_pts = None

                if gray is not None:
                    if not self._return_triggered:
                        self._maybe_store_keyframe(gray, sim_time, from_gt=True)
                    self._last_gray = gray
                    self._last_pose = (self.x_m, self.y_m, self.alt_m, self.yaw, self.pitch, self.roll)
                    self._last_vo_pos = (self.x_m, self.y_m)
                    self._last_frame_time = sim_time

                self._update_task_progress(sim_time)
                if self.auto_return_on_task_done and not self._return_triggered and self._is_current_task_completed():
                    self._trigger_return_to_start()

                self.last_conf = 1.0
                self.last_status = 0

            else:
                # ---- GNSS-DENIED PHASE (AUTO-RETURN + ANISOTROPIC VO + BEV RELOC + DR) ----
                if not self._gt_loss_logged:
                    self._gt_loss_logged = True
                    print(
                        f"[VisualReturnNav] GT lost at t={sim_time:.1f}s | "
                        f"roll_sign={self._roll_turn_sign:+.0f} gx_sign={self._gx_sign:+.0f} "
                        f"gz_sign={self._gz_sign:+.0f} | wind=({self._wind_east:.1f}, {self._wind_north:.1f}) m/s",
                        flush=True,
                    )

                if self.x_m is None or self.y_m is None:
                    if not self._initialize_position(inp):
                        self.last_error = "no initial position available"
                        return None

                self._update_attitude_no_gt(sensors, dt)

                dr_vx = airspeed * math.cos(self.yaw) + self._wind_east
                dr_vy = airspeed * math.sin(self.yaw) + self._wind_north

                if gray is not None:
                    dt_frame = (
                        float(np.clip(sim_time - self._last_frame_time, 1e-4, 1.0))
                        if self._last_frame_time is not None
                        else dt
                    )
                    vo_ok, vo_conf = self._step_vo(gray, sim_time, dt_frame, airspeed)
                    if not vo_ok:
                        self.x_m += dr_vx * dt
                        self.y_m += dr_vy * dt
                        self._last_vo_pos = (self.x_m, self.y_m)
                        self._vo_vx, self._vo_vy = dr_vx, dr_vy
                        self._dist_since_reloc += math.hypot(dr_vx * dt, dr_vy * dt)
                        self.last_conf = vo_conf
                    else:
                        self.last_conf = vo_conf

                    reloc_hit = self._maybe_relocalize(gray, sim_time)
                    if reloc_hit:
                        self.last_conf = 1.0

                    if not self._return_triggered:
                        self._maybe_store_keyframe(gray, sim_time, from_gt=False)

                    self._last_gray = gray
                    self._last_pose = (self.x_m, self.y_m, self.alt_m, self.yaw, self.pitch, self.roll)
                    self._last_frame_time = sim_time
                else:
                    if self._vo_vx is not None and self._vo_vy is not None and not self._was_banking:
                        vx = 0.70 * self._vo_vx + 0.30 * dr_vx
                        vy = 0.70 * self._vo_vy + 0.30 * dr_vy
                    else:
                        vx, vy = dr_vx, dr_vy
                    self.x_m += vx * dt
                    self.y_m += vy * dt

                self._apply_pending_reloc_correction(dt)

                if not self._return_triggered:
                    self._record_outbound_point(self.x_m, self.y_m, self.alt_m, sensors)

                self._update_task_progress(sim_time)
                if not self._return_triggered:
                    should_return_on_loss = (
                        self.auto_return_on_gt_loss
                        and self._had_gt
                        and (not self.return_only_after_task_done or self._is_current_task_completed())
                    )
                    should_return_on_done = (
                        self.auto_return_on_task_done and self._is_current_task_completed()
                    )
                    if should_return_on_loss or should_return_on_done:
                        self._trigger_return_to_start()

                self.last_status = 1 if self.reloc_count > 0 else 2

            lon, lat = self.sim.input.to_deg(self.x_m, self.y_m)
            self.last_est = (float(lat), float(lon))
            if not self.trail_latlon or self.trail_latlon[-1] != self.last_est:
                self.trail_latlon.append(self.last_est)
                if self.overlay_trail_len > 0 and len(self.trail_latlon) > self.overlay_trail_len:
                    self.trail_latlon = self.trail_latlon[-self.overlay_trail_len :]

            self.last_error = None
            self.frames_processed += 1
            self.frames_results += 1

            proc_ms = (time.perf_counter() - t_start) * 1000.0
            self._record_metrics(inp, sim_time, dt, gray is not None, proc_ms)
            return self.last_est

        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            return self.last_est


def create(sim, config: dict):
    return VisualReturnNav(sim, config)