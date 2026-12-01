"""Flight-task guidance: straight-line waypoint following with bounded cross-track correction."""
from __future__ import annotations

import math

from .geometry import wrap_angle

G = 9.81


def _clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


class FlightTask:
    """Guidance node for a polyline flight task.

    The task is a series of points. The UAV flies straight segments between
    points and uses a bounded lookahead/cross-track correction to stay on the
    line. The target yaw is rate-limited to avoid oscillations when wind or
    navigation noise pushes the aircraft off the path.
    """

    def __init__(
        self,
        points: list[tuple[float, float, float]] | None = None,
        speed: float = 20.0,
        lookahead_min: float = 50.0,
        lookahead_gain: float = 3.0,
        max_cross_angle_deg: float = 30.0,
        cross_deadband_m: float = 1.0,
        yaw_rate_limit_deg: float = 15.0,
        arrival_radius_m: float = 100.0,
        approach_radius_m: float = 150.0,
        min_speed_factor: float = 1.0,
        loop_turns: bool = False,
        loop_radius_m: float = 0.0,
        turn_radius_m: float = 0.0,
        max_bank_deg: float = 30.0,
        max_angular_speed: float = 0.3,
        loop_min_turn_deg: float = 20.0,
        loop_align_deg: float = 25.0,
        loop_timeout_s: float = 30.0,
    ):
        self.original_points: list[tuple[float, float, float]] = []
        self.points: list[tuple[float, float, float]] = []
        self.loop_turns = bool(loop_turns)
        self.loop_radius_m = float(loop_radius_m)
        self.turn_radius_m = float(turn_radius_m if turn_radius_m else loop_radius_m)
        self.max_bank_deg = float(max_bank_deg)
        self.max_angular_speed = float(max_angular_speed)
        self.loop_min_turn_deg = float(loop_min_turn_deg)
        self.loop_align_deg = float(loop_align_deg)
        self.loop_timeout_s = float(loop_timeout_s)
        self.speed = float(speed)
        self.lookahead_min = float(lookahead_min)
        self.lookahead_gain = float(lookahead_gain)
        self.max_cross_angle_deg = float(max_cross_angle_deg)
        self.cross_deadband_m = float(cross_deadband_m)
        self.yaw_rate_limit_deg = float(yaw_rate_limit_deg)
        self.arrival_radius_m = float(arrival_radius_m)
        self.approach_radius_m = float(approach_radius_m)
        self.min_speed_factor = float(min_speed_factor)
        self.set_points(points or [])
        self.reset()

    def _collapse_consecutive_duplicates(
        self, points: list[tuple[float, float, float]], tol: float = 1e-3
    ) -> list[tuple[float, float, float]]:
        out: list[tuple[float, float, float]] = []
        for x, y, z in points:
            point = (float(x), float(y), float(z))
            if out and math.hypot(point[0] - out[-1][0], point[1] - out[-1][1]) <= tol:
                continue
            out.append(point)
        return out

    def _sync_effective_points(self) -> None:
        if self.loop_turns and len(self.original_points) >= 3:
            effective: list[tuple[float, float, float]] = []
            last = len(self.original_points) - 1
            for i, point in enumerate(self.original_points):
                effective.append(point)
                if 0 < i < last:
                    effective.append(point)
            self.points = effective
        else:
            self.points = list(self.original_points)

    def set_points(self, points: list[tuple[float, float, float]]) -> None:
        self.original_points = self._collapse_consecutive_duplicates(
            [(float(x), float(y), float(z)) for x, y, z in points]
        )
        self._sync_effective_points()
        self.reset()

    def add_point(self, x: float, y: float, z: float) -> None:
        self.original_points.append((float(x), float(y), float(z)))
        self._sync_effective_points()
        self.done = False

    def move_point(self, index: int, x: float, y: float, z: float | None = None) -> bool:
        if index < 0 or index >= len(self.original_points):
            return False
        old_z = self.original_points[index][2]
        self.original_points[index] = (float(x), float(y), old_z if z is None else float(z))
        self._sync_effective_points()
        self.done = False
        return True

    def delete_point(self, index: int) -> bool:
        if index < 0 or index >= len(self.original_points):
            return False
        del self.original_points[index]
        self._sync_effective_points()
        self.done = False
        return True

    def reset_at_position(self, start_position: tuple[float, float, float] | None = None) -> None:
        self.reset()
        if not self.points or start_position is None:
            return
        px, py = float(start_position[0]), float(start_position[1])
        if len(self.points) == 1:
            self.segment = 0
            self.done = math.hypot(px - self.points[0][0], py - self.points[0][1]) <= self.arrival_radius_m
            return

        best_segment = 0
        best_distance = float("inf")
        for i in range(len(self.points) - 1):
            ax, ay, _ = self.points[i]
            bx, by, _ = self.points[i + 1]
            dx, dy = bx - ax, by - ay
            seg_len2 = dx * dx + dy * dy
            if seg_len2 <= 1e-6:
                continue
            t = _clip(((px - ax) * dx + (py - ay) * dy) / seg_len2, 0.0, 1.0)
            cx = ax + dx * t
            cy = ay + dy * t
            dist = math.hypot(px - cx, py - cy)
            if dist < best_distance:
                best_distance = dist
                best_segment = i

        last_x, last_y, _ = self.points[-1]
        last_distance = math.hypot(px - last_x, py - last_y)
        if last_distance < best_distance:
            self.segment = len(self.points) - 1
            self.done = last_distance <= self.arrival_radius_m
        else:
            self.segment = best_segment
            self.done = False

        if 0 <= self.segment < len(self.points) - 1:
            ax, ay, _ = self.points[self.segment]
            bx, by, _ = self.points[self.segment + 1]
            self.target_yaw = math.atan2(by - ay, bx - ax)

    def set_loop_params(
        self,
        loop_turns: bool | None = None,
        loop_radius_m: float | None = None,
        turn_radius_m: float | None = None,
        max_bank_deg: float | None = None,
        max_angular_speed: float | None = None,
        loop_min_turn_deg: float | None = None,
        loop_align_deg: float | None = None,
        loop_timeout_s: float | None = None,
    ) -> None:
        changed = False
        if loop_turns is not None:
            self.loop_turns = bool(loop_turns)
            changed = True
        if loop_radius_m is not None:
            self.loop_radius_m = float(loop_radius_m)
            changed = True
        if turn_radius_m is not None:
            self.turn_radius_m = float(turn_radius_m)
            changed = True
        if max_bank_deg is not None:
            self.max_bank_deg = float(max_bank_deg)
            changed = True
        if max_angular_speed is not None:
            self.max_angular_speed = float(max_angular_speed)
            changed = True
        if loop_min_turn_deg is not None:
            self.loop_min_turn_deg = float(loop_min_turn_deg)
            changed = True
        if loop_align_deg is not None:
            self.loop_align_deg = float(loop_align_deg)
            changed = True
        if loop_timeout_s is not None:
            self.loop_timeout_s = float(loop_timeout_s)
            changed = True
        if changed:
            self._sync_effective_points()
            self.reset()

    def reset(self, start_position: tuple[float, float, float] | None = None) -> None:
        self._sync_effective_points()
        self.segment = 0
        self.done = False
        self.target_yaw: float | None = None
        self.cross_track_m = 0.0
        self.along_m = 0.0
        self.distance_to_next_m = 0.0
        self.loop_phase = 0
        self.loop_turn_index = -1
        self.loop_time = 0.0
        self.loop_target = (0.0, 0.0)
        self.loop_geometry: dict | None = None
        self.loop_radius_eff = 0.0
        self._wind_vector: tuple[float, float] = (0.0, 0.0)
        self.lookahead = (float(self.points[0][0]), float(self.points[0][1])) if self.points else (0.0, 0.0)
        self.target_height = float(self.points[0][2]) if self.points else 0.0
        if start_position is not None and self.points:
            ax, ay, _ = self.points[0]
            dx = float(start_position[0]) - ax
            dy = float(start_position[1]) - ay
            dist = math.hypot(dx, dy)
            if len(self.points) >= 2:
                bx, by, _ = self.points[1]
                lane_yaw = math.atan2(by - ay, bx - ax)
                self.target_yaw = lane_yaw if dist <= self.arrival_radius_m else math.atan2(-dy, -dx)
            elif dist > self.arrival_radius_m:
                self.target_yaw = math.atan2(-dy, -dx)

    def logical_segment(self) -> int:
        n = len(self.original_points)
        if n == 0:
            return 0
        if self.done:
            return n - 1
        segment = max(0, int(self.segment))
        if self.loop_turns and n >= 3:
            return min(n - 1, segment // 2)
        return min(n - 1, segment)

    def status(self) -> dict:
        return {
            "points_m": [[x, y, z] for x, y, z in self.original_points],
            "effective_points_m": [[x, y, z] for x, y, z in self.points],
            "loop_turns": self.loop_turns,
            "loop_radius_m": self.loop_radius_m,
            "turn_radius_m": self.turn_radius_m,
            "max_bank_deg": self.max_bank_deg,
            "max_angular_speed": self.max_angular_speed,
            "loop_min_turn_deg": self.loop_min_turn_deg,
            "loop_align_deg": self.loop_align_deg,
            "loop_timeout_s": self.loop_timeout_s,
            "loop_phase": self.loop_phase,
            "loop_turn_index": self.loop_turn_index,
            "loop_time": self.loop_time,
            "loop_target_x": None if self.loop_phase == 0 else self.loop_target[0],
            "loop_target_y": None if self.loop_phase == 0 else self.loop_target[1],
            "loop_radius_eff": self.loop_radius_eff,
            "loop_tangent_in_x": None if self.loop_geometry is None else self.loop_geometry["tangent_in"][0],
            "loop_tangent_in_y": None if self.loop_geometry is None else self.loop_geometry["tangent_in"][1],
            "loop_tangent_out_x": None if self.loop_geometry is None else self.loop_geometry["tangent_out"][0],
            "loop_tangent_out_y": None if self.loop_geometry is None else self.loop_geometry["tangent_out"][1],
            "loop_center_x": None if self.loop_geometry is None else self.loop_geometry["center"][0],
            "loop_center_y": None if self.loop_geometry is None else self.loop_geometry["center"][1],
            "loop_theta_deg": None if self.loop_geometry is None else math.degrees(self.loop_geometry["theta"]),
            "speed": self.speed,
            "lookahead_min": self.lookahead_min,
            "lookahead_gain": self.lookahead_gain,
            "max_cross_angle_deg": self.max_cross_angle_deg,
            "cross_deadband_m": self.cross_deadband_m,
            "yaw_rate_limit_deg": self.yaw_rate_limit_deg,
            "arrival_radius_m": self.arrival_radius_m,
            "approach_radius_m": self.approach_radius_m,
            "min_speed_factor": self.min_speed_factor,
            "segment": self.segment,
            "segment_count": max(0, len(self.points) - 1),
            "done": self.done,
            "cross_track_m": self.cross_track_m,
            "along_m": self.along_m,
            "distance_to_next_m": self.distance_to_next_m,
            "target_yaw_deg": None if self.target_yaw is None else math.degrees(self.target_yaw),
            "lookahead_x": self.lookahead[0],
            "lookahead_y": self.lookahead[1],
            "target_height": self.target_height,
        }

    def _lookahead_point(self, segment: int, along: float, lookahead_dist: float) -> tuple[float, float, bool]:
        if not self.points:
            return (0.0, 0.0, True)
        if segment >= len(self.points) - 1:
            x, y, _ = self.points[-1]
            return (x, y, True)
        remaining = max(0.0, along) + max(0.0, lookahead_dist)
        idx = segment
        while idx < len(self.points) - 1:
            ax, ay, _ = self.points[idx]
            bx, by, _ = self.points[idx + 1]
            dx, dy = bx - ax, by - ay
            seg_len = math.hypot(dx, dy)
            if seg_len <= 1e-6:
                idx += 1
                continue
            if remaining <= seg_len:
                return (ax + dx * (remaining / seg_len), ay + dy * (remaining / seg_len), idx == segment)
            remaining -= seg_len
            idx += 1
        x, y, _ = self.points[-1]
        return (x, y, False)

    def _wind_to_vector(self, wind: dict | None) -> tuple[float, float]:
        if not wind:
            return (0.0, 0.0)
        speed = float(wind.get("speed", 0.0))
        direction = float(wind.get("dir", 0.0))
        return (speed * math.sin(direction), speed * math.cos(direction))

    def _wind_corrected_yaw(self, px: float, py: float, tx: float, ty: float, fallback: float | None = None) -> float:
        dx = tx - px
        dy = ty - py
        dist = math.hypot(dx, dy)
        if dist <= 1e-6:
            return fallback if fallback is not None else 0.0
        ux, uy = dx / dist, dy / dist
        wx, wy = self._wind_vector
        w2 = wx * wx + wy * wy
        if w2 <= 1e-6:
            return math.atan2(dy, dx)
        v = max(float(self.speed), 1.0)
        dw = ux * wx + uy * wy
        disc = v * v - w2 + dw * dw
        if disc < 0.0:
            return math.atan2(dy, dx)
        k = dw + math.sqrt(disc)
        if k <= 1e-6:
            return math.atan2(dy, dx)
        vx = k * ux - wx
        vy = k * uy - wy
        if math.hypot(vx, vy) <= 1e-6:
            return math.atan2(dy, dx)
        return math.atan2(vy, vx)

    def _turn_radius(self) -> float:
        v = max(float(self.speed), 1.0)
        bank = max(float(self.max_bank_deg), 1.0)
        r_bank = v * v / (G * math.tan(math.radians(bank)))
        r_rate = v / max(float(self.max_angular_speed), 1e-6)
        r_min = max(1.0, r_bank, r_rate)
        requested = max(float(self.turn_radius_m), float(self.loop_radius_m))
        if requested > 0:
            return max(requested, r_min)
        return r_min

    def _same_point(self, i: int, j: int, tol: float = 1e-3) -> bool:
        if i < 0 or j < 0 or i >= len(self.points) or j >= len(self.points):
            return False
        return math.hypot(self.points[i][0] - self.points[j][0], self.points[i][1] - self.points[j][1]) <= tol

    def _build_turn_geometry(self, a_idx: int, b_idx: int, c_idx: int, segment: int, exit_segment: int, duplicate: bool) -> dict | None:
        if a_idx < 0 or b_idx < 0 or c_idx < 0 or c_idx >= len(self.points):
            return None
        ax, ay, _ = self.points[a_idx]
        bx, by, bz = self.points[b_idx]
        cx, cy, _ = self.points[c_idx]
        dx1, dy1 = bx - ax, by - ay
        dx2, dy2 = cx - bx, cy - by
        len1 = math.hypot(dx1, dy1)
        len2 = math.hypot(dx2, dy2)
        if len1 <= 1e-6 or len2 <= 1e-6:
            return None

        ux1, uy1 = dx1 / len1, dy1 / len1
        ux2, uy2 = dx2 / len2, dy2 / len2
        in_heading = math.atan2(uy1, ux1)
        out_heading = math.atan2(uy2, ux2)
        theta = wrap_angle(out_heading - in_heading)
        if abs(theta) < math.radians(self.loop_min_turn_deg):
            return None

        R = self._turn_radius()
        half = min(abs(theta) / 2.0, math.radians(85.0))
        tan_half = math.tan(half)
        d = R * tan_half
        max_d = min(len1, len2) * 0.45
        if d > max_d:
            d = max_d
            R = max(1.0, d / max(tan_half, 1e-6))

        sign = 1.0 if theta > 0 else -1.0
        nx, ny = sign * -uy1, sign * ux1
        tangent_in = (bx - d * ux1, by - d * uy1)
        tangent_out = (bx + d * ux2, by + d * uy2)
        center = (tangent_in[0] + R * nx, tangent_in[1] + R * ny)
        arc_start = math.atan2(tangent_in[1] - center[1], tangent_in[0] - center[0])
        arc_end = math.atan2(tangent_out[1] - center[1], tangent_out[0] - center[0])

        loop_R = self._turn_radius()
        loop_d = loop_R * tan_half
        loop_max_d = max(len1, len2) * 0.5
        if loop_d > loop_max_d:
            loop_d = loop_max_d
            loop_R = max(1.0, loop_d / max(tan_half, 1e-6))
        loop_sign = -sign
        fly_past = (bx + loop_d * ux1, by + loop_d * uy1)
        loop_center = (fly_past[0] - loop_R * nx, fly_past[1] - loop_R * ny)
        loop_tangent_out = (bx - loop_d * ux2, by - loop_d * uy2)
        loop_arc_start = math.atan2(fly_past[1] - loop_center[1], fly_past[0] - loop_center[0])
        loop_arc_end = math.atan2(loop_tangent_out[1] - loop_center[1], loop_tangent_out[0] - loop_center[0])
        loop_sweep_abs = max(0.1, 2.0 * math.pi - abs(theta))

        return {
            "idx": segment,
            "exit_segment": exit_segment,
            "duplicate": duplicate,
            "ax": ax,
            "ay": ay,
            "bx": bx,
            "by": by,
            "bz": bz,
            "cx": cx,
            "cy": cy,
            "ux1": ux1,
            "uy1": uy1,
            "ux2": ux2,
            "uy2": uy2,
            "len1": len1,
            "len2": len2,
            "theta": theta,
            "theta_abs": abs(theta),
            "sign": sign,
            "radius": R,
            "tangent_distance": d,
            "tangent_in": tangent_in,
            "tangent_out": tangent_out,
            "center": center,
            "arc_start": arc_start,
            "arc_end": arc_end,
            "sweep_abs": abs(theta),
            "out_heading": out_heading,
            "loop_tangent_distance": loop_d,
            "loop_radius": loop_R,
            "loop_sign": loop_sign,
            "fly_past": fly_past,
            "loop_center": loop_center,
            "loop_tangent_out": loop_tangent_out,
            "loop_arc_start": loop_arc_start,
            "loop_arc_end": loop_arc_end,
            "loop_sweep_abs": loop_sweep_abs,
        }

    def _turn_geometry_for_segment(self, segment: int) -> dict | None:
        if segment < 0 or segment >= len(self.points) - 1:
            return None

        if segment + 3 < len(self.points) and self._same_point(segment + 1, segment + 2):
            geom = self._build_turn_geometry(segment, segment + 1, segment + 3, segment, segment + 2, True)
            if geom is not None:
                geom["mode"] = "loop" if self.loop_turns else "tangent"
            return geom

        if self.loop_turns and segment + 2 < len(self.points):
            geom = self._build_turn_geometry(segment, segment + 1, segment + 2, segment, segment + 1, False)
            if geom is not None:
                geom["mode"] = "loop"
            return geom

        return None

    def _exit_loop(self, geom: dict | None = None) -> None:
        self.loop_phase = 0
        self.loop_turn_index = -1
        self.loop_time = 0.0
        self.loop_geometry = None
        self.loop_radius_eff = 0.0
        self.loop_target = (0.0, 0.0)
        self.segment = int((geom or {}).get("exit_segment", self.segment + 1))

    def _loop_step(self, dt: float, px: float, py: float, current_altitude: float, current_yaw: float | None) -> dict | None:
        idx = self.loop_turn_index
        geom = self.loop_geometry if self.loop_geometry is not None and self.loop_geometry.get("idx") == idx else self._turn_geometry_for_segment(idx)
        if geom is None:
            self.loop_phase = 0
            self.loop_turn_index = -1
            return None

        self.loop_geometry = geom
        if geom.get("mode") == "loop":
            return self._flypast_loop_step(dt, px, py, current_altitude, current_yaw, geom)
        return self._tangent_loop_step(dt, px, py, current_altitude, current_yaw, geom)

    def _flypast_loop_step(self, dt: float, px: float, py: float, current_altitude: float, current_yaw: float | None, geom: dict) -> dict | None:
        ax, ay = geom["ax"], geom["ay"]
        bx, by, bz = geom["bx"], geom["by"], geom["bz"]
        ux1, uy1 = geom["ux1"], geom["uy1"]
        ux2, uy2 = geom["ux2"], geom["uy2"]
        len1, len2 = geom["len1"], geom["len2"]
        out_heading = geom["out_heading"]
        align_rad = math.radians(self.loop_align_deg)
        lookahead_dist = max(self.lookahead_min, self.speed * self.lookahead_gain)
        r = max(1.0, geom["loop_tangent_distance"])
        R = max(1.0, geom["loop_radius"])
        loop_sign = geom["loop_sign"]
        fly_x, fly_y = geom["fly_past"]
        center_x, center_y = geom["loop_center"]
        tout_x, tout_y = geom["loop_tangent_out"]

        self.loop_radius_eff = R
        self.loop_time += dt
        if self.loop_time > self.loop_timeout_s:
            if self.loop_phase < 3:
                self.loop_phase = 3
            else:
                self._exit_loop(geom)
                return None

        if self.loop_phase == 1:
            target = (fly_x, fly_y)
            past = (px - fly_x) * ux1 + (py - fly_y) * uy1
            dist_target = math.hypot(px - fly_x, py - fly_y)
            self.cross_track_m = ux1 * (py - ay) - uy1 * (px - ax)
            self.along_m = _clip((px - ax) * ux1 + (py - ay) * uy1, 0.0, len1 + r)
            self.distance_to_next_m = dist_target
            if past >= -self.cross_deadband_m or dist_target <= max(self.arrival_radius_m * 0.5, R * 0.2):
                self.loop_phase = 2
            desired_yaw = self._wind_corrected_yaw(px, py, target[0], target[1], fallback=self.target_yaw)
        elif self.loop_phase == 2:
            phi = math.atan2(py - center_y, px - center_x)
            diff = wrap_angle(phi - geom["loop_arc_start"])
            progress = diff if loop_sign > 0 else -diff
            progress = _clip(progress, 0.0, geom["loop_sweep_abs"])
            lookahead_angle = max(0.1, lookahead_dist / max(R, 1.0))
            target_angle = geom["loop_arc_start"] + loop_sign * min(progress + lookahead_angle, geom["loop_sweep_abs"])
            target = (center_x + R * math.cos(target_angle), center_y + R * math.sin(target_angle))
            tangent_yaw = target_angle + loop_sign * math.pi / 2.0
            desired_yaw = self._wind_corrected_yaw(px, py, target[0], target[1], fallback=tangent_yaw)
            dist_target = math.hypot(px - tout_x, py - tout_y)
            self.cross_track_m = math.hypot(px - center_x, py - center_y) - R
            self.along_m = progress * R
            self.distance_to_next_m = dist_target
            aligned = current_yaw is not None and abs(wrap_angle(float(current_yaw) - out_heading)) <= align_rad
            if progress >= geom["loop_sweep_abs"] - 0.08 or (dist_target <= max(self.arrival_radius_m, R * 0.5) and aligned):
                self.loop_phase = 3
        else:
            target = (bx + ux2 * lookahead_dist, by + uy2 * lookahead_dist)
            dist_target = math.hypot(px - tout_x, py - tout_y)
            dist_b = math.hypot(px - bx, py - by)
            self.cross_track_m = ux2 * (py - by) - uy2 * (px - bx)
            self.along_m = _clip((px - bx) * ux2 + (py - by) * uy2, -r, len2)
            self.distance_to_next_m = dist_target
            aligned = current_yaw is not None and abs(wrap_angle(float(current_yaw) - out_heading)) <= align_rad
            on_line = abs(self.cross_track_m) <= max(self.arrival_radius_m, self.cross_deadband_m * 2.0)
            if (dist_b <= max(self.arrival_radius_m, R * 0.5) and aligned and on_line) or self.loop_time > self.loop_timeout_s:
                self._exit_loop(geom)
                return None
            desired_yaw = self._wind_corrected_yaw(px, py, target[0], target[1], fallback=out_heading)

        self.loop_target = target
        self.lookahead = target
        self.target_height = bz
        target_speed = self.speed

        if self.target_yaw is None:
            self.target_yaw = desired_yaw
        else:
            max_delta = math.radians(self.yaw_rate_limit_deg) * dt
            delta = wrap_angle(desired_yaw - self.target_yaw)
            self.target_yaw = wrap_angle(self.target_yaw + _clip(delta, -max_delta, max_delta))

        return {
            "target_speed": target_speed,
            "target_height": self.target_height,
            "target_orientation": (self.target_yaw, 0.0, 0.0),
        }

    def _tangent_loop_step(self, dt: float, px: float, py: float, current_altitude: float, current_yaw: float | None, geom: dict) -> dict | None:
        self.loop_radius_eff = geom["radius"]
        ax, ay = geom["ax"], geom["ay"]
        bx, by, bz = geom["bx"], geom["by"], geom["bz"]
        cx, cy = geom["cx"], geom["cy"]
        ux1, uy1 = geom["ux1"], geom["uy1"]
        ux2, uy2 = geom["ux2"], geom["uy2"]
        len1, len2 = geom["len1"], geom["len2"]
        out_heading = geom["out_heading"]
        align_rad = math.radians(self.loop_align_deg)
        lookahead_dist = max(self.lookahead_min, self.speed * self.lookahead_gain)

        self.loop_time += dt
        if self.loop_time > self.loop_timeout_s:
            if self.loop_phase < 3:
                self.loop_phase = 3
            else:
                self._exit_loop(geom)
                return None

        if self.loop_phase == 1:
            tin_x, tin_y = geom["tangent_in"]
            target = (tin_x, tin_y)
            past = (px - tin_x) * ux1 + (py - tin_y) * uy1
            dist_target = math.hypot(px - tin_x, py - tin_y)
            self.cross_track_m = ux1 * (py - ay) - uy1 * (px - ax)
            self.along_m = _clip((px - ax) * ux1 + (py - ay) * uy1, 0.0, len1)
            self.distance_to_next_m = dist_target
            if past >= -self.cross_deadband_m or dist_target <= max(self.arrival_radius_m * 0.5, geom["radius"] * 0.2):
                self.loop_phase = 2
            desired_yaw = self._wind_corrected_yaw(px, py, target[0], target[1], fallback=self.target_yaw)
        elif self.loop_phase == 2:
            center_x, center_y = geom["center"]
            R = geom["radius"]
            sign = geom["sign"]
            phi = math.atan2(py - center_y, px - center_x)
            diff = wrap_angle(phi - geom["arc_start"])
            progress = diff if sign > 0 else -diff
            progress = _clip(progress, 0.0, geom["sweep_abs"])
            lookahead_angle = max(0.1, lookahead_dist / max(R, 1.0))
            target_angle = geom["arc_start"] + sign * min(progress + lookahead_angle, geom["sweep_abs"])
            target = (center_x + R * math.cos(target_angle), center_y + R * math.sin(target_angle))
            tangent_yaw = target_angle + sign * math.pi / 2.0
            desired_yaw = self._wind_corrected_yaw(px, py, target[0], target[1], fallback=tangent_yaw)
            tout_x, tout_y = geom["tangent_out"]
            dist_target = math.hypot(px - tout_x, py - tout_y)
            self.cross_track_m = math.hypot(px - center_x, py - center_y) - R
            self.along_m = progress * R
            self.distance_to_next_m = dist_target
            aligned = current_yaw is not None and abs(wrap_angle(float(current_yaw) - out_heading)) <= align_rad
            if progress >= geom["sweep_abs"] - 0.08 or (dist_target <= max(self.arrival_radius_m, R * 0.5) and aligned):
                self.loop_phase = 3
        else:
            tout_x, tout_y = geom["tangent_out"]
            target = (tout_x + ux2 * lookahead_dist, tout_y + uy2 * lookahead_dist)
            dist_target = math.hypot(px - tout_x, py - tout_y)
            self.cross_track_m = ux2 * (py - by) - uy2 * (px - bx)
            self.along_m = _clip((px - bx) * ux2 + (py - by) * uy2, 0.0, len2)
            self.distance_to_next_m = dist_target
            aligned = current_yaw is not None and abs(wrap_angle(float(current_yaw) - out_heading)) <= align_rad
            on_line = abs(self.cross_track_m) <= max(self.arrival_radius_m, self.cross_deadband_m * 2.0)
            if (dist_target <= max(self.arrival_radius_m, geom["radius"] * 0.5) and aligned and on_line) or self.loop_time > self.loop_timeout_s:
                self._exit_loop(geom)
                return None
            desired_yaw = self._wind_corrected_yaw(px, py, target[0], target[1], fallback=self.target_yaw)

        self.loop_target = target
        self.lookahead = target
        self.target_height = bz
        target_speed = self.speed

        if self.target_yaw is None:
            self.target_yaw = desired_yaw
        else:
            max_delta = math.radians(self.yaw_rate_limit_deg) * dt
            delta = wrap_angle(desired_yaw - self.target_yaw)
            self.target_yaw = wrap_angle(self.target_yaw + _clip(delta, -max_delta, max_delta))

        return {
            "target_speed": target_speed,
            "target_height": self.target_height,
            "target_orientation": (self.target_yaw, 0.0, 0.0),
        }

    def step(self, dt: float, position: tuple[float, float], current_altitude: float, current_yaw: float | None = None, wind: dict | None = None) -> dict:
        self._wind_vector = self._wind_to_vector(wind)
        if not self.points:
            return {
                "target_speed": 0.0,
                "target_height": float(current_altitude),
                "target_orientation": (0.0, 0.0, 0.0),
            }

        px, py = float(position[0]), float(position[1])
        dt = max(float(dt), 1e-6)

        if self.done:
            tx, ty, tz = self.points[-1]
            self.distance_to_next_m = math.hypot(px - tx, py - ty)
            self.cross_track_m = 0.0
            self.along_m = 0.0
            self.lookahead = (tx, ty)
            self.target_height = tz
            desired_yaw = self.target_yaw if self.target_yaw is not None else 0.0
            target_speed = 0.0
            if self.target_yaw is None:
                self.target_yaw = desired_yaw
            return {
                "target_speed": target_speed,
                "target_height": self.target_height,
                "target_orientation": (self.target_yaw, 0.0, 0.0),
            }

        lookahead_dist = max(self.lookahead_min, self.speed * self.lookahead_gain)

        if self.loop_phase > 0:
            loop_command = self._loop_step(dt, px, py, current_altitude, current_yaw)
            if loop_command is not None:
                return loop_command

        if self.loop_phase == 0 and self.segment < len(self.points) - 1:
            geom = self._turn_geometry_for_segment(self.segment)
            if geom is not None:
                bx, by = geom["bx"], geom["by"]
                dist_to_b = math.hypot(px - bx, py - by)
                trigger = max(geom["radius"] * 1.5, self.arrival_radius_m * 2.0, lookahead_dist)
                if dist_to_b <= trigger:
                    self.loop_phase = 1
                    self.loop_turn_index = self.segment
                    self.loop_time = 0.0
                    self.loop_geometry = geom
                    self.loop_radius_eff = geom["radius"]
                    self.loop_target = geom["tangent_in"]
                    loop_command = self._loop_step(dt, px, py, current_altitude, current_yaw)
                    if loop_command is not None:
                        return loop_command

        while self.segment < len(self.points) - 1:
            ax, ay, _ = self.points[self.segment]
            bx, by, _ = self.points[self.segment + 1]
            dx, dy = bx - ax, by - ay
            seg_len = math.hypot(dx, dy)
            if seg_len <= 1e-6:
                self.segment += 1
                continue
            t = ((px - ax) * dx + (py - ay) * dy) / (seg_len * seg_len)
            along_now = _clip(t, 0.0, 1.0) * seg_len
            dist_to_b = math.hypot(px - bx, py - by)
            if t >= 1.0 or dist_to_b <= self.arrival_radius_m:
                self.segment += 1
                continue
            if self.segment < len(self.points) - 2 and along_now + lookahead_dist >= seg_len and dist_to_b <= lookahead_dist * 1.2:
                self.segment += 1
                continue
            if self.segment < len(self.points) - 2:
                cross_now = (dx * (py - ay) - dy * (px - ax)) / seg_len
                cx, cy, _ = self.points[self.segment + 2]
                dx2, dy2 = cx - bx, cy - by
                seg_len2 = math.hypot(dx2, dy2)
                if seg_len2 > 1e-6:
                    t2 = _clip(((px - bx) * dx2 + (py - by) * dy2) / (seg_len2 * seg_len2), 0.0, 1.0)
                    nx = bx + dx2 * t2
                    ny = by + dy2 * t2
                    dist_next = math.hypot(px - nx, py - ny)
                    if dist_next < abs(cross_now) - 10.0:
                        self.segment += 1
                        continue
            break

        if self.segment >= len(self.points) - 1:
            tx, ty, tz = self.points[-1]
            dist_to_next = math.hypot(px - tx, py - ty)
            self.distance_to_next_m = dist_to_next
            self.cross_track_m = 0.0
            self.along_m = 0.0
            self.lookahead = (tx, ty)
            self.target_height = tz
            self.done = dist_to_next <= self.arrival_radius_m
            if dist_to_next <= 1.0:
                desired_yaw = self.target_yaw if self.target_yaw is not None else 0.0
                target_speed = 0.0
            else:
                desired_yaw = self._wind_corrected_yaw(px, py, tx, ty, fallback=self.target_yaw)
                speed_factor = _clip(dist_to_next / max(self.approach_radius_m, 1.0), self.min_speed_factor, 1.0)
                target_speed = self.speed * speed_factor
        else:
            ax, ay, az = self.points[self.segment]
            bx, by, bz = self.points[self.segment + 1]
            dx, dy = bx - ax, by - ay
            seg_len = math.hypot(dx, dy)
            if seg_len <= 1e-6:
                self.segment += 1
                return self.step(dt, position, current_altitude)

            t = _clip(((px - ax) * dx + (py - ay) * dy) / (seg_len * seg_len), 0.0, 1.0)
            along = t * seg_len
            cross = (dx * (py - ay) - dy * (px - ax)) / seg_len
            dist_to_next = math.hypot(px - bx, py - by)

            lx, ly, lookahead_on_segment = self._lookahead_point(self.segment, along, lookahead_dist)
            self.lookahead = (lx, ly)

            seg_heading = math.atan2(dy, dx)
            desired_raw = self._wind_corrected_yaw(px, py, lx, ly, fallback=seg_heading)
            if lookahead_on_segment:
                correction = wrap_angle(desired_raw - seg_heading)
                if abs(cross) < self.cross_deadband_m:
                    correction = 0.0
                max_correction = math.radians(self.max_cross_angle_deg)
                correction = _clip(correction, -max_correction, max_correction)
                desired_yaw = wrap_angle(seg_heading + correction)
            else:
                desired_yaw = desired_raw

            speed_factor = _clip(dist_to_next / max(self.approach_radius_m, 1.0), self.min_speed_factor, 1.0)
            target_speed = self.speed * speed_factor
            self.target_height = az + (bz - az) * t
            self.cross_track_m = cross
            self.along_m = along
            self.distance_to_next_m = dist_to_next

        if self.target_yaw is None:
            self.target_yaw = desired_yaw
        else:
            max_delta = math.radians(self.yaw_rate_limit_deg) * dt
            delta = wrap_angle(desired_yaw - self.target_yaw)
            self.target_yaw = wrap_angle(self.target_yaw + _clip(delta, -max_delta, max_delta))

        return {
            "target_speed": target_speed,
            "target_height": self.target_height,
            "target_orientation": (self.target_yaw, 0.0, 0.0),
        }
