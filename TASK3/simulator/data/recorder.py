"""CSV recorder for telemetry, GT, nav inputs, and video frame pairing."""
from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any


HEADERS = [
    "sim_time",
    "wall_time",
    "frame_index",
    "frame_time",
    "gt_x_m",
    "gt_y_m",
    "gt_z_m",
    "gt_yaw_rad",
    "gt_pitch_rad",
    "gt_roll_rad",
    "gt_lat",
    "gt_lon",
    "accel_x",
    "accel_y",
    "accel_z",
    "gyro_x",
    "gyro_y",
    "gyro_z",
    "baro_m",
    "airspeed_mps",
    "mag_x",
    "mag_y",
    "mag_z",
    "nav_time",
    "nav_dt",
    "nav_frame_index",
    "nav_gt_provided",
    "nav_truth_provided",
    "nav_est_lat",
    "nav_est_lon",
    "nav_conf",
    "nav_error",
    "control_source",
    "task_cross_m",
]


class FlightRecorder:
    def __init__(self, csv_path: str, fps: float = 30.0):
        self.path = Path(csv_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self._file = self.path.open("w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(HEADERS)
        self.frame_index = -1
        self.frame_time: float | None = None
        self.nav_time: float | None = None
        self.nav_dt: float | None = None
        self.nav_frame_index: int | None = None
        self.rows = 0

    def add(self, latest: dict[str, Any], nav_input: Any | None = None) -> None:
        gt = latest.get("gt")
        if gt is None:
            return
        sensors = latest.get("sensors") or {}
        accel = sensors.get("accel") or [None, None, None]
        gyro = sensors.get("gyro") or [None, None, None]
        mag = sensors.get("mag") or [None, None, None]
        est = latest.get("est_latlon")
        task = latest.get("flight_task") or {}

        if latest.get("frame") is not None:
            self.frame_index += 1
            self.frame_time = float(latest.get("sim_time", 0.0))

        if nav_input is not None:
            self.nav_time = float(getattr(nav_input, "time", latest.get("sim_time", 0.0)))
            self.nav_dt = float(getattr(nav_input, "dt", 0.0))
            self.nav_frame_index = self.frame_index

        row = [
            latest.get("sim_time", 0.0),
            time.time(),
            self.frame_index,
            self.frame_time,
            float(gt[0]),
            float(gt[1]),
            float(gt[2]),
            float(gt[3]),
            float(gt[4]),
            float(gt[5]),
            latest.get("gt_lat"),
            latest.get("gt_lon"),
            accel[0],
            accel[1],
            accel[2],
            gyro[0],
            gyro[1],
            gyro[2],
            sensors.get("baro"),
            sensors.get("airspeed"),
            mag[0],
            mag[1],
            mag[2],
            self.nav_time,
            self.nav_dt,
            self.nav_frame_index,
            bool(getattr(nav_input, "gt", None) is not None) if nav_input is not None else False,
            bool(getattr(nav_input, "truth", None) is not None) if nav_input is not None else False,
            est[0] if est else None,
            est[1] if est else None,
            latest.get("nav_conf"),
            latest.get("nav_error"),
            latest.get("control_source"),
            task.get("cross_track_m"),
        ]
        self._writer.writerow(row)
        self.rows += 1
        if self.rows % 30 == 0:
            self._file.flush()

    def close(self) -> None:
        try:
            self._file.flush()
            self._file.close()
        except Exception:
            pass
