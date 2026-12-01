"""Navigation configuration schemas for the web settings UI."""
from __future__ import annotations

from typing import Any

SELECT = "select"
SLIDER = "slider"
CHECK = "checkbox"
TEXT = "text"

AUTO_KEYS = {
    "aspect_ratio",
    "camera_fps",
    "f",
    "f35",
    "fov_x_deg",
    "fov_y_deg",
    "fps",
    "gsd",
    "height",
    "pixel_size_um",
    "rolling_severity",
    "sensor",
    "sensor_height_mm",
    "sensor_width_mm",
    "shutter",
    "target_gsd",
    "width",
}

IGNORE_KEYS = AUTO_KEYS | {"provide_gt", "provide_truth"}


def _field(kind: str, default: Any, **extra: Any) -> dict[str, Any]:
    return {"kind": kind, "default": default, **extra}


COMMON_SCHEMA: dict[str, dict[str, Any]] = {
    "overlay_color": _field(TEXT, "#00ff88"),
}

SCHEMAS: dict[str, dict[str, dict[str, Any]]] = {
    "diff_baro_mag_nav": {
        "initial_from_gt": _field(CHECK, True),
        "initial_from_sim_start": _field(CHECK, True),
        "start_x_m": _field(SLIDER, 0.0, min=-10000.0, max=10000.0, step=10.0),
        "start_y_m": _field(SLIDER, 0.0, min=-10000.0, max=10000.0, step=10.0),
        "heading_offset_deg": _field(SLIDER, 0.0, min=-180.0, max=180.0, step=1.0),
        "heading_sign": _field(SELECT, -1.0, options=[-1.0, 1.0]),
        "heading_tau": _field(SLIDER, 0.5, min=0.0, max=5.0, step=0.1),
        "dt_scale": _field(SLIDER, 1.0, min=0.1, max=5.0, step=0.1),
        "max_dt": _field(SLIDER, 1.0, min=0.01, max=5.0, step=0.01),
        "wind_east_mps": _field(SLIDER, 0.0, min=-30.0, max=30.0, step=0.5),
        "wind_north_mps": _field(SLIDER, 0.0, min=-30.0, max=30.0, step=0.5),
        "fallback_ground_speed": _field(CHECK, True),
    },
    "visual_nav": {
        "heading_sign": _field(SELECT, -1.0, options=[-1.0, 1.0]),
        "heading_offset_deg": _field(SLIDER, 0.0, min=-180.0, max=180.0, step=1.0),
        "mag_comp_alpha": _field(SLIDER, 0.05, min=0.0, max=1.0, step=0.01),
        "max_dt": _field(SLIDER, 1.0, min=0.01, max=5.0, step=0.01),
        "use_visual_odometry": _field(CHECK, True),
        "vo_scale_width": _field(SLIDER, 320, min=160, max=960, step=32),
        "vo_pos_alpha": _field(SLIDER, 0.70, min=0.0, max=1.0, step=0.05),
        "wind_alpha": _field(SLIDER, 0.08, min=0.0, max=0.5, step=0.01),
        "max_wind_mps": _field(SLIDER, 25.0, min=0.0, max=50.0, step=1.0),
        "ref_gsd": _field(SLIDER, 1.0, min=0.3, max=3.0, step=0.1),
        "ref_patch_radius_m": _field(SLIDER, 260.0, min=100.0, max=600.0, step=10.0),
        "target_search_radius_m": _field(SLIDER, 180.0, min=50.0, max=400.0, step=10.0),
        "min_match_inliers": _field(SLIDER, 12, min=6, max=50, step=1),
        "ref_snap_alpha": _field(SLIDER, 0.85, min=0.1, max=1.0, step=0.05),
        "kf_snap_alpha": _field(SLIDER, 0.60, min=0.1, max=1.0, step=0.05),
        "keyframe_spacing_m": _field(SLIDER, 65.0, min=20.0, max=200.0, step=5.0),
        "keyframe_search_radius_m": _field(SLIDER, 150.0, min=50.0, max=300.0, step=10.0),
        "match_every_n_frames": _field(SLIDER, 6, min=1, max=30, step=1),
        "auto_return_home": _field(CHECK, True),
        "show_ideal_point": _field(CHECK, True),
        "ideal_speed_mps": _field(SLIDER, 0.0, min=0.0, max=100.0, step=1.0),
        "ideal_color": _field(TEXT, "#33bbff"),
        "home_color": _field(TEXT, "#ffcc00"),
        "route_color": _field(TEXT, "#ff66cc"),
        "draw_overlay": _field(CHECK, True),
        "draw_trail": _field(CHECK, True),
        "draw_route_to_next": _field(CHECK, True),
    },
}


def _infer_field(value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return _field(CHECK, value)
    if isinstance(value, int):
        return _field(SLIDER, value, min=0, max=max(100, value * 2), step=1)
    if isinstance(value, float):
        return _field(SLIDER, value, min=0.0, max=max(10.0, value * 2), step=0.01)
    return _field(TEXT, value)


def public_nav_config(config: dict[str, Any] | None) -> dict[str, Any]:
    return {k: v for k, v in (config or {}).items() if k not in IGNORE_KEYS}


def nav_config_schema(nav_name: str | None, config: dict[str, Any] | None = None) -> dict[str, Any]:
    schema = dict(COMMON_SCHEMA)
    schema.update(SCHEMAS.get(nav_name or "", {}))
    for key, value in (config or {}).items():
        if key in schema or key in IGNORE_KEYS:
            continue
        schema[key] = _infer_field(value)
    return schema