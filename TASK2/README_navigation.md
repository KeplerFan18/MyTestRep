# Connecting an external navigation source to the simulator

The simulator treats navigation systems as plugins. A plugin is a folder under:

```text
simulator/navigation/<plugin_name>/nav.py
```

The simulator discovers every folder that contains `nav.py` and exposes it in the
web UI under **Navigation System**.

Selecting a plugin in the UI applies it immediately and stores the current
selection in:

```text
nav_configs/_current.json
```

If the simulator is started without `--nav`, it loads that saved selection.
Selecting `none` means GT navigation.

A built-in minimal boilerplate plugin is:

```text
simulator/navigation/diff_baro_mag_nav
```

It integrates the simulated differential-baro airspeed sensor with magnetometer
heading to produce `(lat, lon)`.

---

## Minimum plugin contract

`nav.py` must expose:

```python
def create(sim, config: dict):
    return MyNavigationSystem(sim, config)
```

The returned object should implement the navigation interface:

```python
from simulator.navigation.base import NavigationInput, NavigationSystem


class MyNavigationSystem(NavigationSystem):
    name = "my_nav"

    def __init__(self, sim, config: dict):
        ...

    def reset(self) -> None:
        ...

    def update(self, inp: NavigationInput) -> tuple[float, float] | None:
        """
        Return estimated (lat, lon), or None if no estimate is available yet.
        """
        ...
```

Optional methods:

```python
    def latest(self) -> tuple[float, float] | None:
        ...

    def error(self) -> str | None:
        ...

    def close(self) -> None:
        ...

    def set_camera_fps(self, fps: float) -> None:
        ...
```

The simulator normally wraps plugins in `AsyncNavigationSystem`, so `update()`
can block briefly without stopping the simulation loop. If your plugin manages
its own background thread and should not be wrapped, set:

```json
{
  "sync": true
}
```

in the navigation config.

---

## What the simulator passes to the plugin

Each call receives a `NavigationInput`:

```python
@dataclass
class NavigationInput:
    frame: np.ndarray | None
    time: float
    dt: float
    sensors: dict[str, Any]
    gt: np.ndarray | None = None
    truth: dict[str, Any] | None = None
```

Important fields:

- `frame`: simulator camera frame as a NumPy image.
- `time`: simulation time in seconds.
- `dt`: simulation timestep.
- `sensors`: simulated IMU/baro/mag/airspeed readings plus `starting_point`.
- `gt`: ground truth `[x_m, y_m, z_m, yaw, pitch, roll]`.
- `truth`: optional simulator frame-truth information.

The plugin must return estimated position as `(lat, lon)`.

Optional map overlays: a plugin may implement `geometry()` returning geographic
primitives in WGS84 coordinates:

```python
def geometry(self):
    return [
        {"type": "point", "lat": 55.578, "lon": 36.701, "color": "#ff8800", "label": "match"},
        {"type": "line", "coords": [[55.578, 36.701], [55.579, 36.702]], "color": "#00ff88"},
        {"type": "polygon", "coords": [[55.578, 36.701], [55.579, 36.702], [55.579, 36.701]]},
    ]
```

`color` must be a hex string such as `#ff8800`. The web navigation settings also
expose `overlay_color` as a default hex color. The simulator converts plugin
lat/lon geometry to map pixels; plugins should not draw map pixels.

For asynchronous plugins, the simulator wrapper calls `geometry()` after each
plugin update and exposes the latest snapshot through `latest_geometry()`. The
built-in red `est_trail` is always drawn from the simulator’s latest navigation
estimate; plugin overlays are additional.

Useful simulator helpers:

```python
lat, lon = sim.input.to_deg(x_m, y_m)
x_m, y_m = sim.input.to_meters(lon, lat)
```

---

## Sensor inputs provided by the simulator

The simulator passes sensor data in `inp.sensors`. The current sensor schema is:

```json
{
  "accel": [0.0, 0.0, 9.81],
  "gyro": [0.0, 0.0, 0.0],
  "baro": 309.0,
  "mag": [50.0, 0.0, 0.0],
  "airspeed": 20.0,
  "starting_point": {
    "lat": 55.5785,
    "lon": 36.7016,
    "alt": 309.0
  }
}
```

Field meanings:

| Field | Type | Units | Description |
|---|---|---:|---|
| `accel` | `[float, float, float]` | `m/s^2` | Body-frame specific force. At rest it is approximately `[0, 0, 9.81]`. |
| `gyro` | `[float, float, float]` | `rad/s` | Body angular rates. The simulator currently orders them as `[yaw_rate, pitch_rate, roll_rate]`. |
| `baro` | `float` | `m` | Barometric altitude with noise and optional terrain bias. |
| `mag` | `[float, float, float]` | field units | Body-frame magnetometer reading. The geomagnetic field is fixed in the world frame and transformed into the rotating body frame. |
| `airspeed` | `float` | `m/s` | Differential-baro airspeed estimate. |
| `starting_point` | `object` | — | Starting position in geodetic coordinates: `lat`, `lon`, `alt`. |

Body-frame convention:

- `x`: forward
- `y`: left
- `z`: up

Magnetometer convention:

- world/ENU magnetic field: `x` east, `y` north, `z` up
- declination is measured from east toward north
- positive dip means the magnetic field points downward
- a fixed random hard-iron offset can be added in the body frame

Ground truth and frame truth are optional:

```python
inp.gt      # [x_m, y_m, z_m, yaw, pitch, roll], or None when GT output is disabled
inp.truth   # inter-frame truth record, or None when truth provision is disabled
```

---

## TCP navigation plugin checklist

For a TCP-based external navigation source, the plugin usually needs:

1. Host/port config:

   ```json
   {
     "nav_host": "127.0.0.1",
     "nav_port": 13000,
     "nav_timeout_s": 10.0
   }
   ```

2. Connection handling:
   - connect lazily on first use;
   - reconnect after failure;
   - close sockets in `reset()` and `close()`.

3. Request format:
   - JSON lines are easiest;
   - send only what the external nav source needs;
   - avoid sending full images unless required.

4. Response format:
   - return `lat`, `lon`;
   - optional `conf`, `status`, `error`.

5. Status counters for the web UI:
   The UI reads common attributes if present:

   ```python
   self.frames_offered = 0
   self.frames_queued = 0
   self.frames_sent = 0
   self.frames_results = 0
   self.last_conf = None
   self.last_status = None
   self.last_error = None
   ```

6. Thread safety:
   - protect shared state with a lock;
   - `reset()` must be safe to call while the simulator is running.

---

## Minimal TCP JSON example

Create:

```text
simulator/navigation/tcp_json_nav/nav.py
```

Example plugin:

```python
"""Minimal TCP JSON navigation plugin."""
from __future__ import annotations

import json
import socket
from typing import Any

from simulator.navigation.base import NavigationInput, NavigationSystem


def _jsonable(value: Any) -> Any:
    if isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    try:
        return float(value)
    except Exception:
        return str(value)


class TcpJsonNav(NavigationSystem):
    name = "tcp_json_nav"

    def __init__(self, sim, config: dict):
        self.sim = sim
        self.host = str(config.get("nav_host", "127.0.0.1"))
        self.port = int(config.get("nav_port", 13000))
        self.timeout_s = float(config.get("nav_timeout_s", 10.0))
        self.send_gt = bool(config.get("send_gt", True))
        self.send_sensors = bool(config.get("send_sensors", True))

        self.sock: socket.socket | None = None
        self.last_est: tuple[float, float] | None = None
        self.last_error: str | None = None

        self.frames_offered = 0
        self.frames_sent = 0
        self.frames_results = 0
        self.last_conf: float | None = None
        self.last_status: int | None = None

    def _connect(self) -> socket.socket:
        if self.sock is not None:
            return self.sock
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        sock.settimeout(self.timeout_s)
        self.sock = sock
        return sock

    def _close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except Exception:
                pass
        self.sock = None

    def reset(self) -> None:
        self._close()
        self.last_est = None
        self.last_error = None
        self.frames_offered = 0
        self.frames_sent = 0
        self.frames_results = 0
        self.last_conf = None
        self.last_status = None

    def close(self) -> None:
        self.reset()

    def latest(self) -> tuple[float, float] | None:
        return self.last_est

    def error(self) -> str | None:
        return self.last_error

    def _read_json_line(self) -> dict:
        assert self.sock is not None
        buf = b""
        while b"\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("navigation server closed connection")
            buf += chunk
        line, _, _ = buf.partition(b"\n")
        return json.loads(line.decode("utf-8"))

    def update(self, inp: NavigationInput) -> tuple[float, float] | None:
        self.frames_offered += 1
        try:
            sock = self._connect()

            payload: dict[str, Any] = {
                "type": "nav_request",
                "time": float(inp.time),
                "dt": float(inp.dt),
            }

            if self.send_gt and inp.gt is not None:
                payload["gt"] = [float(v) for v in inp.gt]

            if self.send_sensors:
                payload["sensors"] = {
                    str(k): _jsonable(v)
                    for k, v in (inp.sensors or {}).items()
                }

            sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            self.frames_sent += 1

            msg = self._read_json_line()

            if msg.get("error"):
                self.last_error = str(msg["error"])
                return self.last_est

            lat = float(msg["lat"])
            lon = float(msg["lon"])
            self.last_est = (lat, lon)
            self.frames_results += 1
            self.last_conf = float(msg["conf"]) if msg.get("conf") is not None else None
            self.last_status = int(msg["status"]) if msg.get("status") is not None else None
            self.last_error = None
            return self.last_est

        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            self._close()
            return self.last_est


def create(sim, config: dict):
    return TcpJsonNav(sim, config)
```

Expected server protocol:

Request from simulator:

```json
{
  "type": "nav_request",
  "time": 12.3,
  "dt": 0.04,
  "gt": [100.0, 200.0, 309.0, 0.0, 0.0, 0.0],
  "sensors": {
    "baro": 309.0,
    "yaw": 0.0
  }
}
```

Response from navigation server:

```json
{
  "lat": 55.543770,
  "lon": 36.738281,
  "conf": 0.97,
  "status": 0
}
```

---

## Adding UI controls

The plugin works without UI schema, but to get sliders/checkboxes in the web UI,
add an entry to `SCHEMAS` in:

```text
simulator/web/nav_schema.py
```

Example:

```python
"tcp_json_nav": {
    "nav_host": {"kind": "text", "default": "127.0.0.1"},
    "nav_port": {"kind": "slider", "default": 13000, "min": 1, "max": 65535, "step": 1},
    "nav_timeout_s": {"kind": "slider", "default": 10, "min": 1, "max": 60, "step": 1},
    "send_gt": {"kind": "checkbox", "default": True},
    "send_sensors": {"kind": "checkbox", "default": True},
},
```

---

## Running with a new nav plugin

Start the simulator:

```bash
python -m simulator.main --web --port 8911 --nav tcp_json_nav
```

Or pass config directly:

```bash
python -m simulator.main --web --port 8911 \
  --nav tcp_json_nav \
  --nav-config '{"nav_host":"127.0.0.1","nav_port":13000}'
```

Or start without `--nav`, select `tcp_json_nav` in the web UI, and press Apply.
The selection is persisted for the next startup.

---

## Hiding GT/truth from a navigation plugin

GT output is controlled from the Sensor error model UI (`GT output` and
`Auto-disable GT after`). CLI:

```bash
python -m simulator.main --web --nav diff_baro_mag_nav \
  --nav-no-gt --gt-auto-disable-after 30
```

When GT output is disabled, the plugin receives `inp.gt=None`.
When truth provision is disabled, it receives `inp.truth=None`.

The simulator still uses GT internally for motion and for control fallback if
the selected nav has no estimate yet. A plugin that must run without GT should
not rely on `inp.gt`; for example, `diff_baro_mag_nav` can initialize from
`start_x_m/start_y_m` or `initial_from_sim_start`.

## Debugging a new plugin

Check:

```bash
curl -s http://127.0.0.1:8911/api/nav
curl -s http://127.0.0.1:8911/api/nav/status
curl -s http://127.0.0.1:8911/api/state
```

Useful fields:

- `/api/nav`: current plugin and config.
- `/api/nav/status`: plugin counters and errors.
- `/api/state`: current `nav`, `control_source`, and flight-task status.

For flight tasks:

- Task points are exposed as `[lat, lon, alt]` triplets; internal meters are
  available as `points_m` / `effective_points_m` for map drawing.
- `/api/flight_task` gets or updates the current task.
- `/api/flight_task/add_point`, `/api/flight_task/move_point`, and
  `/api/flight_task/delete_point` support interactive map editing.
- `/api/flight_task/save` writes the current task to
  `nav_configs/flight_task.json`; `/api/flight_task/saved` reads it back.
- On startup, a saved task is auto-applied when no CLI task is provided and all
  saved task points are inside the geotiff bounds.
- `control_source=gt` means no nav plugin is selected.
- `control_source=nav` means the selected nav plugin produced an estimate.
- `control_source=gt_fallback` means a nav plugin is selected but has no usable
  estimate yet.

---

## Summary

To add a TCP navigation source:

1. Create `simulator/navigation/<name>/nav.py`.
2. Implement `create(sim, config)`.
3. Implement `update(inp)` returning `(lat, lon)`.
4. Add optional `latest()`, `error()`, `reset()`, `close()`.
5. Add optional `geometry()` for geographic map overlays.
6. Add counters such as `frames_results` and `last_conf` for UI status.
7. Optionally add a schema in `simulator/web/nav_schema.py`.
8. Select it in the web UI or pass `--nav <name>`.
