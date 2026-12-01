"""Frame truth warp node: exact inter-frame ground truth for VO checking.

Rebuilds each frame's ground->pixel homography G (via DataSampler.warp, the
exact mapping the sampler renders with) and composes the frame1->frame2 flow
directly through ground:  u2 = T u1,  T = G2 · G1^-1 (3x3, exact for yaw,
altitude scale AND pitch/roll perspective — no patch-origin bookkeeping).
Decomposed to dx, dy (displacement of the center content), theta (rotation),
scale, plus perspective terms px, py in the homography bottom row. The full
per-pixel flow_field is T applied to the pixel grid.
"""
from __future__ import annotations

import math

import numpy as np


class FrameTruthWarp:
    """Consumes GT_6DOF + dt per step (camera params via the sampler it wraps).
    Produces per-pair truth records; save_vo_log writes the dangling
    vo_log artifact (truth-only npz; frames come from video_creator)."""

    def __init__(self, sampler):
        self.sampler = sampler
        self._G_prev: np.ndarray | None = None
        self._T_last: np.ndarray | None = None
        self.records: list[dict] = []

    def reset(self) -> None:
        self._G_prev = None
        self._T_last = None
        self.records = []

    def step(self, gt: np.ndarray, dt: float, sim_time: float) -> dict | None:
        G = self.sampler.warp(gt).g2p
        if self._G_prev is None:
            self._G_prev = G
            return None
        rec = self._decompose(self._G_prev, G, dt, sim_time)
        self._G_prev = G
        self.records.append(rec)
        return rec

    def _decompose(self, G1: np.ndarray, G2: np.ndarray, dt: float, sim_time: float) -> dict:
        # u2 = T u1 (homogeneous), T = G2 · G1^-1 — exact projective flow
        T = G2 @ np.linalg.inv(G1)
        if abs(T[2, 2]) > 1e-12:
            T = T / T[2, 2]
        W, H = self.sampler.params.width, self.sampler.params.height
        c = np.array([W / 2.0, H / 2.0, 1.0])  # center content of frame 1
        u2 = T @ c
        disp = u2[:2] / u2[2] - c[:2]
        M = T[:2, :2]
        theta = math.atan2(M[1, 0], M[0, 0])  # rotation component of the flow
        scale = math.sqrt(max(np.linalg.det(M), 1e-12))  # 1 at constant altitude
        self._T_last = T
        return {
            "t": sim_time,
            "dt": dt,
            "dx": float(disp[0]),
            "dy": float(disp[1]),
            "theta": theta,
            "scale": float(scale),
            "px": float(T[2, 0]),  # perspective terms (0 on the affine path)
            "py": float(T[2, 1]),
            "t00": float(T[0, 0]), "t01": float(T[0, 1]), "t02": float(T[0, 2]),
            "t10": float(T[1, 0]), "t11": float(T[1, 1]), "t12": float(T[1, 2]),
            "t20": float(T[2, 0]), "t21": float(T[2, 1]), "t22": float(T[2, 2]),
        }

    def flow_field(self) -> np.ndarray | None:
        """Per-pixel displacement field u2 - u1 for the last frame pair
        (H, W, 2) float32 — the flow_field output, materialized from T_last."""
        if self._T_last is None:
            return None
        W, H = self.sampler.params.width, self.sampler.params.height
        u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        T = self._T_last
        w = T[2, 0] * u + T[2, 1] * v + T[2, 2]
        u2 = (T[0, 0] * u + T[0, 1] * v + T[0, 2]) / w
        v2 = (T[1, 0] * u + T[1, 1] * v + T[1, 2]) / w
        return np.stack([u2 - u, v2 - v], axis=-1).astype(np.float32)

    def save_vo_log(self, path: str) -> None:
        """Write the truth-only vo_log npz (frames come from video_file)."""
        if not self.records:
            return
        arr = {k: np.array([r[k] for r in self.records]) for k in self.records[0]}
        np.savez(path, **arr)
