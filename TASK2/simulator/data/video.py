"""Video creator node: assemble simulated frames into an mp4 file."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class VideoCreator:
    """Takes simulated frames and creates a video file from them."""

    def __init__(self, path: str, fps: float = 30.0):
        self.path = Path(path)
        self.fps = fps
        self.writer: cv2.VideoWriter | None = None
        self.n_frames = 0

    def add(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        if self.writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.writer = cv2.VideoWriter(
                str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h)
            )
        self.writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        self.n_frames += 1

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None
