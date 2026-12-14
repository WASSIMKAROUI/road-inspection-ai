"""Build a test video from still images (a slideshow), for testing the
pipeline before the group films a real road. Labelled as a test asset."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def letterbox(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    w, h = size
    s = min(w / img.shape[1], h / img.shape[0])
    resized = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)))
    canvas = np.zeros((h, w, 3), np.uint8)
    y0, x0 = (h - resized.shape[0]) // 2, (w - resized.shape[1]) // 2
    canvas[y0:y0 + resized.shape[0], x0:x0 + resized.shape[1]] = resized
    return canvas


def make_slideshow(images: list[Path], out: Path, size: tuple[int, int] = (1280, 720),
                   fps: int = 30, hold_frames: int = 20) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for p in images:
        img = cv2.imread(str(p))
        if img is None:
            continue
        frame = letterbox(img, size)
        for _ in range(hold_frames):
            vw.write(frame)
    vw.release()
    return out
