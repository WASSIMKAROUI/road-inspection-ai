"""Convert Pothole Mix colour masks (red = pothole, green = crack) into
YOLO segmentation polygon labels."""
from __future__ import annotations

import cv2
import numpy as np

CLASS_NAMES = {0: "pothole", 1: "crack"}


def _class_masks(mask_bgr: np.ndarray) -> dict[int, np.ndarray]:
    b = mask_bgr[..., 0].astype(np.int16)
    g = mask_bgr[..., 1].astype(np.int16)
    r = mask_bgr[..., 2].astype(np.int16)
    pothole = (r > 127) & (g < 128) & (b < 128)
    crack = (g > 127) & (r < 128) & (b < 128)
    return {0: pothole, 1: crack}


def mask_to_yolo_polygons(mask_bgr: np.ndarray, min_area_px: float = 30.0,
                          eps_frac: float = 0.002) -> list[tuple[int, np.ndarray]]:
    """Return ``[(class_id, points)]`` with points normalised to [0, 1] (N x 2)."""
    h, w = mask_bgr.shape[:2]
    out: list[tuple[int, np.ndarray]] = []
    for cls, m in _class_masks(mask_bgr).items():
        if not m.any():
            continue
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) < min_area_px:
                continue
            approx = cv2.approxPolyDP(c, eps_frac * cv2.arcLength(c, True), True).reshape(-1, 2)
            if len(approx) < 3:
                approx = c.reshape(-1, 2)
            if len(approx) < 3:
                continue
            pts = approx.astype(np.float64) / np.array([w, h], dtype=np.float64)
            out.append((cls, np.clip(pts, 0.0, 1.0)))
    return out


def format_label_lines(polys: list[tuple[int, np.ndarray]]) -> str:
    lines = [f"{cls} " + " ".join(f"{x:.5f} {y:.5f}" for x, y in pts) for cls, pts in polys]
    return "\n".join(lines) + ("\n" if lines else "")
