"""Ground-plane geometry: convert image pixels to meters on a flat road.

Pinhole camera mounted at ``height_m`` above a flat road, tilted down by
``pitch_deg``. Camera axes: x right, y down, z forward. World axes: same x,
y pointing down (gravity), z forward and horizontal. The road is the plane
``world_y = height_m``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class CameraModel:
    width: int
    height: int
    height_m: float = 1.3     # camera height above the road (dashboard of a car)
    pitch_deg: float = 10.0   # downward tilt
    vfov_deg: float = 50.0    # vertical field of view

    @property
    def focal_px(self) -> float:
        return (self.height / 2) / math.tan(math.radians(self.vfov_deg) / 2)

    @property
    def center(self) -> tuple[float, float]:
        return self.width / 2, self.height / 2


def pixel_to_ground(u: float, v: float, cam: CameraModel) -> tuple[float, float] | None:
    """Project pixel (u, v) onto the road. Returns (X lateral m, Z forward m),
    or None when the pixel's ray never hits the road (at/above the horizon)."""
    f = cam.focal_px
    cx, cy = cam.center
    dx, dy, dz = (u - cx) / f, (v - cy) / f, 1.0
    th = math.radians(cam.pitch_deg)
    wy = dy * math.cos(th) + dz * math.sin(th)
    wz = -dy * math.sin(th) + dz * math.cos(th)
    if wy <= 1e-6:
        return None
    s = cam.height_m / wy
    return s * dx, s * wz


def ground_to_pixel(x: float, z: float, cam: CameraModel) -> tuple[float, float]:
    """Project a road point (X lateral m, Z forward m) into the image."""
    th = math.radians(cam.pitch_deg)
    wx, wy, wz = x, cam.height_m, z
    cy_ = wy * math.cos(th) - wz * math.sin(th)
    cz_ = wy * math.sin(th) + wz * math.cos(th)
    f = cam.focal_px
    cx, cy = cam.center
    return cx + f * wx / cz_, cy + f * cy_ / cz_


def polygon_area_m2(contour_px: np.ndarray, cam: CameraModel) -> float:
    """Area in m² of an image polygon (N x 2 pixel coords) lying on the road."""
    pts = [pixel_to_ground(float(u), float(v), cam) for u, v in np.asarray(contour_px).reshape(-1, 2)]
    pts = [p for p in pts if p is not None]
    if len(pts) < 3:
        return 0.0
    xs = np.array([p[0] for p in pts])
    zs = np.array([p[1] for p in pts])
    area = 0.5 * abs(np.dot(xs, np.roll(zs, -1)) - np.dot(zs, np.roll(xs, -1)))
    return float(area) if math.isfinite(area) else 0.0


def mask_area_m2(mask: np.ndarray, cam: CameraModel, max_range_m: float = 30.0) -> float:
    """Estimated road area (m²) covered by a binary mask.

    Pixels farther than ``max_range_m`` (or above the horizon) are ignored:
    near the horizon one pixel spans meters, so estimates there are meaningless.
    """
    m = np.asarray(mask, dtype=np.uint8).copy()
    if not m.any():
        return 0.0
    v_limit = ground_to_pixel(0.0, max_range_m, cam)[1]
    m[: max(0, math.ceil(v_limit)), :] = 0
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    largest = max(contours, key=cv2.contourArea)
    return polygon_area_m2(largest.reshape(-1, 2), cam)
