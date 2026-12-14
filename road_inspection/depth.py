"""Monocular depth (Depth Anything V2 Base) and pothole depth anomaly.

Depth Anything outputs *relative disparity* (larger = closer). A pothole's
floor is lower than the road, so it is slightly farther from the camera and
its disparity is lower than the road plane around it would predict.
"""
from __future__ import annotations

import cv2
import numpy as np

# Base, not Small: Small showed no pothole depth signal even on close-ups (ledger, 2026-11-27)
DEFAULT_DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Base-hf"


class DepthEstimator:
    def __init__(self, model_id: str = DEFAULT_DEPTH_MODEL, device: str | None = None):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # fp32: fp16 was 3.6x slower on the GTX 1650 (no tensor cores)
        self.dtype = torch.float32
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = (
            AutoModelForDepthEstimation.from_pretrained(model_id, dtype=self.dtype)
            .to(self.device)
            .eval()
        )

    def predict(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Relative disparity map (float32, same H x W as the frame)."""
        torch = self.torch
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device, self.dtype)
        with torch.inference_mode():
            pred = self.model(pixel_values=pixel_values).predicted_depth  # (1, h', w')
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1).float(), size=(h, w), mode="bilinear", align_corners=False
        )
        return pred[0, 0].cpu().numpy().astype(np.float32)


def depth_anomaly(disparity: np.ndarray, mask: np.ndarray, ring_px: int = 15) -> float:
    """How much the masked region sinks below the surrounding road, in [0, 1].

    Fits a plane ``disp = a*u + b*v + c`` to a ring of road pixels around the
    mask (the plane absorbs the perspective gradient), then returns the mean
    relative shortfall of the masked pixels below that plane. Bumps → 0.
    """
    disp = np.asarray(disparity, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    if m.shape != disp.shape:
        return 0.0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_px + 1, 2 * ring_px + 1))
    dilated = cv2.dilate(m.astype(np.uint8), kernel).astype(bool)
    finite = np.isfinite(disp)
    ring = dilated & ~m & finite
    inside = m & finite
    if ring.sum() < 20 or inside.sum() < 20:
        return 0.0

    rv, ru = np.nonzero(ring)
    A = np.column_stack([ru, rv, np.ones_like(ru)]).astype(np.float64)
    coef, *_ = np.linalg.lstsq(A, disp[ring], rcond=None)

    iv, iu = np.nonzero(inside)
    predicted = coef[0] * iu + coef[1] * iv + coef[2]
    denom = predicted.mean()
    if not np.isfinite(denom) or abs(denom) < 1e-9:
        return 0.0
    anomaly = (predicted - disp[inside]).mean() / denom
    if not np.isfinite(anomaly):
        return 0.0
    return float(np.clip(anomaly, 0.0, 1.0))
