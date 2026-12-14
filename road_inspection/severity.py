"""Severity score (0-100) and level for a pothole.

score = 100 * ( w_area  * min(area_m2 / area_ref_m2, 1)
              + w_depth * min(depth_anomaly / depth_ref, 1) )

- area_ref_m2 = 0.5 m²: a pothole this wide spans most of a car wheel track.
- depth_ref = 0.03: the floor sits 3 % "farther" than the road plane predicts.
  Calibrated on Depth Anything V2 Base with ground-truth pothole masks: close-up
  potholes measured 0.002-0.05; potholes seen from a car at distance stay ~0
  (monocular depth cannot resolve them), so for dashcam footage area dominates.
Both terms saturate at 1 so one huge value cannot dominate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

Level = Literal["low", "medium", "critical"]


@dataclass
class SeverityConfig:
    area_ref_m2: float = 0.5
    depth_ref: float = 0.03
    w_area: float = 0.5
    w_depth: float = 0.5
    medium_at: float = 35.0
    critical_at: float = 65.0


def _clean(x: float) -> float:
    return x if (x is not None and math.isfinite(x) and x > 0) else 0.0


def severity_score(area_m2: float, depth_anomaly: float, cfg: SeverityConfig = SeverityConfig()) -> float:
    area_term = min(_clean(area_m2) / cfg.area_ref_m2, 1.0)
    depth_term = min(_clean(depth_anomaly) / cfg.depth_ref, 1.0)
    return 100.0 * (cfg.w_area * area_term + cfg.w_depth * depth_term)


def severity_level(score: float, cfg: SeverityConfig = SeverityConfig()) -> Level:
    if score >= cfg.critical_at:
        return "critical"
    if score >= cfg.medium_at:
        return "medium"
    return "low"
