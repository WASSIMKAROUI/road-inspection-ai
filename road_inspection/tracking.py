"""Aggregate per-frame tracked detections into one record per physical pothole.

ByteTrack (inside Ultralytics) gives each pothole a stable id across frames.
Here we collect every observation of an id and summarise it once, so a pothole
visible in 50 frames is counted a single time.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from road_inspection.severity import severity_level, severity_score

CROP_PAD_PX = 20


@dataclass
class FrameDetection:
    track_id: int
    conf: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels
    area_m2: float
    depth_anomaly: float


@dataclass
class PotholeRecord:
    pothole_id: int
    first_seen_s: float
    n_frames: int
    conf: float
    area_m2: float
    depth_anomaly: float
    severity: float
    level: str
    lat: float | None = None
    lon: float | None = None
    snapshot_path: str | None = None
    last_seen_s: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Track:
    first_seen_s: float
    last_seen_s: float = 0.0
    areas: list[float] = field(default_factory=list)
    depths: list[float] = field(default_factory=list)
    best_conf: float = -1.0
    best_crop: np.ndarray | None = None


def _crop(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    x1, y1 = max(0, int(x1) - CROP_PAD_PX), max(0, int(y1) - CROP_PAD_PX)
    x2, y2 = min(w, int(x2) + CROP_PAD_PX), min(h, int(y2) + CROP_PAD_PX)
    if x2 <= x1 or y2 <= y1:
        return frame.copy()
    return frame[y1:y2, x1:x2].copy()


class TrackAggregator:
    def __init__(self, min_frames: int = 3):
        self.min_frames = min_frames
        self._tracks: dict[int, _Track] = {}

    def update(self, t_s: float, dets: list[FrameDetection], frame_bgr: np.ndarray) -> None:
        for d in dets:
            tr = self._tracks.setdefault(d.track_id, _Track(first_seen_s=t_s))
            tr.last_seen_s = t_s
            tr.areas.append(d.area_m2)
            tr.depths.append(d.depth_anomaly)
            if d.conf > tr.best_conf:
                tr.best_conf = d.conf
                tr.best_crop = _crop(frame_bgr, d.box)

    def finalize(self) -> tuple[list[PotholeRecord], dict[int, np.ndarray]]:
        records: list[tuple[PotholeRecord, np.ndarray | None]] = []
        for tr in self._tracks.values():
            if len(tr.areas) < self.min_frames:
                continue
            area = float(np.median(tr.areas))
            measured = [d for d in tr.depths if np.isfinite(d)]  # NaN = no depth map on that frame
            depth = float(np.median(measured)) if measured else 0.0
            score = severity_score(area, depth)
            rec = PotholeRecord(
                pothole_id=0,
                first_seen_s=tr.first_seen_s,
                n_frames=len(tr.areas),
                conf=float(tr.best_conf),
                area_m2=area,
                depth_anomaly=depth,
                severity=score,
                level=severity_level(score),
                last_seen_s=tr.last_seen_s,
            )
            records.append((rec, tr.best_crop))
        records.sort(key=lambda rc: (-rc[0].severity, rc[0].first_seen_s))
        crops: dict[int, np.ndarray] = {}
        out: list[PotholeRecord] = []
        for i, (rec, crop) in enumerate(records, start=1):
            rec.pothole_id = i
            out.append(rec)
            if crop is not None:
                crops[i] = crop
        return out, crops
