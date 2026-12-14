"""End-to-end inspection: dashcam video (+ optional GPS log) → annotated video,
per-pothole records (CSV/JSON) and snapshots.

Per frame:  YOLOv8-seg + ByteTrack  →  masks with stable ids
            Depth Anything V2       →  relative disparity map
            geometry                →  area (m², est.)
            depth_anomaly           →  how far the floor sinks below the road
            severity                →  0-100 score + level
After the video: aggregate per track → attach GPS → merge duplicates → save.
"""
from __future__ import annotations

import csv
import json
import subprocess
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from road_inspection.config import DEFAULT_WEIGHTS, POTHOLE_CLASS
from road_inspection.depth import depth_anomaly
from road_inspection.geometry import CameraModel, mask_area_m2
from road_inspection.gps import GpsTrack, load_gps, merge_duplicates, simulate_route
from road_inspection.severity import severity_level, severity_score
from road_inspection.tracking import FrameDetection, PotholeRecord, TrackAggregator

MAX_SIDE = 1280  # frames are downscaled to this for speed (4K phone videos)
LEVEL_COLORS = {"low": (60, 180, 75), "medium": (0, 165, 255), "critical": (40, 40, 230)}  # BGR
CSV_FIELDS = [f.name for f in fields(PotholeRecord)] + ["gps_simulated"]

_depth_singleton = None


def get_depth_estimator():
    global _depth_singleton
    if _depth_singleton is None:
        from road_inspection.depth import DepthEstimator

        _depth_singleton = DepthEstimator()
    return _depth_singleton


@dataclass
class InspectionResult:
    records: list[PotholeRecord]
    annotated_video: Path
    csv_path: Path
    json_path: Path
    simulated_gps: bool
    fps_processed: float
    n_frames: int
    route: list[tuple[float, float]] | None = None
    summary: dict | None = None


def _transcode_h264(src: Path, dst: Path) -> None:
    """Browsers (and Streamlit) need H.264 MP4; OpenCV can't write it reliably on Windows."""
    import imageio_ffmpeg

    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src),
           "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)]
    subprocess.run(cmd, check=True)


def _draw(frame: np.ndarray, mask: np.ndarray, box, tid: int, score: float, level: str) -> None:
    color = LEVEL_COLORS[level]
    overlay = frame.copy()
    overlay[mask] = color
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, dst=frame)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(frame, contours, -1, color, 2)
    x1, y1 = int(box[0]), int(box[1])
    label = f"#{tid} {level} {score:.0f}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    y_top = max(0, y1 - th - 8)
    cv2.rectangle(frame, (x1, y_top), (x1 + tw + 8, y_top + th + 8), color, -1)
    cv2.putText(frame, label, (x1 + 4, y_top + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def _hud(frame: np.ndarray, t_s: float, n_seen: int) -> None:
    text = f"t={t_s:5.1f}s  potholes tracked: {n_seen}"
    cv2.rectangle(frame, (0, 0), (360, 32), (0, 0, 0), -1)
    cv2.putText(frame, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def inspect_video(
    video_path: Path,
    out_dir: Path,
    weights: Path = DEFAULT_WEIGHTS,
    gps_path: Path | None = None,
    camera: CameraModel | None = None,
    conf: float = 0.35,
    depth_every: int = 3,
    progress: Callable[[float], None] | None = None,
) -> InspectionResult:
    from ultralytics import YOLO

    video_path, out_dir = Path(video_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "snapshots").mkdir(exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    # parse the GPS log now, so a bad file fails in seconds instead of after the whole video
    gps_track = load_gps(Path(gps_path)) if gps_path else None

    model = YOLO(str(weights))  # fresh instance → fresh tracker state per video
    depth_model = None
    agg = TrackAggregator(min_frames=3)
    seen_ids: set[int] = set()
    last_depth: dict[int, float] = {}  # per track, for the on-screen label only
    raw_path = out_dir / "annotated_raw.avi"
    writer = None
    cam = None
    idx = 0
    frames_with_dets = 0
    t_start = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if max(h, w) > MAX_SIDE:
            s = MAX_SIDE / max(h, w)
            frame = cv2.resize(frame, (int(w * s) // 2 * 2, int(h * s) // 2 * 2))
            h, w = frame.shape[:2]
        if cam is None:
            base = camera or CameraModel(w, h)
            cam = CameraModel(w, h, base.height_m, base.pitch_deg, base.vfov_deg)
        if writer is None:
            writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
        t_s = idx / fps

        res = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=conf, classes=[POTHOLE_CLASS],
                          retina_masks=True, verbose=False)[0]
        dets: list[FrameDetection] = []
        annotated = frame.copy()
        if res.masks is not None and res.boxes is not None and res.boxes.id is not None:
            if depth_model is None:
                depth_model = get_depth_estimator()
            # depth only every Nth frame with detections; the other frames get NaN (not measured)
            # instead of reusing an old depth map, which would not line up with a moving camera
            disp = depth_model.predict(frame) if frames_with_dets % max(1, depth_every) == 0 else None
            frames_with_dets += 1
            masks = res.masks.data.cpu().numpy() > 0.5
            ids = res.boxes.id.int().cpu().tolist()
            confs = res.boxes.conf.cpu().tolist()
            boxes = res.boxes.xyxy.cpu().numpy()
            for m, tid, c, b in zip(masks, ids, confs, boxes):
                if m.shape != (h, w):
                    m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                area = mask_area_m2(m, cam)
                dep = depth_anomaly(disp, m) if disp is not None else float("nan")
                if np.isfinite(dep):
                    last_depth[tid] = dep
                # label uses the track's last measured depth so it does not flicker between frames
                score = severity_score(area, last_depth.get(tid, 0.0))
                dets.append(FrameDetection(tid, float(c), tuple(int(v) for v in b), area, dep))
                seen_ids.add(tid)
                _draw(annotated, m, b, tid, score, severity_level(score))
        agg.update(t_s, dets, frame)
        _hud(annotated, t_s, len(seen_ids))
        writer.write(annotated)
        idx += 1
        if progress and total > 0:
            progress(min(idx / total, 1.0))

    cap.release()
    if writer is not None:
        writer.release()
    elapsed = time.time() - t_start
    duration = idx / fps

    records, crops = agg.finalize()
    route = gps_track if gps_track is not None else simulate_route(duration)
    crop_by_obj = {id(r): crops.get(r.pothole_id) for r in records}
    for r in records:
        r.lat, r.lon = route.position_at(r.first_seen_s)
    records = merge_duplicates(records)
    for r in records:
        crop = crop_by_obj.get(id(r))
        if crop is not None:
            p = out_dir / "snapshots" / f"pothole_{r.pothole_id}.jpg"
            cv2.imwrite(str(p), crop)
            r.snapshot_path = p.relative_to(out_dir).as_posix()  # relative: run folders can be copied

    annotated_mp4 = out_dir / "annotated.mp4"
    if raw_path.exists():
        _transcode_h264(raw_path, annotated_mp4)
        raw_path.unlink()

    route_pts = _route_points(route, duration)
    summary = {
        "video": video_path.name,
        "n_frames": idx,
        "duration_s": round(duration, 2),
        "fps_processed": round(idx / elapsed, 2) if elapsed > 0 else 0.0,
        "n_potholes": len(records),
        "by_level": {lv: sum(r.level == lv for r in records) for lv in ("critical", "medium", "low")},
        "total_area_m2_est": round(sum(r.area_m2 for r in records), 3),
        "gps_simulated": route.simulated,
        "camera": {"height_m": cam.height_m, "pitch_deg": cam.pitch_deg, "vfov_deg": cam.vfov_deg} if cam else None,
    }
    csv_path = out_dir / "potholes.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        wr.writeheader()
        for r in records:
            wr.writerow({**r.to_dict(), "gps_simulated": route.simulated})
    json_path = out_dir / "potholes.json"
    json_path.write_text(json.dumps(
        {"summary": summary, "records": [r.to_dict() for r in records], "route": route_pts}, indent=2))
    _resolve_snapshots(records, out_dir)

    return InspectionResult(records, annotated_mp4, csv_path, json_path, route.simulated,
                            summary["fps_processed"], idx, route_pts, summary)


def _route_points(route: GpsTrack, duration: float, n: int = 100) -> list[tuple[float, float]]:
    ts = np.linspace(0, max(duration, 0.0), n)
    return [route.position_at(float(t)) for t in ts]


def _resolve_snapshots(records: list[PotholeRecord], out_dir: Path) -> list[PotholeRecord]:
    for r in records:
        if r.snapshot_path and not Path(r.snapshot_path).is_absolute():
            r.snapshot_path = str(out_dir / r.snapshot_path)
    return records


def load_result(out_dir: Path) -> InspectionResult:
    """Reload a previous run (used by the dashboard so demos don't wait for processing)."""
    out_dir = Path(out_dir)
    data = json.loads((out_dir / "potholes.json").read_text())
    records = _resolve_snapshots([PotholeRecord(**r) for r in data["records"]], out_dir)
    s = data["summary"]
    return InspectionResult(records, out_dir / "annotated.mp4", out_dir / "potholes.csv",
                            out_dir / "potholes.json", s["gps_simulated"], s["fps_processed"],
                            s["n_frames"], [tuple(p) for p in data.get("route", [])], s)
