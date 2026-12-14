"""Command-line road inspection.

Usage:
    .venv/Scripts/python scripts/inspect_video.py VIDEO [--gps track.gpx] [--out results/my_run]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from road_inspection.config import DEFAULT_WEIGHTS, RESULTS_DIR  # noqa: E402
from road_inspection.geometry import CameraModel  # noqa: E402
from road_inspection.pipeline import inspect_video  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Detect, measure and map potholes in a dashcam video.")
    ap.add_argument("video", type=Path)
    ap.add_argument("--gps", type=Path, default=None, help=".gpx or .csv (time_s,lat,lon)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--height-m", type=float, default=1.3)
    ap.add_argument("--pitch-deg", type=float, default=10.0)
    ap.add_argument("--vfov-deg", type=float, default=50.0)
    a = ap.parse_args()

    out = a.out or RESULTS_DIR / f"run_{a.video.stem}"
    last = [-1]

    def progress(f: float) -> None:
        pct = int(f * 100)
        if pct // 10 != last[0]:
            last[0] = pct // 10
            print(f"  {pct:3d}%", flush=True)

    res = inspect_video(a.video, out, a.weights, a.gps, CameraModel(0, 0, a.height_m, a.pitch_deg, a.vfov_deg),
                        a.conf, progress=progress)
    print(f"\nFrames: {res.n_frames}  |  speed: {res.fps_processed:.1f} FPS  |  GPS simulated: {res.simulated_gps}")
    print(f"{'#':>3} {'level':<9} {'sev':>4} {'area m2':>8} {'depth %':>8} {'t (s)':>6}  lat, lon")
    for r in res.records:
        print(f"{r.pothole_id:>3} {r.level:<9} {r.severity:>4.0f} {r.area_m2:>8.2f} {r.depth_anomaly * 100:>8.1f} "
              f"{r.first_seen_s:>6.1f}  {r.lat:.6f}, {r.lon:.6f}")
    print(f"\nAnnotated video: {res.annotated_video}\nCSV: {res.csv_path}")


if __name__ == "__main__":
    main()
