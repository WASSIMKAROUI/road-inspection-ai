"""GPS: load a phone GPS log, interpolate positions in time, simulate a
route when no log exists, and merge duplicate potholes found on the same spot."""
from __future__ import annotations

import csv
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from road_inspection.tracking import PotholeRecord

EARTH_RADIUS_M = 6_371_000.0
TUNIS = (36.8065, 10.1815)


@dataclass
class GpsTrack:
    times_s: np.ndarray
    lats: np.ndarray
    lons: np.ndarray
    simulated: bool = False

    def position_at(self, t_s: float) -> tuple[float, float]:
        """Linear interpolation; clamps to the first/last fix outside the log."""
        lat = float(np.interp(t_s, self.times_s, self.lats))
        lon = float(np.interp(t_s, self.times_s, self.lons))
        return lat, lon


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def _sorted_track(times, lats, lons) -> GpsTrack:
    order = np.argsort(times)
    return GpsTrack(
        np.asarray(times, float)[order], np.asarray(lats, float)[order], np.asarray(lons, float)[order]
    )


def _load_gpx(path: Path) -> GpsTrack:
    root = ET.parse(path).getroot()
    times, lats, lons = [], [], []
    for el in root.iter():
        if el.tag.split("}")[-1] != "trkpt":
            continue
        t_el = next((c for c in el if c.tag.split("}")[-1] == "time"), None)
        if t_el is None or not t_el.text:
            continue
        t = datetime.fromisoformat(t_el.text.strip().replace("Z", "+00:00"))
        times.append(t.timestamp())
        lats.append(float(el.attrib["lat"]))
        lons.append(float(el.attrib["lon"]))
    if not times:
        raise ValueError(f"No timed track points in {path}")
    t0 = min(times)
    return _sorted_track([t - t0 for t in times], lats, lons)


def _load_csv(path: Path) -> GpsTrack:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty GPS file {path}")
    return _sorted_track(
        [float(r["time_s"]) for r in rows], [float(r["lat"]) for r in rows], [float(r["lon"]) for r in rows]
    )


def load_gps(path: Path) -> GpsTrack:
    """Load a ``.gpx`` (e.g. from a phone GPS-logger app) or a ``.csv`` with
    columns ``time_s,lat,lon`` (seconds from the start of the video)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".gpx":
        return _load_gpx(path)
    if ext == ".csv":
        return _load_csv(path)
    raise ValueError(f"Unsupported GPS file type: {ext} (use .gpx or .csv)")


def simulate_route(
    duration_s: float,
    start: tuple[float, float] = TUNIS,
    speed_kmh: float = 30.0,
    heading_deg: float = 90.0,
) -> GpsTrack:
    """Straight-line route at constant speed, used only when no GPS log exists."""
    duration_s = max(float(duration_s), 1.0)
    dist = speed_kmh / 3.6 * duration_s
    h = math.radians(heading_deg)
    dlat = math.degrees(dist * math.cos(h) / EARTH_RADIUS_M)
    dlon = math.degrees(dist * math.sin(h) / (EARTH_RADIUS_M * math.cos(math.radians(start[0]))))
    return GpsTrack(
        np.array([0.0, duration_s]),
        np.array([start[0], start[0] + dlat]),
        np.array([start[1], start[1] + dlon]),
        simulated=True,
    )


def _seen_together(a: PotholeRecord, b: PotholeRecord) -> bool:
    """True if the two records' visible time intervals overlap (unknown end = no)."""
    if a.last_seen_s is None or b.last_seen_s is None:
        return False
    return a.first_seen_s <= b.last_seen_s and b.first_seen_s <= a.last_seen_s


def merge_duplicates(records: list[PotholeRecord], radius_m: float = 8.0) -> list[PotholeRecord]:
    """Merge records closer than ``radius_m`` (same pothole seen twice, e.g. after
    the tracker lost it). Keeps the most severe one; ids are renumbered 1..N by
    severity. Records visible at the same time are never merged: they are
    physically different potholes that just share the vehicle's GPS fix."""
    kept: list[PotholeRecord] = []
    for r in sorted(records, key=lambda r: -r.severity):
        if r.lat is not None and r.lon is not None:
            dup = next(
                (
                    k
                    for k in kept
                    if k.lat is not None
                    and not _seen_together(k, r)
                    and haversine_m(k.lat, k.lon, r.lat, r.lon) <= radius_m
                ),
                None,
            )
            if dup is not None:
                dup.n_frames += r.n_frames
                dup.first_seen_s = min(dup.first_seen_s, r.first_seen_s)
                if dup.last_seen_s is not None and r.last_seen_s is not None:
                    dup.last_seen_s = max(dup.last_seen_s, r.last_seen_s)
                continue
        kept.append(r)
    for i, r in enumerate(kept, start=1):
        r.pothole_id = i
    return kept
