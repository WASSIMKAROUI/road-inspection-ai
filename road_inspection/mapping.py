"""Folium map of detected potholes for the municipal dashboard."""
from __future__ import annotations

import base64
from pathlib import Path

import folium

from road_inspection.gps import TUNIS
from road_inspection.tracking import PotholeRecord

MARKER_COLORS = {"low": "#2e9e4f", "medium": "#f08c00", "critical": "#d6336c"}


def _thumb_html(path: str | None) -> str:
    if not path or not Path(path).exists():
        return ""
    b64 = base64.b64encode(Path(path).read_bytes()).decode()
    return f'<img src="data:image/jpeg;base64,{b64}" style="width:180px;border-radius:4px;margin-top:4px">'


def _popup(r: PotholeRecord) -> str:
    return (
        f"<b>Pothole #{r.pothole_id}</b> — <span style='color:{MARKER_COLORS.get(r.level, '#555')}'>"
        f"<b>{r.level}</b></span><br>"
        f"Severity: {r.severity:.0f}/100<br>"
        f"Area (est.): {r.area_m2:.2f} m²<br>"
        f"Depth anomaly (est.): {r.depth_anomaly * 100:.1f} %<br>"
        f"Seen at t={r.first_seen_s:.1f}s ({r.n_frames} frames)"
        f"{_thumb_html(r.snapshot_path)}"
    )


def build_map(records: list[PotholeRecord], route: list[tuple[float, float]] | None = None) -> folium.Map:
    located = [r for r in records if r.lat is not None and r.lon is not None]
    pts = [(r.lat, r.lon) for r in located] + list(route or [])
    if pts:
        center = [sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)]
    else:
        center = [TUNIS[0], TUNIS[1]]
    m = folium.Map(location=center, zoom_start=16 if pts else 13, tiles="OpenStreetMap")
    if route and len(route) >= 2:
        folium.PolyLine(route, color="#3b5bdb", weight=4, opacity=0.7, tooltip="Inspected route").add_to(m)
    for r in located:
        color = MARKER_COLORS.get(r.level, "#555555")
        folium.CircleMarker(
            location=(r.lat, r.lon),
            radius=7 + r.severity / 12,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.85,
            tooltip=f"#{r.pothole_id} {r.level} ({r.severity:.0f})",
            popup=folium.Popup(_popup(r), max_width=220),
        ).add_to(m)
    if len(pts) >= 2:
        m.fit_bounds([[min(p[0] for p in pts), min(p[1] for p in pts)],
                      [max(p[0] for p in pts), max(p[1] for p in pts)]], padding=(30, 30))
    return m
