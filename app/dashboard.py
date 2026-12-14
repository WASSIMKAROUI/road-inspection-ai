"""Municipal road-inspection dashboard.

Run:  .venv/Scripts/streamlit run app/dashboard.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from streamlit_folium import st_folium  # noqa: E402

from road_inspection.config import DEFAULT_WEIGHTS, RESULTS_DIR  # noqa: E402
from road_inspection.geometry import CameraModel  # noqa: E402
from road_inspection.mapping import MARKER_COLORS, build_map  # noqa: E402
from road_inspection.pipeline import InspectionResult, inspect_video, load_result  # noqa: E402

st.set_page_config(page_title="Road Inspection AI", page_icon="🛣️", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem;}
      [data-testid="stMetricValue"] {font-size: 2rem;}
      .pitch {color: #6c757d; font-size: 1.05rem; margin-top: -0.6rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🛣️ Automatic Road-Damage Inspection")
st.markdown(
    '<div class="pitch">Every bus becomes a road inspector: a dashboard camera finds potholes, '
    "estimates how dangerous they are, and puts them on a repair map for the municipality.</div>",
    unsafe_allow_html=True,
)


def previous_runs() -> list[Path]:
    if not RESULTS_DIR.exists():
        return []
    runs = [p.parent for p in RESULTS_DIR.glob("*/potholes.json")]
    return sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True)


# a link like http://localhost:8501/?run=demo_run opens that run directly (handy for the live demo)
_linked = st.query_params.get("run")
if _linked and "result" not in st.session_state:
    _match = [p for p in previous_runs() if p.name == _linked]
    if _match:
        st.session_state["result"] = load_result(_match[0])

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Inspection")
    mode = st.radio("Source", ["Open a previous run", "Run a new inspection"], index=0)
    if mode == "Open a previous run":
        runs = previous_runs()
        if runs:
            choice = st.selectbox("Run", runs, format_func=lambda p: p.name)
            if st.button("Open", type="primary", width="stretch"):
                st.session_state["result"] = load_result(choice)
        else:
            st.info("No previous runs yet — run a new inspection.")
    else:
        video = st.file_uploader("Dashcam video", type=["mp4", "mov", "avi", "mkv"])
        gps = st.file_uploader("GPS log (optional)", type=["gpx", "csv"],
                               help="GPX from any GPS-logger app, or CSV with time_s,lat,lon. "
                                    "Start the GPS logger and the video recording at the same moment.")
        with st.expander("Camera setup", expanded=False):
            height_m = st.slider("Camera height (m)", 0.8, 3.0, 1.3, 0.1)
            pitch = st.slider("Downward tilt (°)", 0.0, 30.0, 10.0, 0.5)
            vfov = st.slider("Vertical field of view (°)", 30.0, 80.0, 50.0, 1.0)
        conf = st.slider("Detection confidence", 0.15, 0.8, 0.35, 0.05)
        if st.button("Run inspection", type="primary", width="stretch", disabled=video is None):
            run_dir = RESULTS_DIR / f"run_{time.strftime('%Y%m%d_%H%M%S')}_{Path(video.name).stem}"
            run_dir.mkdir(parents=True, exist_ok=True)
            vpath = run_dir / f"input{Path(video.name).suffix}"
            vpath.write_bytes(video.getbuffer())
            gpath = None
            if gps is not None:
                gpath = run_dir / f"gps{Path(gps.name).suffix}"
                gpath.write_bytes(gps.getbuffer())
            bar = st.progress(0.0, text="Analysing video… (don't touch the controls until it finishes)")
            try:
                st.session_state["result"] = inspect_video(
                    vpath, run_dir, DEFAULT_WEIGHTS, gpath, CameraModel(0, 0, height_m, pitch, vfov), conf,
                    progress=lambda f: bar.progress(
                        f, text="Saving the video…" if f >= 1.0 else f"Analysing video… {f:.0%}"),
                )
            except Exception as e:  # bad video or GPS file: show it instead of crashing the page
                st.error(f"Could not process this video / GPS file: {e}")
            finally:
                bar.empty()

    with st.expander("How it works"):
        st.markdown(
            "1. **Segmentation** — YOLOv8-seg finds each pothole's exact outline\n"
            "2. **Tracking** — ByteTrack counts each pothole once\n"
            "3. **Depth** — Depth Anything V2 estimates how far the floor sinks below the road\n"
            "4. **Size** — perspective geometry converts pixels to m²\n"
            "5. **Severity** — area + depth → 0–100 score\n"
            "6. **Map** — GPS position of every pothole, ranked repair list"
        )

res: InspectionResult | None = st.session_state.get("result")
if res is None:
    st.info("Open a previous run or upload a dashcam video in the sidebar to start.")
    st.stop()

s = res.summary or {}
by_level = s.get("by_level", {})
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Potholes found", len(res.records))
k2.metric("🔴 Critical", by_level.get("critical", 0))
k3.metric("🟠 Medium", by_level.get("medium", 0))
k4.metric("Total area (est.)", f"{s.get('total_area_m2_est', 0):.2f} m²")
k5.metric("Processing speed", f"{res.fps_processed:.1f} FPS")

if res.simulated_gps:
    st.warning("No GPS log was provided: positions on the map follow a **simulated route** (demo only).")
if not res.records:
    st.info("No potholes detected in this video.")

left, right = st.columns([1.1, 1])
with left:
    st.subheader("Annotated video")
    if res.annotated_video.exists():
        st.video(res.annotated_video.read_bytes())
with right:
    st.subheader("Pothole map")
    st_folium(build_map(res.records, res.route), height=420, use_container_width=True, returned_objects=[])

st.subheader("Repair priority list")
if res.records:
    df = pd.DataFrame(
        [
            {
                "Priority": r.pothole_id,
                "Level": r.level,
                "Severity /100": round(r.severity),
                "Area m² (est.)": round(r.area_m2, 2),
                "Depth % (est.)": round(r.depth_anomaly * 100, 1),
                "Seen at (s)": round(r.first_seen_s, 1),
                "Latitude": round(r.lat, 6) if r.lat is not None else None,
                "Longitude": round(r.lon, 6) if r.lon is not None else None,
            }
            for r in res.records
        ]
    )

    def color_level(v: str) -> str:
        return f"background-color: {MARKER_COLORS.get(v, '#fff')}; color: white; font-weight: 600"

    fmt = {"Area m² (est.)": "{:.2f}", "Depth % (est.)": "{:.1f}", "Seen at (s)": "{:.1f}",
           "Latitude": "{:.6f}", "Longitude": "{:.6f}"}
    st.dataframe(df.style.map(color_level, subset=["Level"]).format(fmt, na_rep="–"), hide_index=True, width="stretch")
    st.download_button("⬇️ Download repair list (CSV)", res.csv_path.read_bytes(),
                       file_name="potholes.csv", mime="text/csv")

    snaps = [r for r in res.records if r.snapshot_path and Path(r.snapshot_path).exists()][:8]
    if snaps:
        st.subheader("Most severe potholes")
        cols = st.columns(4)
        for i, r in enumerate(snaps):
            cols[i % 4].image(r.snapshot_path, caption=f"#{r.pothole_id} · {r.level} · {r.severity:.0f}/100",
                              width="stretch")
