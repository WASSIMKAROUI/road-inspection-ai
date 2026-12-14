# Automatic Road-Damage Inspection System — Design

Date: 2026-11-26 · Course: IIA5 Deep Learning mini-project (Ridha ALOUI)
Deadline: code + slides sent before Tue 2026-12-01, presentation 14h, room LP 120.

## Intent

Potholes in Tunisia cause accidents (especially motorbikes, at night, after rain
when water hides them) and vehicle damage. Municipalities detect them mostly from
complaints and manual inspections: slow and reactive. A cheap phone on the
dashboard of vehicles that already drive every street (buses, louages, taxis,
garbage trucks) could inspect roads automatically and give the municipality a
prioritized repair map.

Pitch: "Instead of waiting for citizens to complain, every bus becomes a road
inspector, at almost no cost."

## Goals

- A working prototype pipeline: dashcam video (+ optional GPS log) in →
  annotated video + municipal dashboard out.
- Technically advanced: several deep learning models working together, with
  proper evaluation (not a single off-the-shelf classifier).
- Runs on the group's laptop (GTX 1650, 4 GB VRAM, Windows, Python 3.12).

## Non-goals

- Exact pothole depth in centimeters (we produce calibrated *estimates* and say so).
- A production mobile app or a real municipal deployment.

## Anti-goals

- A demo that only works on the training dataset's images.
- Numbers or claims in the presentation that the code does not actually produce.

## Approaches considered

1. **Simple detector (boxes only)** — easy, but the group asked for something
   technically advanced. Rejected.
2. **Full inspection pipeline (chosen)** — segmentation + depth + size + severity
   + tracking + geo-mapping + real-time optimization. Approved by the group.
3. **Tunisian Derja speech recognition (Whisper fine-tune)** — advanced and useful,
   but little data and too risky for 4.5 days. Rejected.

## The pipeline (approved)

1. **Segmentation** — fine-tune YOLOv8-seg on a public pothole segmentation
   dataset; compare model sizes (n vs s) and report mAP / mask IoU.
2. **Depth estimation** — Depth Anything V2 Base (monocular; changed from Small on 2026-11-27 — Small showed no pothole depth signal, see ledger). Relative depth
   inside the pothole mask vs. the surrounding road ring → depth score.
3. **Real size** — perspective (bird's-eye) transform from camera height / field
   of view → approximate area in m².
4. **Severity score** — 0–100 combining area, relative depth and detection
   confidence → low / medium / critical. Formula documented and justified.
5. **Tracking** — ByteTrack so each pothole is counted once across frames.
6. **Geo-mapping** — sync GPS (GPX/CSV, or simulated route if absent) with video
   time; merge duplicates by distance; Folium map + ranked repair list.
7. **Real-time performance** — export to ONNX, measure FPS on the GTX 1650.

Deliverables: training notebook/scripts with plots, `inspect_video` pipeline CLI,
Streamlit dashboard (upload video → annotated video, map, priority list, stats),
README, and material for the slides (metrics, figures, demo video).

## Decisions made by the builder (Claude's calls)

- Isolated `.venv` in the project with CUDA-enabled PyTorch (system torch is CPU-only).
- Ultralytics for segmentation/tracking/export; Hugging Face `transformers` for depth.
- Streamlit + Folium for the dashboard (already familiar, runs locally offline-ish).
- If no real GPS log is available, the demo uses a clearly-labelled simulated route.

## Left open

- The group should film a real Tunisian road (phone on dashboard, ideally with a
  GPS-logging app) this weekend for the demo.
