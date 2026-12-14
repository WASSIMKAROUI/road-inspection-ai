# 🛣️ Automatic Road-Damage Inspection System

IIA5 Deep Learning mini-project — supervisor: Ridha ALOUI.

> **Every bus becomes a road inspector.** A phone on the dashboard of vehicles that
> already drive every street (buses, louages, taxis, garbage trucks) films the road.
> Our system finds the potholes, estimates how dangerous each one is, and gives the
> municipality a map and a ranked repair list.

## The problem (Tunisia)

- **Safety** — potholes cause accidents, especially for motorbikes, at night and after
  rain, when water fills the hole and hides it.
- **Cost for citizens** — burst tyres, bent rims, broken suspensions.
- **Slow detection** — municipalities mostly learn about potholes from complaints or
  manual inspections: slow, expensive and reactive.

## The pipeline

![pipeline](results/figures/pipeline_diagram.png)

| # | Stage | Model / method | Output |
|---|---|---|---|
| 1 | Segmentation | **YOLOv8-seg**, fine-tuned (transfer learning from COCO) on Pothole Mix | pixel mask of every pothole and crack |
| 2 | Tracking | **ByteTrack** multi-object tracker | one id per physical pothole across frames |
| 3 | Depth | **Depth Anything V2 Base** (monocular depth, zero-shot) + road-plane fit | depth anomaly: how far the floor sinks below the road |
| 4 | Size | pinhole camera + flat-road geometry (bird's-eye projection) | area in m² (estimate) |
| 5 | Severity | `50·min(area/0.5 m²,1) + 50·min(depth/3 %,1)` | score 0–100 → low / medium / critical |
| 6 | Geo-mapping | GPS log (GPX/CSV) interpolated at detection time, duplicates merged within 8 m | map + repair priority list |
| 7 | Real-time | ONNX export, FP32 vs FP16, benchmark on a GTX 1650 | FPS table |

## Dataset

**Pothole Mix** (SHREC 2022 benchmark) — 4 340 image/mask pairs, split 3 340 / 496 / 504
(train / val / test), 2 classes: **pothole** and **crack**. Assembled from Crack500,
GAPs384, EdmCrack600, Pothole600, "Cracks and potholes in road images" and CNR road images.
Licence: CC BY-NC-SA 4.0 (+ original licences of each sub-dataset).
Source: https://data.mendeley.com/datasets/kfth5g2xk3

All reported metrics are on the **held-out test split**, never used for training or model selection.

## Results

All numbers below are on the **held-out test split (504 images)**, never used for training or
model selection. Both models: 40 epochs, batch 16, 640 px, Google Colab T4.

| Model | Params | Train time | **Pothole** mask mAP50 | Pothole mask mAP50-95 | Pothole P / R | Crack mask mAP50 | Both classes mask mAP50 |
|---|---|---|---|---|---|---|---|
| YOLOv8n-seg | 3.4 M | 79 min | 0.756 | 0.378 | 0.64 / 0.75 | 0.067 | 0.411 |
| **YOLOv8s-seg** (used) | 11.8 M | 51 min | **0.772** | **0.424** | 0.65 / 0.79 | 0.076 | 0.424 |

- **Potholes are detected well** (mAP50 0.77, recall 0.79). **Cracks are not** (0.08): they are
  thin lines split into ~35 000 tiny polygons in the labels, a poor fit for instance segmentation.
  The pipeline therefore scores potholes only.
- **Speed (GTX 1650 laptop, 640 px):** YOLOv8s-seg 47 FPS and YOLOv8n-seg 53 FPS in PyTorch FP32.
  FP16 is *slower* on this GPU (no tensor cores). ONNX Runtime fell back to CPU: 7 FPS for the n
  model without any GPU. Depth Anything V2 Base: ~530 ms per frame, so depth runs on every 3rd
  frame. **Full pipeline: 5.5 FPS**, fine for processing a day of bus footage overnight.
- **Depth, measured honestly.** On ground-truth pothole masks, Depth Anything V2 *Small* gave no
  usable signal. *Base* sees close-up potholes (floor 0.2 – 5 % "deeper" than the road plane), but
  for potholes seen from a car at a distance both models give ~0 (noise). On dashcam footage the
  severity score is therefore driven mainly by the estimated **area**.
- Demo run (`results/demo_run`, 30 car-view photos from the test + validation splits (never trained on) played as a 45 s video, camera tilt
  22°): 59 potholes → 1 critical, 24 medium, 34 low, total ≈ 76 m².

Figures for the slides are in `results/figures/` (`model_comparison.png`, `fps_comparison.png`,
`demo_frames.jpg`, `pipeline_diagram.png`, `severity_map.png`, PR curves, confusion matrices,
training curves, test-set prediction grids).

## Setup (Windows, NVIDIA GPU)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\python -m pip install -r requirements.txt
```

## How to run

```powershell
# 1. data: download Pothole Mix into data/raw/ and unzip, then convert to YOLO format
.venv\Scripts\python scripts\prepare_pothole_mix.py
# 2. train both models and evaluate on the test split
.venv\Scripts\python scripts\train_seg.py --model yolov8n-seg --epochs 40
.venv\Scripts\python scripts\train_seg.py --model yolov8s-seg --epochs 40
.venv\Scripts\python scripts\evaluate.py
# 3. inspect a video (GPS optional: .gpx from any GPS-logger app, or CSV time_s,lat,lon)
.venv\Scripts\python scripts\inspect_video.py my_drive.mp4 --gps my_drive.gpx --height-m 1.3 --pitch-deg 10
#    (demo without a real video: make_demo_video.py, then inspect data\demo\val_slideshow.mp4 --pitch-deg 22)
#    (training on Google Colab instead: see colab\COLAB_GUIDE.md and scripts\import_colab_results.py)
# 4. dashboard
.venv\Scripts\streamlit run app\dashboard.py
# 5. speed benchmark and slide figures
.venv\Scripts\python scripts\export_benchmark.py
.venv\Scripts\python scripts\make_figures.py
# tests
.venv\Scripts\python -m pytest
```

## Project structure

```
road_inspection/   geometry.py  depth.py  severity.py  tracking.py  gps.py
                   mapping.py   pipeline.py  dataset.py  demo.py  config.py
scripts/           prepare_pothole_mix.py  train_seg.py  evaluate.py  inspect_video.py
                   make_demo_video.py  export_benchmark.py  make_figures.py
app/dashboard.py   Streamlit municipal dashboard
tests/             unit + integration tests (pytest)
results/           metrics.json, benchmark.json, figures/, inspection runs
```

## Limitations (honest)

- **Depth and area are estimates.** Monocular depth is relative; area assumes a flat road
  and a known camera height/tilt. They are good for *ranking* potholes, not for exact cm.
- **The training data is not Tunisian.** Roads, lighting and camera angles differ; a
  fine-tuning round on Tunisian footage is the obvious next step.
- **Without a GPS log the route is simulated** — the dashboard says so explicitly.
- A GPS log is assumed to start when the video starts (start both at the same moment).
- Two potholes that appear in the same frames share the vehicle's GPS fix (the map shows them on top
  of each other); they are kept as separate potholes.
- Cracks are thin structures: crack mask mAP50 is only 0.08, so cracks are not scored.
- Monocular depth cannot see the depth of a pothole far from the camera; on dashcam footage
  the severity mostly reflects the area.
- Area needs the camera's height and tilt; wrong values give wrong m² (set them in the dashboard).

## Future work

Fine-tune on Tunisian roads · run on a phone (the ONNX model) · merge detections from many
vehicles over time to track how fast a pothole grows · automatic reports to the municipality.
