"""Export to ONNX and benchmark real-time speed on this machine.

Writes models/pothole_seg_{n,s}.onnx, results/benchmark.json and
results/figures/fps_comparison.png.
Usage: .venv/Scripts/python scripts/export_benchmark.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from road_inspection.config import DATA_DIR, FIGURES_DIR, MODELS_DIR, RESULTS_DIR  # noqa: E402

WARMUP, N = 10, 200
IMGSZ = 640


def frames_from_demo(n: int) -> list:
    cap = cv2.VideoCapture(str(DATA_DIR / "demo" / "val_slideshow.mp4"))
    out = []
    while len(out) < n:
        ok, f = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, f = cap.read()
            if not ok:
                break
        out.append(f)
    return out


def time_model(predict, frames) -> float:
    for f in frames[:WARMUP]:
        predict(f)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for f in frames:
        predict(f)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / len(frames)


def main() -> None:
    frames = frames_from_demo(N)
    rows = []
    for tag in ("n", "s"):
        pt = MODELS_DIR / f"pothole_seg_{tag}.pt"
        if not pt.exists():
            continue
        name = f"yolov8{tag}-seg"
        model = YOLO(str(pt))
        for half in (False, True):
            s = time_model(lambda f: model.predict(f, imgsz=IMGSZ, half=half, verbose=False), frames)
            rows.append({"model": name, "runtime": "PyTorch", "precision": "FP16" if half else "FP32",
                         "imgsz": IMGSZ, "ms_per_frame": round(s * 1000, 2), "fps": round(1 / s, 1)})
            print(rows[-1])
        onnx_path = Path(model.export(format="onnx", imgsz=IMGSZ, dynamic=False, simplify=True))
        onnx_model = YOLO(str(onnx_path), task="segment")
        s = time_model(lambda f: onnx_model.predict(f, imgsz=IMGSZ, verbose=False), frames)
        import onnxruntime as ort

        # report the provider that really runs (the CUDA provider can silently fall back to CPU)
        provider = ort.InferenceSession(str(onnx_path), providers=ort.get_available_providers()).get_providers()[0]
        device = "GPU" if provider in ("CUDAExecutionProvider", "TensorrtExecutionProvider") else "CPU"
        rows.append({"model": name, "runtime": f"ONNX Runtime ({device})", "precision": "FP32", "imgsz": IMGSZ,
                     "ms_per_frame": round(s * 1000, 2), "fps": round(1 / s, 1)})
        print(rows[-1])

    from road_inspection.depth import DepthEstimator

    de = DepthEstimator()
    s = time_model(de.predict, frames[:60])
    from road_inspection.depth import DEFAULT_DEPTH_MODEL

    depth_name = DEFAULT_DEPTH_MODEL.split("/")[-1].replace("-hf", "").replace("-", " ")
    rows.append({"model": depth_name, "runtime": "PyTorch", "precision": "FP32" if de.dtype == torch.float32 else "FP16",
                 "imgsz": 518, "ms_per_frame": round(s * 1000, 2), "fps": round(1 / s, 1)})
    print(rows[-1])

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "benchmark.json").write_text(json.dumps(
        {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "rows": rows}, indent=2))

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    labels = [f"{r['model']}\n{r['runtime']} {r['precision']}" for r in rows]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.barh(labels, [r["fps"] for r in rows], color="#3b5bdb")
    ax.bar_label(bars, fmt="%.0f FPS", padding=3)
    ax.axvline(30, color="#d6336c", ls="--", lw=1)
    ax.text(30.5, len(rows) - 0.6, "real-time (30 FPS)", color="#d6336c", fontsize=9, va="top")
    ax.set_xlabel("Frames per second (higher is better)")
    ax.set_title(f"Inference speed on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fps_comparison.png", dpi=150)
    print("Wrote results/benchmark.json and results/figures/fps_comparison.png")


if __name__ == "__main__":
    main()
