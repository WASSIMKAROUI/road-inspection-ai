"""Fine-tune a YOLOv8 segmentation model on the pothole segmentation dataset.

Usage:
    .venv/Scripts/python scripts/train_seg.py --model yolov8n-seg
    .venv/Scripts/python scripts/train_seg.py --model yolov8s-seg
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from road_inspection.config import DATASET_YAML, MODELS_DIR, PROJECT_ROOT, RESULTS_DIR  # noqa: E402


def train(model_name: str, epochs: int, batch: int, imgsz: int, workers: int) -> Path:
    tag = model_name.replace("yolov8", "").replace("-seg", "")  # "n" / "s"
    run_name = f"pothole_{model_name}"
    model = YOLO(f"{model_name}.pt")  # COCO-pretrained weights → transfer learning
    t0 = time.time()
    try:
        model.train(
            data=DATASET_YAML,
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            patience=15,
            project=str(PROJECT_ROOT / "runs" / "seg"),
            name=run_name,
            exist_ok=True,
            workers=workers,
            cache=False,  # 8 GB RAM laptop: never cache images in memory
            seed=0,
            plots=True,
        )
    except torch.cuda.OutOfMemoryError:
        if batch <= 2:
            raise
        torch.cuda.empty_cache()
        print(f"CUDA out of memory with batch={batch}; retrying with batch={batch // 2}")
        return train(model_name, epochs, batch // 2, imgsz, workers)
    minutes = (time.time() - t0) / 60

    run_dir = PROJECT_ROOT / "runs" / "seg" / run_name
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dest = MODELS_DIR / f"pothole_seg_{tag}.pt"
    shutil.copy2(run_dir / "weights" / "best.pt", dest)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    info_path = RESULTS_DIR / "train_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    info[model_name] = {"train_minutes": round(minutes, 1), "epochs": epochs, "batch": batch,
                        "imgsz": imgsz, "run_dir": str(run_dir.relative_to(PROJECT_ROOT))}
    info_path.write_text(json.dumps(info, indent=2))
    print(f"Saved {dest} ({minutes:.1f} min)")
    return dest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8s-seg", choices=["yolov8n-seg", "yolov8s-seg"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workers", type=int, default=1)  # each worker is a full Python process (~0.7 GB RAM)
    a = ap.parse_args()
    train(a.model, a.epochs, a.batch, a.imgsz, a.workers)
