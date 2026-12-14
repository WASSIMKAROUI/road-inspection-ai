"""Evaluate the trained pothole segmentation models on the held-out test split.

Writes results/metrics.json and copies plots into results/figures/.
Usage: .venv/Scripts/python scripts/evaluate.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.data.utils import check_det_dataset  # noqa: E402

from road_inspection.config import DATASET_YAML, FIGURES_DIR, MODELS_DIR, PROJECT_ROOT, RESULTS_DIR  # noqa: E402

MODELS = {"yolov8n-seg": MODELS_DIR / "pothole_seg_n.pt", "yolov8s-seg": MODELS_DIR / "pothole_seg_s.pt"}
PLOTS = ["MaskPR_curve.png", "BoxPR_curve.png", "confusion_matrix_normalized.png", "results.png"]


def prediction_grid(model: YOLO, images: list[Path], out: Path, n: int = 9) -> None:
    tiles = []
    for p in images[:n]:
        res = model.predict(str(p), conf=0.35, verbose=False, retina_masks=True)[0]
        tiles.append(cv2.resize(res.plot(), (426, 320)))
    while len(tiles) < n:
        tiles.append(np.zeros((320, 426, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, n, 3)]
    cv2.imwrite(str(out), np.vstack(rows))


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    info_path = RESULTS_DIR / "train_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    metrics: dict[str, dict] = {}
    for name, weights in MODELS.items():
        if not weights.exists():
            print(f"skip {name}: {weights} missing")
            continue
        model = YOLO(str(weights))
        val_dir = PROJECT_ROOT / "runs" / "val" / name
        # Final numbers on the held-out TEST split (never used for training or model selection)
        r = model.val(data=DATASET_YAML, split="test", batch=8, project=str(val_dir.parent), name=name,
                      exist_ok=True, plots=True, verbose=False)
        n_params = sum(p.numel() for p in model.model.parameters())
        per_class = {}
        for i, cname in r.names.items():
            mp, mr, m50, m5095 = r.seg.class_result(i)
            per_class[cname] = {"mask_precision": round(float(mp), 4), "mask_recall": round(float(mr), 4),
                                "mask_map50": round(float(m50), 4), "mask_map50_95": round(float(m5095), 4)}
        metrics[name] = {
            "split": "test",
            "box_map50": round(float(r.box.map50), 4),
            "box_map50_95": round(float(r.box.map), 4),
            "mask_map50": round(float(r.seg.map50), 4),
            "mask_map50_95": round(float(r.seg.map), 4),
            "precision": round(float(r.seg.mp), 4),
            "recall": round(float(r.seg.mr), 4),
            "per_class": per_class,
            "params_m": round(n_params / 1e6, 2),
            "train_minutes": info.get(name, {}).get("train_minutes"),
        }
        for plot in PLOTS:
            src = Path(r.save_dir) / plot
            if src.exists():
                shutil.copy2(src, FIGURES_DIR / f"{name}_{plot}")
        train_results = PROJECT_ROOT / info.get(name, {}).get("run_dir", "missing") / "results.png"
        if train_results.exists():
            shutil.copy2(train_results, FIGURES_DIR / f"{name}_training_curves.png")
        ds = check_det_dataset(DATASET_YAML)
        test_dir = Path(ds["test"])
        # a mix of sources so the grid shows both potholes and cracks
        grid_imgs = (sorted(test_dir.glob("pothole600__*.jpg"))[:3] + sorted(test_dir.glob("cracks-and-potholes-in-road__*.jpg"))[:3]
                     + sorted(test_dir.glob("cnr-road-dataset__*.jpg"))[:1] + sorted(test_dir.glob("crack500__*.jpg"))[:2])
        prediction_grid(model, grid_imgs, FIGURES_DIR / f"{name}_test_predictions.jpg")
        print(name, metrics[name])
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Wrote {RESULTS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
