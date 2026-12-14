"""Convert the Pothole Mix dataset (SHREC 2022) to YOLO segmentation format.

Input : data/raw/pothole-mix/{training,validation,testing}/<subset>/{images,masks}
Output: data/pothole-mix-yolo/{images,labels}/{train,val,test} + data/pothole-mix.yaml
Usage : .venv/Scripts/python scripts/prepare_pothole_mix.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from road_inspection.config import DATA_DIR  # noqa: E402
from road_inspection.dataset import CLASS_NAMES, format_label_lines, mask_to_yolo_polygons  # noqa: E402

SRC = DATA_DIR / "raw" / "pothole-mix"
DST = DATA_DIR / "pothole-mix-yolo"
SPLITS = {"training": "train", "validation": "val", "testing": "test"}
MAX_SIDE = 1024


def convert(img_path: Path, mask_path: Path, split: str, subset: str) -> Counter:
    img = cv2.imread(str(img_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_COLOR)
    if img is None or mask is None:
        return Counter(skipped=1)
    polys = mask_to_yolo_polygons(mask, min_area_px=30.0 * (mask.shape[0] * mask.shape[1]) / (640 * 640))
    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    stem = f"{subset}__{img_path.stem}"
    cv2.imwrite(str(DST / "images" / split / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    (DST / "labels" / split / f"{stem}.txt").write_text(format_label_lines(polys))
    c = Counter(images=1)
    for cls, _ in polys:
        c[CLASS_NAMES[cls]] += 1
    if not polys:
        c["background_only"] += 1
    return c


def main() -> None:
    jobs = []
    for src_split, split in SPLITS.items():
        (DST / "images" / split).mkdir(parents=True, exist_ok=True)
        (DST / "labels" / split).mkdir(parents=True, exist_ok=True)
        for subset_dir in sorted((SRC / src_split).iterdir()):
            masks = {p.stem: p for p in (subset_dir / "masks").glob("*")}
            for img in sorted((subset_dir / "images").glob("*")):
                if img.stem in masks:
                    jobs.append((img, masks[img.stem], split, subset_dir.name))
    print(f"{len(jobs)} image/mask pairs")
    stats: dict[str, Counter] = {s: Counter() for s in SPLITS.values()}
    with ThreadPoolExecutor(max_workers=4) as ex:
        for (_, _, split, _), c in zip(jobs, ex.map(lambda j: convert(*j), jobs)):
            stats[split] += c
    yaml = (
        f"# Pothole Mix (SHREC 2022), CC BY-NC-SA 4.0 + original sub-dataset licences\n"
        f"path: {DST.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n  0: pothole\n  1: crack\n"
    )
    (DATA_DIR / "pothole-mix.yaml").write_text(yaml)
    (DST / "stats.json").write_text(json.dumps({k: dict(v) for k, v in stats.items()}, indent=2))
    for k, v in stats.items():
        print(k, dict(v))


if __name__ == "__main__":
    main()
