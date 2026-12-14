"""Build data/demo/val_slideshow.mp4 from held-out car-view road images.

TEST ASSET ONLY: still images held for 45 frames each. Replace with a real
dashcam video of a Tunisian road for the final demo.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultralytics.data.utils import check_det_dataset  # noqa: E402

from road_inspection.config import DATA_DIR, DATASET_YAML  # noqa: E402
from road_inspection.demo import make_slideshow  # noqa: E402

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    ds = check_det_dataset(DATASET_YAML)
    root = Path(ds["test"]).parent.parent  # .../pothole-mix-yolo

    def has_pothole(split: str, img: Path) -> bool:
        t = (root / "labels" / split / f"{img.stem}.txt").read_text()
        return t.startswith("0 ") or "\n0 " in t

    # Car-mounted camera views only (the size maths assumes a windshield camera; pothole600 are
    # top-down close-ups). Held-out test images first, then validation images (never trained on).
    imgs = []
    for split in ("test", "val"):
        for src in ("cracks-and-potholes-in-road", "cnr-road-dataset"):
            imgs += [p for p in sorted((root / "images" / split).glob(f"{src}__*.jpg")) if has_pothole(split, p)]
    imgs = imgs[:n]
    # 1.5 s per image = ~12 m apart on the simulated route, so each image counts as a separate place
    out = make_slideshow(imgs, DATA_DIR / "demo" / "val_slideshow.mp4", hold_frames=45)
    print(f"Wrote {out} ({len(imgs)} images)")
