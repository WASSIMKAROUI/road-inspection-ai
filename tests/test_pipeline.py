import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from road_inspection.config import DATASET_YAML, DEFAULT_WEIGHTS

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not DEFAULT_WEIGHTS.exists(), reason="trained weights not available yet"),
]


def write_video(path: Path, w: int, h: int, seconds: float, fps: int = 30) -> Path:
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for _ in range(int(seconds * fps)):
        vw.write(np.zeros((h, w, 3), np.uint8))
    vw.release()
    return path


def test_blank_video_has_no_potholes(tmp_path):
    from road_inspection.pipeline import inspect_video

    video = write_video(tmp_path / "blank.mp4", 1280, 720, 2)
    res = inspect_video(video, tmp_path / "out")
    assert res.records == []
    assert res.simulated_gps
    assert res.annotated_video.exists() and res.annotated_video.suffix == ".mp4"
    rows = list(csv.reader(open(res.csv_path, encoding="utf-8")))
    assert len(rows) == 1 and "severity" in rows[0]


def test_portrait_video_runs(tmp_path):
    from road_inspection.pipeline import inspect_video

    video = write_video(tmp_path / "portrait.mp4", 720, 1280, 1)
    res = inspect_video(video, tmp_path / "out")
    assert res.n_frames == 30


@pytest.mark.skipif(not Path(DATASET_YAML).exists(),
                    reason="needs the Pothole Mix dataset (download it as the README says)")
def test_slideshow_of_real_potholes_is_detected(tmp_path):
    from ultralytics.data.utils import check_det_dataset

    from road_inspection.demo import make_slideshow
    from road_inspection.pipeline import inspect_video

    test_dir = Path(check_det_dataset(DATASET_YAML)["test"])
    val = sorted(test_dir.glob("pothole600__*.jpg"))[:5]  # held-out images with potholes
    # 45 frames = 1.5 s per image = ~12 m apart on the simulated 30 km/h route, so each image is a
    # separate place (the 8 m duplicate merge would otherwise join neighbouring images)
    video = make_slideshow(val, tmp_path / "slides.mp4", hold_frames=45)
    res = inspect_video(video, tmp_path / "out")
    assert len(res.records) >= 3
    for r in res.records:
        assert r.lat is not None and r.lon is not None
        assert Path(r.snapshot_path).exists()
        assert 0 <= r.severity <= 100
