import json
import zipfile

import pytest

from road_inspection.colab_import import import_colab_results


def make_zip(path, entries):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in entries.items():
            z.writestr(name, data)
    return path


def test_files_land_in_project_layout(tmp_path):
    zp = make_zip(tmp_path / "colab_results.zip", {
        "models/pothole_seg_n.pt": b"n",
        "models/pothole_seg_s.pt": b"s",
        "runs/pothole_yolov8n-seg/results.png": b"png",
        "runs/pothole_yolov8n-seg/weights/best.pt": b"best",
        "train_info.json": json.dumps({"yolov8n-seg": {"train_minutes": 50}}),
    })
    proj = tmp_path / "proj"
    out = import_colab_results(zp, proj)
    assert (proj / "models" / "pothole_seg_n.pt").read_bytes() == b"n"
    assert (proj / "models" / "pothole_seg_s.pt").read_bytes() == b"s"
    assert (proj / "runs" / "seg" / "pothole_yolov8n-seg" / "results.png").exists()
    assert json.loads((proj / "results" / "train_info.json").read_text())["yolov8n-seg"]["train_minutes"] == 50
    assert sorted(out["models"]) == ["pothole_seg_n.pt", "pothole_seg_s.pt"]


def test_train_info_is_merged_not_overwritten(tmp_path):
    proj = tmp_path / "proj"
    (proj / "results").mkdir(parents=True)
    (proj / "results" / "train_info.json").write_text(json.dumps({"old-model": {"train_minutes": 1}}))
    zp = make_zip(tmp_path / "r.zip", {"train_info.json": json.dumps({"yolov8s-seg": {"train_minutes": 99}})})
    import_colab_results(zp, proj)
    info = json.loads((proj / "results" / "train_info.json").read_text())
    assert set(info) == {"old-model", "yolov8s-seg"}


def test_paths_escaping_the_project_are_rejected(tmp_path):
    zp = make_zip(tmp_path / "evil.zip", {"../outside.txt": b"x"})
    with pytest.raises(ValueError):
        import_colab_results(zp, tmp_path / "proj")
    assert not (tmp_path / "outside.txt").exists()


def test_zip_without_models_raises(tmp_path):
    zp = make_zip(tmp_path / "empty.zip", {"notes.txt": b"hi"})
    with pytest.raises(ValueError):
        import_colab_results(zp, tmp_path / "proj")
