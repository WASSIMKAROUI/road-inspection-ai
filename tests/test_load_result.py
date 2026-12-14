import json
from pathlib import Path

from road_inspection.pipeline import load_result


def test_snapshot_paths_resolve_relative_to_the_run_folder(tmp_path):
    # a run folder copied to another computer must still find its snapshots
    run = tmp_path / "copied_run"
    (run / "snapshots").mkdir(parents=True)
    (run / "snapshots" / "pothole_1.jpg").write_bytes(b"jpg")
    rec = {"pothole_id": 1, "first_seen_s": 0.0, "n_frames": 3, "conf": 0.9, "area_m2": 0.3,
           "depth_anomaly": 0.0, "severity": 30.0, "level": "low", "lat": 36.8, "lon": 10.18,
           "snapshot_path": "snapshots/pothole_1.jpg", "last_seen_s": 1.0}
    summary = {"gps_simulated": True, "fps_processed": 5.0, "n_frames": 30}
    (run / "potholes.json").write_text(json.dumps({"summary": summary, "records": [rec], "route": []}))
    res = load_result(run)
    assert Path(res.records[0].snapshot_path) == run / "snapshots" / "pothole_1.jpg"
    assert Path(res.records[0].snapshot_path).exists()


def test_old_runs_without_last_seen_still_load(tmp_path):
    rec = {"pothole_id": 1, "first_seen_s": 0.0, "n_frames": 3, "conf": 0.9, "area_m2": 0.3,
           "depth_anomaly": 0.0, "severity": 30.0, "level": "low", "lat": 36.8, "lon": 10.18,
           "snapshot_path": None}
    summary = {"gps_simulated": True, "fps_processed": 5.0, "n_frames": 30}
    (tmp_path / "potholes.json").write_text(json.dumps({"summary": summary, "records": [rec], "route": []}))
    assert load_result(tmp_path).records[0].last_seen_s is None
