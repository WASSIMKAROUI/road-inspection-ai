import numpy as np
import pytest

from road_inspection.tracking import FrameDetection, TrackAggregator

FRAME = np.full((360, 640, 3), 128, np.uint8)


def det(tid, area, depth=0.02, conf=0.8, box=(100, 100, 200, 180)):
    return FrameDetection(track_id=tid, conf=conf, box=box, area_m2=area, depth_anomaly=depth)


def test_no_detections_gives_no_records():
    a = TrackAggregator()
    a.update(0.0, [], FRAME)
    assert a.finalize() == ([], {})


def test_track_seen_in_too_few_frames_is_dropped():
    a = TrackAggregator(min_frames=3)
    a.update(0.0, [det(1, 0.3)], FRAME)
    a.update(0.1, [det(1, 0.3)], FRAME)
    assert a.finalize()[0] == []


def test_median_values_sorting_and_renumbering():
    a = TrackAggregator(min_frames=3)
    for i, area in enumerate([0.1, 0.2, 0.3]):
        a.update(1.0 + i * 0.1, [det(7, area, 0.02, conf=0.5 + i * 0.1)], FRAME)
    for i in range(3):
        a.update(2.0 + i * 0.1, [det(9, 0.6, 0.1)], FRAME)
    records, crops = a.finalize()
    assert [r.pothole_id for r in records] == [1, 2]
    top = records[0]
    assert top.area_m2 == pytest.approx(0.6) and top.level == "critical"
    assert top.first_seen_s == pytest.approx(2.0) and top.n_frames == 3
    low = records[1]
    assert low.area_m2 == pytest.approx(0.2) and low.conf == pytest.approx(0.7)
    assert set(crops) == {1, 2}


def test_crop_is_nonempty_image():
    a = TrackAggregator(min_frames=1)
    a.update(0.0, [det(3, 0.2, box=(630, 350, 700, 400))], FRAME)  # box partly outside the frame
    _, crops = a.finalize()
    assert crops[1].ndim == 3 and crops[1].size > 0


def test_frames_without_depth_measurement_are_ignored():
    # depth is only measured every few frames; the others carry NaN
    a = TrackAggregator(min_frames=3)
    for i, dep in enumerate([0.03, float("nan"), float("nan"), 0.05]):
        a.update(i * 0.1, [det(1, 0.3, dep)], FRAME)
    records, _ = a.finalize()
    assert records[0].depth_anomaly == pytest.approx(0.04)
    assert records[0].n_frames == 4


def test_track_with_no_depth_measurement_gets_zero_depth():
    a = TrackAggregator(min_frames=3)
    for i in range(3):
        a.update(i * 0.1, [det(1, 0.3, float("nan"))], FRAME)
    records, _ = a.finalize()
    assert records[0].depth_anomaly == 0.0


def test_record_keeps_last_seen_time():
    a = TrackAggregator(min_frames=3)
    for t in (1.0, 1.5, 2.25):
        a.update(t, [det(1, 0.3)], FRAME)
    records, _ = a.finalize()
    assert records[0].first_seen_s == pytest.approx(1.0)
    assert records[0].last_seen_s == pytest.approx(2.25)
