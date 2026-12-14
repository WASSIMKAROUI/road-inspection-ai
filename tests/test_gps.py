from pathlib import Path

import numpy as np
import pytest

from road_inspection.gps import GpsTrack, haversine_m, load_gps, merge_duplicates, simulate_route
from road_inspection.tracking import PotholeRecord

DATA = Path(__file__).parent / "data"


def track():
    return GpsTrack(np.array([0.0, 10.0]), np.array([36.0, 36.001]), np.array([10.0, 10.0]))


def rec(pid, lat, lon, severity, n=3):
    return PotholeRecord(pid, 0.0, n, 0.8, 0.2, 0.05, severity, "medium", lat, lon)


def test_linear_interpolation():
    assert track().position_at(5) == pytest.approx((36.0005, 10.0))


def test_positions_clamp_before_start_and_after_end():
    g = track()
    assert g.position_at(-3) == (36.0, 10.0)
    assert g.position_at(99) == (36.001, 10.0)


def test_load_csv_sorts_by_time():
    g = load_gps(DATA / "track.csv")
    assert list(g.times_s) == [0.0, 1.0, 2.0] and g.lats[0] == 36.8065 and not g.simulated


def test_load_gpx_times_relative_to_first_point():
    g = load_gps(DATA / "track.gpx")
    assert list(g.times_s) == [0.0, 1.0, 3.0]


def test_unknown_extension_raises():
    with pytest.raises(ValueError):
        load_gps(DATA / "track.txt")


def test_simulated_route_speed_and_flag():
    g = simulate_route(60)
    assert haversine_m(*g.position_at(0), *g.position_at(60)) == pytest.approx(500, rel=0.02)
    assert g.simulated


def test_haversine_known_distance():
    # 0.001 deg latitude ≈ 111.2 m
    assert haversine_m(36.0, 10.0, 36.001, 10.0) == pytest.approx(111.2, rel=0.01)


def test_merge_duplicates_keeps_most_severe():
    a = rec(1, 36.80650, 10.18150, 40)
    b = rec(2, 36.80652, 10.18152, 70)  # ~3 m from a
    c = rec(3, 36.80700, 10.18150, 20)  # ~55 m away
    out = merge_duplicates([a, b, c], radius_m=8.0)
    assert len(out) == 2
    kept = max(out, key=lambda r: r.severity)
    assert kept.severity == 70 and kept.n_frames == 6
    assert [r.pothole_id for r in out] == [1, 2]


def test_merge_ignores_records_without_position():
    out = merge_duplicates([rec(1, None, None, 50), rec(2, None, None, 60)])
    assert len(out) == 2


def seen(pid, severity, first, last):
    r = rec(pid, 36.80650, 10.18150, severity)  # same spot: positions come from first_seen
    r.first_seen_s, r.last_seen_s = first, last
    return r


def test_potholes_visible_at_the_same_time_are_never_merged():
    # two potholes in the same frames get the same GPS fix, but they are physically different
    out = merge_duplicates([seen(1, 40, 0.0, 2.0), seen(2, 70, 1.0, 3.0)])
    assert len(out) == 2


def test_same_spot_seen_again_later_is_merged():
    # tracker lost the pothole and found it again: non-overlapping time intervals
    out = merge_duplicates([seen(1, 70, 0.0, 1.0), seen(2, 40, 1.5, 2.5)])
    assert len(out) == 1
    assert out[0].first_seen_s == 0.0 and out[0].last_seen_s == 2.5
