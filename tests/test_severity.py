import pytest

from road_inspection.severity import SeverityConfig, severity_level, severity_score


def test_no_area_no_depth_is_zero():
    assert severity_score(0, 0) == 0


def test_large_deep_pothole_caps_at_100():
    assert severity_score(5.0, 0.5) == 100


def test_half_reference_values_give_50():
    # references: 0.5 m2 area, 0.03 depth anomaly (calibrated on Depth Anything V2 Base, see ledger)
    assert severity_score(0.25, 0.015) == pytest.approx(50)


def test_reference_values_give_100():
    assert severity_score(0.5, 0.03) == pytest.approx(100)


def test_nan_and_negative_inputs_count_as_zero():
    assert severity_score(float("nan"), -1) == 0


def test_levels_thresholds():
    assert [severity_level(s) for s in (10, 35, 64.9, 65)] == ["low", "medium", "medium", "critical"]


def test_custom_weights():
    cfg = SeverityConfig(w_area=1.0, w_depth=0.0)
    assert severity_score(0.5, 0.0, cfg) == 100
