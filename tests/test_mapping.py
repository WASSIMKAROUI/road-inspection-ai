from road_inspection.mapping import build_map
from road_inspection.tracking import PotholeRecord


def rec(pid, level, severity, lat, lon):
    return PotholeRecord(pid, 1.0, 5, 0.8, 0.3, 0.05, severity, level, lat, lon)


def test_empty_map_is_centered_on_tunis():
    m = build_map([])
    assert m.location == [36.8065, 10.1815]


def test_markers_show_levels():
    html = build_map([rec(1, "critical", 80, 36.80, 10.18), rec(2, "low", 10, 36.81, 10.19)])._repr_html_()
    assert "critical" in html and "low" in html


def test_records_without_position_are_skipped():
    m = build_map([rec(1, "medium", 50, None, None)])
    assert m.location == [36.8065, 10.1815]


def test_route_is_drawn():
    html = build_map([], route=[(36.80, 10.18), (36.81, 10.19)])._repr_html_()
    assert "polyline" in html.lower() or "PolyLine" in html
