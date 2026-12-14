import numpy as np

from road_inspection.geometry import (
    CameraModel,
    ground_to_pixel,
    mask_area_m2,
    pixel_to_ground,
    polygon_area_m2,
)


def test_roundtrip_pixel_ground():
    cam = CameraModel(1280, 720)
    u, v = ground_to_pixel(0.5, 6.0, cam)
    x, z = pixel_to_ground(u, v, cam)
    assert abs(x - 0.5) < 1e-6 and abs(z - 6.0) < 1e-6


def test_point_above_horizon_is_none():
    assert pixel_to_ground(640, 0, CameraModel(1280, 720, pitch_deg=0)) is None


def test_one_square_meter_on_road():
    cam = CameraModel(1280, 720)
    corners = [(-0.5, 5.0), (0.5, 5.0), (0.5, 6.0), (-0.5, 6.0)]
    pts = np.array([ground_to_pixel(x, z, cam) for x, z in corners])
    assert abs(polygon_area_m2(pts, cam) - 1.0) < 1e-3


def test_mask_above_horizon_has_zero_area():
    m = np.zeros((720, 1280), bool)
    m[0:50, 600:700] = True
    assert mask_area_m2(m, CameraModel(1280, 720, pitch_deg=0)) == 0.0


def test_portrait_frame_projects_inside_image():
    cam = CameraModel(720, 1280)
    u, v = ground_to_pixel(0.0, 4.0, cam)
    assert 0 <= u < 720 and 0 <= v < 1280


def test_empty_mask_has_zero_area():
    assert mask_area_m2(np.zeros((10, 10), bool), CameraModel(10, 10)) == 0.0


def test_mask_area_matches_projected_square():
    cam = CameraModel(1280, 720)
    corners = [(-0.5, 5.0), (0.5, 5.0), (0.5, 6.0), (-0.5, 6.0)]
    pts = np.array([ground_to_pixel(x, z, cam) for x, z in corners]).round().astype(np.int32)
    m = np.zeros((720, 1280), np.uint8)
    import cv2

    cv2.fillPoly(m, [pts], 1)
    assert abs(mask_area_m2(m.astype(bool), cam) - 1.0) < 0.05
