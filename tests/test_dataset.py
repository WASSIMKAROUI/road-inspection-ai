import cv2
import numpy as np

from road_inspection.dataset import CLASS_NAMES, mask_to_yolo_polygons

RED, GREEN = (0, 0, 255), (0, 255, 0)  # BGR


def blank(h=100, w=200):
    return np.zeros((h, w, 3), np.uint8)


def test_class_names():
    assert CLASS_NAMES == {0: "pothole", 1: "crack"}


def test_empty_mask_gives_no_polygons():
    assert mask_to_yolo_polygons(blank()) == []


def test_red_blob_is_pothole_with_normalized_coords():
    m = blank()
    cv2.rectangle(m, (50, 20), (149, 79), RED, -1)
    polys = mask_to_yolo_polygons(m)
    assert len(polys) == 1
    cls, pts = polys[0]
    assert cls == 0
    assert pts.shape[1] == 2 and len(pts) >= 3
    assert pts[:, 0].min() >= 0.24 and pts[:, 0].max() <= 0.76
    assert pts[:, 1].min() >= 0.19 and pts[:, 1].max() <= 0.81


def test_green_and_red_give_two_classes():
    m = blank()
    cv2.circle(m, (40, 50), 20, RED, -1)
    cv2.line(m, (100, 10), (190, 90), GREEN, 4)
    classes = sorted(c for c, _ in mask_to_yolo_polygons(m))
    assert classes == [0, 1]


def test_tiny_specks_are_ignored():
    m = blank()
    m[5, 5] = RED
    m[60:62, 60:62] = GREEN
    assert mask_to_yolo_polygons(m, min_area_px=20) == []


def test_jpeg_like_noise_is_thresholded():
    m = blank()
    cv2.circle(m, (100, 50), 25, (10, 5, 240), -1)  # almost red
    assert [c for c, _ in mask_to_yolo_polygons(m)] == [0]
