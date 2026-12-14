import cv2
import numpy as np
import pytest

from road_inspection.depth import DEFAULT_DEPTH_MODEL, depth_anomaly


def road_plane():
    v, u = np.mgrid[0:200, 0:300]
    return (100 + 0.2 * v + 0.01 * u).astype(np.float32)


def disk():
    m = np.zeros((200, 300), np.uint8)
    cv2.circle(m, (150, 120), 30, 1, -1)
    return m.astype(bool)


def test_flat_road_has_no_anomaly():
    assert depth_anomaly(road_plane(), disk()) < 0.01


def test_hole_gives_positive_anomaly():
    d = road_plane()
    m = disk()
    d[m] -= 15
    assert 0.05 < depth_anomaly(d, m) <= 1.0


def test_bump_is_clipped_to_zero():
    d = road_plane()
    m = disk()
    d[m] += 15
    assert depth_anomaly(d, m) == 0.0


def test_tiny_mask_returns_zero():
    m = np.zeros((200, 300), bool)
    m[5, 5] = True
    assert depth_anomaly(road_plane(), m) == 0.0


def test_full_frame_mask_without_ring_returns_zero():
    assert depth_anomaly(road_plane(), np.ones((200, 300), bool)) == 0.0


def test_nan_in_depth_map_does_not_propagate():
    d = road_plane()
    m = disk()
    d[0, 0] = np.nan
    assert np.isfinite(depth_anomaly(d, m))


@pytest.mark.gpu
def test_estimator_output_matches_frame_size():
    from road_inspection.depth import DepthEstimator

    frame = np.zeros((360, 640, 3), np.uint8)
    assert DepthEstimator().predict(frame).shape == (360, 640)


def test_default_depth_model_is_base():
    # Small showed no pothole depth signal even on close-ups; Base did (ledger, 2026-11-27)
    assert DEFAULT_DEPTH_MODEL == "depth-anything/Depth-Anything-V2-Base-hf"


@pytest.mark.gpu
def test_estimator_runs_in_fp32():
    # fp16 was 3.6x slower than fp32 on the GTX 1650 (no tensor cores)
    import torch

    from road_inspection.depth import DepthEstimator

    assert DepthEstimator().dtype == torch.float32
