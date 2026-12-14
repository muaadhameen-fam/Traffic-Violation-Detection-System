"""Unit and integration tests for Traffic Light & Stopline Violation Detection System."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.app import app
from src.config import (
    DATA_DIR,
    DEFAULT_CALIBRATIONS_PATH,
    DirectionMode,
    MODELS_DIR,
    PipelineConfig,
    SignalState,
    SimulatedSignalSchedule,
    StopLineConfig,
    get_calibration_for_video,
)
from src.geometry import StopLineGeometry, get_bbox_anchor
from src.signal_detector import classify_traffic_light_crop
from src.violation_engine import ViolationDetectionEngine


def _make_signal_crop(active_zone: str, horizontal: bool = False) -> np.ndarray:
    """Create a synthetic BGR traffic light housing crop with one active lit bulb."""
    h, w = (60, 180) if horizontal else (180, 60)
    img = np.full((h, w, 3), 25, dtype=np.uint8)
    # BGR colors for red, yellow, green
    if active_zone == "RED":
        center = (30, 30)
        color = (30, 35, 245)
    elif active_zone == "YELLOW":
        center = (90, 30) if horizontal else (30, 90)
        color = (20, 215, 245)
    else:
        center = (150, 30) if horizontal else (30, 150)
        color = (80, 235, 45)
    cv2.circle(img, center, 16, color, -1)
    return img


def test_diagonal_stopline_right_to_left() -> None:
    cfg = StopLineConfig(
        p1=(1080.0, 1800.0),
        p2=(850.0, 3800.0),
        direction=DirectionMode.RIGHT_TO_LEFT,
    )
    geom = StopLineGeometry(cfg)

    # Crossing right -> left inside segment y range (y ~ 2600)
    chk = geom.check_crossing((1100.0, 2600.0), (850.0, 2600.0))
    assert chk.crossed is True
    assert chk.crossing_point is not None

    # Reverse movement left -> right must NOT trigger
    rev = geom.check_crossing((850.0, 2600.0), (1100.0, 2600.0))
    assert rev.crossed is False

    # Movement far outside segment y range (y = 200) must NOT trigger
    out = geom.check_crossing((1300.0, 200.0), (900.0, 200.0))
    assert out.crossed is False


def test_stopline_directions_top_bottom_and_any() -> None:
    horiz = StopLineConfig(p1=(100.0, 400.0), p2=(900.0, 400.0), direction=DirectionMode.TOP_TO_BOTTOM)
    g = StopLineGeometry(horiz)
    assert g.check_crossing((500.0, 380.0), (500.0, 420.0)).crossed is True
    assert g.check_crossing((500.0, 420.0), (500.0, 380.0)).crossed is False

    any_cfg = StopLineConfig(p1=(100.0, 400.0), p2=(900.0, 400.0), direction=DirectionMode.ANY)
    g_any = StopLineGeometry(any_cfg)
    assert g_any.check_crossing((500.0, 420.0), (500.0, 380.0)).crossed is True


def test_bbox_anchor() -> None:
    assert get_bbox_anchor((10, 20, 50, 100), "bottom_center") == (30.0, 100.0)
    assert get_bbox_anchor((10, 20, 50, 100), "center") == (30.0, 60.0)


@pytest.mark.parametrize("zone", ["RED", "YELLOW", "GREEN"])
def test_hybrid_signal_crop_vertical_and_horizontal(zone: str) -> None:
    v_state, v_conf, _ = classify_traffic_light_crop(_make_signal_crop(zone, horizontal=False))
    h_state, h_conf, _ = classify_traffic_light_crop(_make_signal_crop(zone, horizontal=True))
    assert v_state == SignalState(zone)
    assert h_state == SignalState(zone)
    assert v_conf > 0.5
    assert h_conf > 0.5


def test_dark_signal_crop_returns_unknown() -> None:
    dark = np.zeros((120, 40, 3), dtype=np.uint8)
    state, conf, _ = classify_traffic_light_crop(dark)
    assert state == SignalState.UNKNOWN
    assert conf == 0.0


def test_calibration_lookup() -> None:
    cal = get_calibration_for_video("IMG_0795.MOV", DEFAULT_CALIBRATIONS_PATH)
    assert cal is not None
    assert cal.direction == DirectionMode.RIGHT_TO_LEFT
    assert cal.p1 == (1080.0, 1800.0)
    assert cal.p2 == (850.0, 3800.0)


def test_process_image_on_dataset_sample(tmp_path: Path) -> None:
    sample_dir = DATA_DIR / "datasets" / "red_light_violation" / "test" / "images"
    images = sorted(sample_dir.glob("*.jpg"))
    assert images, "Expected test images in red_light_violation dataset"

    cfg = PipelineConfig(
        vehicle_model_path=MODELS_DIR / "yolo11n_three_wheeler_improved.pt",
        traffic_light_model_path=MODELS_DIR / "red_light_detector.pt",
    )
    engine = ViolationDetectionEngine(cfg)
    result = engine.process_image(images[0], out_dir=tmp_path)
    assert "signal_state" in result
    assert "vehicles" in result
    assert Path(result["annotated_image"]).exists()


def test_api_endpoints() -> None:
    client = TestClient(app)
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Traffic Light" in r_home.text

    r_assets = client.get("/api/assets")
    assert r_assets.status_code == 200
    data = r_assets.json()
    assert "red_light_detector.pt" in data["models"]
    assert any(v["name"] == "IMG_0795.MOV" for v in data["videos"])

    r_frame = client.get("/api/videos/IMG_0795.MOV/frame")
    assert r_frame.status_code == 200
    assert r_frame.headers["content-type"].startswith("image/jpeg")


def test_subframe_millisecond_interpolation_and_schedule() -> None:
    cfg = StopLineConfig(p1=(500.0, 0.0), p2=(500.0, 1000.0), direction=DirectionMode.RIGHT_TO_LEFT)
    geom = StopLineGeometry(cfg)
    # Crosses 25% of the way from x=510 to x=470 -> d0=-10, d1=+30 -> alpha=0.25
    chk = geom.check_crossing((510.0, 500.0), (470.0, 500.0))
    assert chk.crossed is True
    assert chk.subframe_alpha == pytest.approx(0.25, abs=1e-6)
    cross_ms = 1000.0 + chk.subframe_alpha * (1040.0 - 1000.0)
    assert cross_ms == pytest.approx(1010.0, abs=1e-6)

    sched = SimulatedSignalSchedule(red_ms=3200, green_ms=3500, yellow_ms=1500, start_phase=SignalState.RED)
    assert sched.state_at_ms(3199.0)[0] == SignalState.RED
    assert sched.state_at_ms(3200.0)[0] == SignalState.GREEN
    assert sched.state_at_ms(6699.0)[0] == SignalState.GREEN
    assert sched.state_at_ms(6700.0)[0] == SignalState.YELLOW
    assert sched.state_at_ms(8200.0)[0] == SignalState.RED
