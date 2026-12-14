"""Hybrid traffic light state recognition and stopline auto-detection."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from .config import DirectionMode, SignalState, SimulatedSignalSchedule, StopLineConfig


@dataclass
class TrafficLightDetection:
    bbox: Tuple[float, float, float, float]
    yolo_label: str
    yolo_conf: float
    predicted_state: SignalState
    hybrid_conf: float
    zone_brightness: Tuple[float, float, float]  # top/mid/bot (or left/mid/right)


@dataclass
class SignalAnalysisResult:
    state: SignalState
    confidence: float
    source: str
    detections: List[TrafficLightDetection] = field(default_factory=list)
    stop_line_boxes: List[Tuple[float, float, float, float, float]] = field(default_factory=list)
    phase_remaining_ms: Optional[float] = None
    phase_duration_ms: Optional[int] = None


def classify_traffic_light_crop(crop_bgr: np.ndarray) -> Tuple[SignalState, float, Tuple[float, float, float]]:
    """Classify traffic light state using spatial bulb position + HSV color cues.

    Inspired by position-based evaluation where spatial bulb brightness (top=RED,
    middle=YELLOW, bottom=GREEN) resolved color-only yellow/red/green ambiguities.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return SignalState.UNKNOWN, 0.0, (0.0, 0.0, 0.0)

    h, w = crop_bgr.shape[:2]
    if h < 6 or w < 6:
        return SignalState.UNKNOWN, 0.0, (0.0, 0.0, 0.0)

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    # Trim 15% outer housing border to focus on the lens centers
    x_pad = max(1, int(w * 0.15))
    y_pad = max(1, int(h * 0.06))
    roi_bgr = crop_bgr[y_pad : h - y_pad, x_pad : w - x_pad]
    roi_hsv = hsv[y_pad : h - y_pad, x_pad : w - x_pad]
    if roi_bgr.size == 0:
        roi_bgr = crop_bgr
        roi_hsv = hsv

    rh, rw = roi_bgr.shape[:2]
    horizontal = rw > rh * 1.25

    zones_hsv: List[np.ndarray] = []
    zones_bgr: List[np.ndarray] = []
    if horizontal:
        t1, t2 = max(1, rw // 3), max(2, (2 * rw) // 3)
        for a, b in ((0, t1), (t1, t2), (t2, rw)):
            zones_hsv.append(roi_hsv[:, a:b])
            zones_bgr.append(roi_bgr[:, a:b])
    else:
        t1, t2 = max(1, rh // 3), max(2, (2 * rh) // 3)
        for a, b in ((0, t1), (t1, t2), (t2, rh)):
            zones_hsv.append(roi_hsv[a:b, :])
            zones_bgr.append(roi_bgr[a:b, :])

    # Brightness per zone (top/mid/bot) using top-40% brightest pixels in V channel
    brightness_vals: List[float] = []
    for z_hsv in zones_hsv:
        v = z_hsv[:, :, 2].astype(np.float32)
        if v.size == 0:
            brightness_vals.append(0.0)
            continue
        thresh = np.percentile(v, 60)
        bright_mean = float(v[v >= thresh].mean())
        mean_v = float(v.mean())
        brightness_vals.append(0.55 * mean_v + 0.45 * bright_mean)

    # HSV color support per expected zone: zone 0=RED, 1=YELLOW, 2=GREEN
    def _color_ratio(z_hsv: np.ndarray, mode: str) -> float:
        h_ch = z_hsv[:, :, 0]
        s_ch = z_hsv[:, :, 1]
        v_ch = z_hsv[:, :, 2]
        lit = (s_ch >= 45) & (v_ch >= 65)
        if mode == "RED":
            mask = lit & ((h_ch <= 16) | (h_ch >= 160))
        elif mode == "YELLOW":
            mask = lit & (h_ch >= 14) & (h_ch <= 38)
        else:
            mask = lit & (h_ch >= 39) & (h_ch <= 102)
        return float(mask.mean())

    color_scores = [
        _color_ratio(zones_hsv[0], "RED"),
        _color_ratio(zones_hsv[1], "YELLOW"),
        _color_ratio(zones_hsv[2], "GREEN"),
    ]

    b_arr = np.array(brightness_vals, dtype=np.float32)
    b_max = float(b_arr.max())
    if b_max < 25.0:
        return SignalState.UNKNOWN, 0.0, (brightness_vals[0], brightness_vals[1], brightness_vals[2])

    b_norm = b_arr / (b_arr.sum() + 1e-6)
    # Combine position-based normalized brightness (70%) + zone-matched HSV ratio (30%)
    combined = 0.70 * b_norm + 0.30 * np.array(color_scores, dtype=np.float32)

    idx = int(np.argmax(combined))
    sorted_scores = np.sort(combined)
    margin = float(sorted_scores[-1] - sorted_scores[-2])
    conf = min(0.99, max(0.35, 0.50 + margin * 1.8))

    states = (SignalState.RED, SignalState.YELLOW, SignalState.GREEN)
    return states[idx], conf, (
        round(brightness_vals[0], 2),
        round(brightness_vals[1], 2),
        round(brightness_vals[2], 2),
    )


def fit_stop_line_from_box(
    frame_bgr: np.ndarray,
    box: Tuple[float, float, float, float],
    default_direction: DirectionMode = DirectionMode.RIGHT_TO_LEFT,
) -> StopLineConfig:
    """Extract stopline endpoints inside a detected stop_line bounding box."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)

    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size > 0:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        # Focus on bright white paint pixels inside the detected stopline box
        thresh_val = max(140, int(np.percentile(gray, 82)))
        ys, xs = np.where(gray >= thresh_val)
        if len(xs) >= 20:
            pts = np.column_stack([xs + x1, ys + y1]).astype(np.float32)
            vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
            # Clip fitted infinite line to box extent
            if abs(vy) >= abs(vx):
                t_top = (y1 - y0) / (vy + 1e-6)
                t_bot = (y2 - y0) / (vy + 1e-6)
                p1 = (float(np.clip(x0 + t_top * vx, x1, x2)), float(y1))
                p2 = (float(np.clip(x0 + t_bot * vx, x1, x2)), float(y2))
            else:
                t_left = (x1 - x0) / (vx + 1e-6)
                t_right = (x2 - x0) / (vx + 1e-6)
                p1 = (float(x1), float(np.clip(y0 + t_left * vy, y1, y2)))
                p2 = (float(x2), float(np.clip(y0 + t_right * vy, y1, y2)))
            return StopLineConfig(p1=p1, p2=p2, direction=default_direction, source="auto_model")

    # Fallback: centerline along box major axis
    if bh >= bw:
        cx = 0.5 * (x1 + x2)
        return StopLineConfig(p1=(cx, float(y1)), p2=(cx, float(y2)), direction=default_direction, source="auto_model")
    cy = 0.5 * (y1 + y2)
    return StopLineConfig(p1=(float(x1), cy), p2=(float(x2), cy), direction=default_direction, source="auto_model")


class HybridSignalDetector:
    """Combines YOLO11 red_light_detector with spatial-HSV position classification & temporal smoothing."""

    STATE_MAP: Dict[str, SignalState] = {
        "red_light": SignalState.RED,
        "yellow_light": SignalState.YELLOW,
        "green_light": SignalState.GREEN,
    }

    def __init__(
        self,
        model_path: Optional[Path] = None,
        tl_conf: float = 0.25,
        stop_line_conf: float = 0.25,
        imgsz: int = 640,
        smoothing_window: int = 5,
    ) -> None:
        self.model = YOLO(str(model_path)) if model_path and Path(model_path).exists() else None
        self.tl_conf = tl_conf
        self.stop_line_conf = stop_line_conf
        self.imgsz = imgsz
        self.history: Deque[SignalState] = deque(maxlen=max(1, smoothing_window))

    def reset(self) -> None:
        self.history.clear()

    def analyze_frame(
        self,
        frame_bgr: np.ndarray,
        override: Optional[str] = None,
        timestamp_sec: float = 0.0,
        timestamp_ms: Optional[float] = None,
        schedule: Optional[SimulatedSignalSchedule] = None,
    ) -> SignalAnalysisResult:
        """Detect traffic lights, stop lines, and fused signal state in a frame."""
        t_ms = float(timestamp_ms) if timestamp_ms is not None else float(timestamp_sec) * 1000.0
        if override:
            ov = override.strip().upper()
            if ov == "CYCLE":
                sched = schedule or SimulatedSignalSchedule()
                st, rem_ms, _, dur_ms = sched.state_at_ms(t_ms)
                return SignalAnalysisResult(
                    state=st,
                    confidence=1.0,
                    source="simulated_cycle",
                    phase_remaining_ms=round(rem_ms, 2),
                    phase_duration_ms=dur_ms,
                )
            if ov in ("RED", "YELLOW", "GREEN"):
                return SignalAnalysisResult(state=SignalState(ov), confidence=1.0, source="manual_override")

        if self.model is None:
            return SignalAnalysisResult(state=SignalState.UNKNOWN, confidence=0.0, source="no_model")

        res = self.model.predict(
            frame_bgr,
            conf=min(self.tl_conf, self.stop_line_conf),
            imgsz=self.imgsz,
            verbose=False,
        )[0]

        h, w = frame_bgr.shape[:2]
        detections: List[TrafficLightDetection] = []
        stop_line_boxes: List[Tuple[float, float, float, float, float]] = []
        state_votes: Dict[SignalState, float] = {
            SignalState.RED: 0.0,
            SignalState.YELLOW: 0.0,
            SignalState.GREEN: 0.0,
        }

        names = self.model.names
        if res.boxes is not None:
            for box in res.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                label = names.get(cls_id, str(cls_id))
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]

                if label == "stop_line" and conf >= self.stop_line_conf:
                    stop_line_boxes.append((x1, y1, x2, y2, conf))
                    continue

                if label not in ("red_light", "yellow_light", "green_light", "traffic_light"):
                    continue
                if conf < self.tl_conf:
                    continue

                ix1, iy1 = max(0, int(x1)), max(0, int(y1))
                ix2, iy2 = min(w, int(x2)), min(h, int(y2))
                crop = frame_bgr[iy1:iy2, ix1:ix2]
                pos_state, pos_conf, zone_b = classify_traffic_light_crop(crop)

                yolo_state = self.STATE_MAP.get(label, SignalState.UNKNOWN)
                if yolo_state != SignalState.UNKNOWN and pos_state != SignalState.UNKNOWN:
                    # Fuse YOLO semantic detection and position-based analyzer
                    if yolo_state == pos_state:
                        fused_state = yolo_state
                        fused_conf = min(0.99, 0.5 * conf + 0.5 * pos_conf + 0.1)
                    else:
                        # Prefer higher-confidence signal; position classifier gets slight bonus on full housings
                        fused_state = yolo_state if conf >= pos_conf else pos_state
                        fused_conf = max(conf, pos_conf) * 0.85
                elif yolo_state != SignalState.UNKNOWN:
                    fused_state = yolo_state
                    fused_conf = conf
                else:
                    fused_state = pos_state
                    fused_conf = pos_conf

                detections.append(
                    TrafficLightDetection(
                        bbox=(x1, y1, x2, y2),
                        yolo_label=label,
                        yolo_conf=conf,
                        predicted_state=fused_state,
                        hybrid_conf=fused_conf,
                        zone_brightness=zone_b,
                    )
                )

                if fused_state in state_votes:
                    area_bonus = min(1.5, max(0.8, ((x2 - x1) * (y2 - y1)) ** 0.25 / 12.0))
                    state_votes[fused_state] += fused_conf * area_bonus

        raw_state = SignalState.UNKNOWN
        raw_conf = 0.0
        if any(v > 0 for v in state_votes.values()):
            raw_state = max(state_votes, key=lambda s: state_votes[s])
            total_vote = sum(state_votes.values())
            raw_conf = min(0.99, state_votes[raw_state] / (total_vote + 1e-6))

        if raw_state != SignalState.UNKNOWN:
            self.history.append(raw_state)

        if self.history:
            counts = Counter(self.history)
            smoothed_state = counts.most_common(1)[0][0]
            source = "hybrid_yolo_position"
        else:
            smoothed_state = raw_state
            source = "no_traffic_light_detected"

        return SignalAnalysisResult(
            state=smoothed_state,
            confidence=round(raw_conf, 3),
            source=source,
            detections=detections,
            stop_line_boxes=stop_line_boxes,
        )
