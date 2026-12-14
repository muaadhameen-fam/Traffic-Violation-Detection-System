"""Configuration dataclasses, enums, simulated signal schedule, and calibration loaders."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DEFAULT_CALIBRATIONS_PATH = PROJECT_ROOT / "drive_ref" / "stop_line_calibrations.json"


class SignalState(str, Enum):
    RED = "RED"
    YELLOW = "YELLOW"
    GREEN = "GREEN"
    UNKNOWN = "UNKNOWN"


class DirectionMode(str, Enum):
    RIGHT_TO_LEFT = "right_to_left"
    LEFT_TO_RIGHT = "left_to_right"
    TOP_TO_BOTTOM = "top_to_bottom"
    BOTTOM_TO_TOP = "bottom_to_top"
    ANY = "any"


VEHICLE_CLASS_LABELS: Dict[str, str] = {
    "C": "Car",
    "MB": "Motorbike",
    "MC": "Motorcycle",
    "TW": "Three-Wheeler",
    "LGV": "Light Goods Vehicle",
    "MGV": "Medium Goods Vehicle",
    "HGV": "Heavy Goods Vehicle",
    "HGVM": "Heavy Goods Multi-Axle",
    "LB": "Large Bus",
    "TR": "Truck / Tractor",
    "V": "Van",
    "Vehicles": "Vehicle",
    "vehicle": "Vehicle",
}


@dataclass
class SimulatedSignalSchedule:
    """Millisecond-accurate repeating traffic light cycle (RED -> GREEN -> YELLOW)."""

    red_ms: int = 3500
    green_ms: int = 3500
    yellow_ms: int = 1500
    start_phase: SignalState = SignalState.RED

    def _ordered_phases(self) -> List[Tuple[SignalState, int]]:
        base = [
            (SignalState.RED, max(100, int(self.red_ms))),
            (SignalState.GREEN, max(100, int(self.green_ms))),
            (SignalState.YELLOW, max(100, int(self.yellow_ms))),
        ]
        if self.start_phase == SignalState.GREEN:
            return [base[1], base[2], base[0]]
        if self.start_phase == SignalState.YELLOW:
            return [base[2], base[0], base[1]]
        return base

    @property
    def cycle_ms(self) -> int:
        return sum(d for _, d in self._ordered_phases())

    def state_at_ms(self, timestamp_ms: float) -> Tuple[SignalState, float, float, int]:
        """Return (state, remaining_ms, elapsed_in_phase_ms, phase_duration_ms) at timestamp_ms."""
        phases = self._ordered_phases()
        total = sum(d for _, d in phases)
        pos = float(timestamp_ms) % total
        acc = 0.0
        for st, dur in phases:
            if pos < acc + dur:
                elapsed = pos - acc
                remaining = (acc + dur) - pos
                return st, remaining, elapsed, dur
            acc += dur
        st, dur = phases[-1]
        return st, 0.0, float(dur), dur

    def to_dict(self) -> dict:
        return {
            "red_ms": self.red_ms,
            "green_ms": self.green_ms,
            "yellow_ms": self.yellow_ms,
            "start_phase": self.start_phase.value,
            "cycle_ms": self.cycle_ms,
        }


@dataclass
class StopLineConfig:
    """Stopline endpoints in pixel coordinates and expected approach direction."""

    p1: Tuple[float, float]
    p2: Tuple[float, float]
    direction: DirectionMode = DirectionMode.RIGHT_TO_LEFT
    source: str = "manual"
    segment_margin: float = 0.08  # allows slight overhang near line endpoints

    def to_dict(self) -> dict:
        return {
            "stop_line": [[self.p1[0], self.p1[1]], [self.p2[0], self.p2[1]]],
            "direction": self.direction.value,
            "source": self.source,
            "segment_margin": self.segment_margin,
        }


@dataclass
class PipelineConfig:
    """Runtime parameters for the traffic violation detection pipeline."""

    vehicle_model_path: Path = MODELS_DIR / "yolo11n_three_wheeler_improved.pt"
    traffic_light_model_path: Path = MODELS_DIR / "red_light_detector.pt"
    calibrations_path: Path = DEFAULT_CALIBRATIONS_PATH

    vehicle_conf: float = 0.30
    vehicle_iou: float = 0.45
    tl_conf: float = 0.25
    stop_line_conf: float = 0.25
    imgsz: int = 640
    tracker: str = "bytetrack.yaml"

    # Signal handling: None = auto-detect; "RED" / "YELLOW" / "GREEN" = fixed override;
    # "CYCLE" = simulated red/green/yellow cycle using signal_schedule.
    signal_override: Optional[str] = None
    signal_schedule: SimulatedSignalSchedule = field(default_factory=SimulatedSignalSchedule)
    signal_smoothing_window: int = 5

    # Stopline & crossing behavior
    stop_line: Optional[StopLineConfig] = None
    auto_detect_stop_line: bool = True
    anchor_mode: str = "bottom_center"  # "bottom_center" | "center"
    min_track_frames: int = 2
    cooldown_frames: int = 15
    violate_on_yellow: bool = False

    # Processing & output options
    frame_stride: int = 1
    max_frames: Optional[int] = None
    save_annotated_video: bool = True
    save_evidence_images: bool = True
    output_dir: Path = field(default_factory=lambda: OUTPUTS_DIR / "latest")


def load_calibrations(path: Path = DEFAULT_CALIBRATIONS_PATH) -> Dict[str, StopLineConfig]:
    """Load per-video stopline calibrations from JSON."""
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    result: Dict[str, StopLineConfig] = {}
    for video_name, entry in raw.items():
        pts = entry.get("stop_line", [])
        if len(pts) != 2:
            continue
        direction_raw = entry.get("direction", "right_to_left")
        try:
            direction = DirectionMode(direction_raw)
        except ValueError:
            direction = DirectionMode.ANY
        result[video_name] = StopLineConfig(
            p1=(float(pts[0][0]), float(pts[0][1])),
            p2=(float(pts[1][0]), float(pts[1][1])),
            direction=direction,
            source="calibrated_json",
        )
    return result


def get_calibration_for_video(
    video_path: Path | str,
    calibrations_path: Path = DEFAULT_CALIBRATIONS_PATH,
) -> Optional[StopLineConfig]:
    """Lookup stopline calibration matching a video filename (exact or case-insensitive)."""
    calibrations = load_calibrations(calibrations_path)
    name = Path(video_path).name
    if name in calibrations:
        return calibrations[name]
    lower_map = {k.lower(): v for k, v in calibrations.items()}
    return lower_map.get(name.lower())
