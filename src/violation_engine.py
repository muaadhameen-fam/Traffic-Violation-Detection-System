"""Core traffic light, vehicle tracking, and stopline violation detection engine."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import time
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from .config import (
    DirectionMode,
    PipelineConfig,
    SignalState,
    StopLineConfig,
    VEHICLE_CLASS_LABELS,
    get_calibration_for_video,
)
from .geometry import Point, StopLineGeometry, get_bbox_anchor
from .signal_detector import (
    HybridSignalDetector,
    SignalAnalysisResult,
    fit_stop_line_from_box,
)


@dataclass
class TrackState:
    track_id: int
    class_votes: Counter = field(default_factory=Counter)
    points: Deque[Tuple[int, float, float, float]] = field(default_factory=lambda: deque(maxlen=64))
    last_bbox: Optional[Tuple[float, float, float, float]] = None
    last_conf: float = 0.0
    last_crossing_frame: int = -10_000
    is_violator: bool = False

    def best_class(self) -> str:
        if not self.class_votes:
            return "Vehicles"
        return self.class_votes.most_common(1)[0][0]


@dataclass
class CrossingEvent:
    event_id: int
    video: str
    track_id: int
    vehicle_class: str
    vehicle_label: str
    confidence: float
    frame_index: int
    timestamp_seconds: float
    timestamp_ms: float
    timecode: str
    subframe_alpha: float
    prev_frame_ms: float
    curr_frame_ms: float
    signal_state: str
    signal_confidence: float
    signal_source: str
    violation_status: str
    is_violation: bool
    crossing_x: float
    crossing_y: float
    speed_px_per_sec: float
    evidence_image: Optional[str] = None
    crop_image: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


def _format_ms(ms: float) -> str:
    ms_clamped = max(0.0, float(ms))
    total_sec, rem_ms = divmod(ms_clamped, 1000.0)
    mins, secs = divmod(int(total_sec), 60)
    return f"{mins:02d}:{secs:02d}.{int(round(rem_ms)) % 1000:03d}"


class _VideoStreamWriter:
    """Writes browser-compatible H.264 MP4 via imageio-ffmpeg, with OpenCV mp4v fallback."""

    def __init__(self, out_path: Path, fps: float, width: int, height: int, max_dim: int = 1280) -> None:
        self.out_path = out_path
        self._proc: Optional[subprocess.Popen] = None
        self._cv_writer: Optional[cv2.VideoWriter] = None

        try:
            import imageio_ffmpeg

            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            # Ensure even dimensions and cap preview video at max_dim for instant browser playback
            if max(width, height) > max_dim:
                if width >= height:
                    out_w = max_dim - (max_dim % 2)
                    out_h = max(2, int(round(height * (out_w / width))) // 2 * 2)
                else:
                    out_h = max_dim - (max_dim % 2)
                    out_w = max(2, int(round(width * (out_h / height))) // 2 * 2)
            else:
                out_w = width - (width % 2)
                out_h = height - (height % 2)

            self._out_size = (out_w, out_h)
            cmd = [
                ffmpeg_exe,
                "-y",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-pix_fmt", "bgr24",
                "-s", f"{out_w}x{out_h}",
                "-r", f"{fps:.4f}",
                "-i", "-",
                "-an",
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "22",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                str(out_path),
            ]
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
        except Exception:
            self._proc = None

        self._out_size = (width, height)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        candidate = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
        if candidate.isOpened():
            self._cv_writer = candidate
        else:
            candidate.release()

    def write(self, frame_bgr: np.ndarray) -> None:
        target_w, target_h = self._out_size
        if frame_bgr.shape[1] != target_w or frame_bgr.shape[0] != target_h:
            frame_bgr = cv2.resize(frame_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)

        if self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(frame_bgr.tobytes())
        elif self._cv_writer is not None:
            self._cv_writer.write(frame_bgr)

    def release(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
                self._proc.wait(timeout=60)
            except Exception:
                self._proc.kill()
            self._proc = None
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None


def _iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (area_a + area_b - inter + 1e-6)


def _filter_overlapping_generic_boxes(
    detections: List[Tuple[Tuple[float, float, float, float], str, float, Optional[int]]]
) -> List[Tuple[Tuple[float, float, float, float], str, float, Optional[int]]]:
    """Drop generic 'Vehicles' boxes when a specific vehicle class overlaps heavily with them."""
    specific = [d for d in detections if d[1] not in ("Vehicles", "vehicle")]
    kept = list(specific)
    for d in detections:
        if d[1] in ("Vehicles", "vehicle"):
            if not any(_iou(d[0], s[0]) > 0.65 for s in specific):
                kept.append(d)
    return kept


def _signal_bgr(state: SignalState) -> Tuple[int, int, int]:
    if state == SignalState.RED:
        return (48, 48, 255)
    if state == SignalState.YELLOW:
        return (0, 215, 255)
    if state == SignalState.GREEN:
        return (72, 220, 80)
    return (230, 200, 60)


def _create_contact_sheet(image_paths: List[Path], out_path: Path, cols: int = 2) -> Optional[Path]:
    """Build a visual evidence contact sheet from violation snapshot images."""
    if not image_paths:
        return None
    tiles: List[np.ndarray] = []
    target_w = 640
    for p in image_paths[:12]:
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        scale = target_w / max(1, w)
        resized = cv2.resize(img, (target_w, max(1, int(h * scale))))
        tiles.append(resized)
    if not tiles:
        return None

    max_h = max(t.shape[0] for t in tiles)
    padded: List[np.ndarray] = []
    for t in tiles:
        if t.shape[0] < max_h:
            pad = np.zeros((max_h - t.shape[0], target_w, 3), dtype=np.uint8)
            pad[:] = (22, 24, 28)
            t = np.vstack([t, pad])
        padded.append(t)

    rows = math.ceil(len(padded) / cols)
    blank = np.full((max_h, target_w, 3), (22, 24, 28), dtype=np.uint8)
    while len(padded) < rows * cols:
        padded.append(blank)

    row_imgs = [np.hstack(padded[r * cols : (r + 1) * cols]) for r in range(rows)]
    sheet = np.vstack(row_imgs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)
    return out_path


class ViolationDetectionEngine:
    """End-to-end vehicle tracking, traffic light recognition, and stopline violation detector."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.vehicle_model = YOLO(str(config.vehicle_model_path))
        self.signal_detector = HybridSignalDetector(
            model_path=config.traffic_light_model_path,
            tl_conf=config.tl_conf,
            stop_line_conf=config.stop_line_conf,
            imgsz=config.imgsz,
            smoothing_window=config.signal_smoothing_window,
        )

    def _resolve_stop_line(
        self,
        video_path: Path,
        first_frame: np.ndarray,
        first_signal: SignalAnalysisResult,
    ) -> StopLineConfig:
        if self.config.stop_line is not None:
            return self.config.stop_line

        calibrated = get_calibration_for_video(video_path, self.config.calibrations_path)
        if calibrated is not None:
            return calibrated

        if self.config.auto_detect_stop_line and first_signal.stop_line_boxes:
            best_box = max(first_signal.stop_line_boxes, key=lambda b: b[4])
            return fit_stop_line_from_box(first_frame, best_box[:4], DirectionMode.ANY)

        h, w = first_frame.shape[:2]
        y_line = float(int(h * 0.65))
        return StopLineConfig(
            p1=(float(int(w * 0.1)), y_line),
            p2=(float(int(w * 0.9)), y_line),
            direction=DirectionMode.TOP_TO_BOTTOM,
            source="fallback_horizontal",
        )

    def _draw_simulated_traffic_light(
        self,
        vis: np.ndarray,
        signal_res: SignalAnalysisResult,
        banner_h: int,
        last_violation_ms: Optional[float],
        current_ms: float,
    ) -> None:
        """Draw a crisp 3-lamp simulated traffic light HUD widget on the top-right."""
        h, w = vis.shape[:2]
        unit = max(14, int(round(min(w, h) * 0.022)))
        box_w = int(unit * 3.0)
        box_h = int(unit * 7.8)
        margin = max(18, int(w * 0.015))
        x1 = w - box_w - margin
        y1 = banner_h + margin
        x2 = x1 + box_w
        y2 = y1 + box_h

        # Housing backdrop
        cv2.rectangle(vis, (x1 - 4, y1 - 4), (x2 + 4, y2 + int(unit * 1.9)), (22, 26, 34), -1)
        cv2.rectangle(vis, (x1 - 4, y1 - 4), (x2 + 4, y2 + int(unit * 1.9)), (90, 100, 118), 2)

        cx = (x1 + x2) // 2
        radius = int(unit * 0.92)
        lamps = [
            (SignalState.RED, y1 + int(unit * 1.45), (42, 42, 255), (25, 25, 70)),
            (SignalState.YELLOW, y1 + int(unit * 3.90), (0, 215, 255), (15, 58, 72)),
            (SignalState.GREEN, y1 + int(unit * 6.35), (68, 232, 82), (20, 68, 25)),
        ]
        for lamp_state, cy, on_col, off_col in lamps:
            active = signal_res.state == lamp_state
            if active:
                # Subtle outer glow ring
                cv2.circle(vis, (cx, cy), radius + max(3, unit // 5), on_col, 2)
                cv2.circle(vis, (cx, cy), radius, on_col, -1)
                cv2.circle(vis, (cx - radius // 4, cy - radius // 4), max(2, radius // 4), (240, 248, 255), -1)
            else:
                cv2.circle(vis, (cx, cy), radius, off_col, -1)
                cv2.circle(vis, (cx, cy), radius, (50, 56, 66), 1)

        # Countdown or state label under housing
        if signal_res.phase_remaining_ms is not None:
            caption = f"{signal_res.phase_remaining_ms / 1000.0:.2f}s"
        else:
            caption = signal_res.state.value[:5]
        cap_scale = max(0.45, unit / 34.0)
        (tw, _), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, cap_scale, 2)
        cv2.putText(
            vis,
            caption,
            (cx - tw // 2, y2 + int(unit * 1.35)),
            cv2.FONT_HERSHEY_SIMPLEX,
            cap_scale,
            _signal_bgr(signal_res.state),
            2,
        )

        # Flash alert banner if a violation occurred within the last 550ms (and light isn't GREEN)
        if (
            last_violation_ms is not None
            and signal_res.state != SignalState.GREEN
            and 0.0 <= (current_ms - last_violation_ms) <= 550.0
        ):
            alert_text = f"RED LIGHT VIOLATION! @ {_format_ms(last_violation_ms)}"
            a_scale = max(0.65, min(1.5, min(w, h) / 1050.0))
            (aw, ah), _ = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, a_scale, 2)
            ax1 = max(margin, (w - aw) // 2 - 16)
            ay1 = banner_h + margin
            cv2.rectangle(vis, (ax1, ay1), (ax1 + aw + 32, ay1 + ah + 22), (30, 28, 225), -1)
            cv2.rectangle(vis, (ax1, ay1), (ax1 + aw + 32, ay1 + ah + 22), (255, 255, 255), 2)
            cv2.putText(
                vis,
                alert_text,
                (ax1 + 16, ay1 + ah + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                a_scale,
                (255, 255, 255),
                2,
            )

    def _annotate_frame(
        self,
        frame: np.ndarray,
        stop_geom: StopLineGeometry,
        signal_res: SignalAnalysisResult,
        tracks: Dict[int, TrackState],
        active_ids: List[int],
        frame_idx: int,
        timestamp_ms: float,
        total_crossings: int,
        total_violations: int,
        last_violation_ms: Optional[float] = None,
    ) -> np.ndarray:
        vis = frame.copy()
        h, w = vis.shape[:2]
        scale_thick = max(2, int(round(min(w, h) / 400.0)))
        font_scale = max(0.65, min(2.2, min(w, h) / 900.0))

        # 1. Draw stopline + normal violation direction indicator
        sig_color = _signal_bgr(signal_res.state)
        p1 = (int(round(stop_geom.p1[0])), int(round(stop_geom.p1[1])))
        p2 = (int(round(stop_geom.p2[0])), int(round(stop_geom.p2[1])))
        cv2.line(vis, p1, p2, sig_color, scale_thick + 2)

        mid_x = int(round(0.5 * (p1[0] + p2[0])))
        mid_y = int(round(0.5 * (p1[1] + p2[1])))
        arrow_len = max(45, int(min(w, h) * 0.06))
        arrow_end = (
            int(round(mid_x + stop_geom.normal[0] * arrow_len)),
            int(round(mid_y + stop_geom.normal[1] * arrow_len)),
        )
        cv2.arrowedLine(vis, (mid_x, mid_y), arrow_end, sig_color, scale_thick, tipLength=0.35)

        # 2. Draw traffic light detections
        for tl in signal_res.detections:
            tx1, ty1, tx2, ty2 = [int(round(v)) for v in tl.bbox]
            tl_col = _signal_bgr(tl.predicted_state)
            cv2.rectangle(vis, (tx1, ty1), (tx2, ty2), tl_col, scale_thick)
            tag = f"TL:{tl.predicted_state.value} {tl.hybrid_conf:.2f}"
            cv2.putText(
                vis,
                tag,
                (tx1, max(24, ty1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale * 0.85,
                tl_col,
                max(2, scale_thick - 1),
            )

        # 3. Draw active tracked vehicles and trajectories
        for tid in active_ids:
            tr = tracks[tid]
            if tr.last_bbox is None:
                continue
            bx1, by1, bx2, by2 = [int(round(v)) for v in tr.last_bbox]
            cls_code = tr.best_class()
            box_color = (36, 36, 255) if tr.is_violator else (60, 220, 100)
            cv2.rectangle(vis, (bx1, by1), (bx2, by2), box_color, scale_thick)

            if len(tr.points) >= 2:
                pts = np.array([(int(round(p[2])), int(round(p[3]))) for p in tr.points], dtype=np.int32)
                cv2.polylines(vis, [pts], False, box_color, max(2, scale_thick - 1))

            prefix = "VIOLATION " if tr.is_violator else ""
            label = f"{prefix}#{tid} {cls_code} ({tr.last_conf:.2f})"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, 2)
            ly = max(th + 8, by1 - 6)
            cv2.rectangle(vis, (bx1, ly - th - 8), (bx1 + tw + 10, ly + 4), box_color, -1)
            cv2.putText(
                vis,
                label,
                (bx1 + 5, ly - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale * 0.8,
                (255, 255, 255),
                2,
            )

        # 4. Top HUD banner
        banner_h = max(64, int(h * 0.045))
        overlay = vis.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (18, 20, 26), -1)
        vis = cv2.addWeighted(overlay, 0.78, vis, 0.22, 0)

        hud_text = (
            f"SIGNAL: {signal_res.state.value} ({signal_res.source})  |  "
            f"T: {_format_ms(timestamp_ms)} ({timestamp_ms:.0f} ms, F{frame_idx})  |  "
            f"Crossings: {total_crossings}  |  Violations: {total_violations}"
        )
        hud_thick = max(2, scale_thick - 1)
        hud_scale = font_scale * 0.78
        (hud_w, _), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, hud_scale, hud_thick)
        if hud_w > (w - 44):
            hud_scale *= (w - 44) / hud_w
        cv2.putText(
            vis,
            hud_text,
            (22, int(banner_h * 0.66)),
            cv2.FONT_HERSHEY_SIMPLEX,
            hud_scale,
            (245, 248, 255),
            hud_thick,
        )

        self._draw_simulated_traffic_light(
            vis=vis,
            signal_res=signal_res,
            banner_h=banner_h,
            last_violation_ms=last_violation_ms,
            current_ms=timestamp_ms,
        )
        return vis

    def process_video(
        self,
        video_path: Path | str,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> dict:
        """Process a video file and export annotated video, evidence snapshots, and CSV/JSON reports."""
        t0 = time.perf_counter()
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        out_dir = Path(self.config.output_dir)
        evidence_dir = out_dir / "evidence"
        out_dir.mkdir(parents=True, exist_ok=True)
        if self.config.save_evidence_images:
            evidence_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            cap.release()
            raise RuntimeError(f"Empty video: {video_path}")

        self.signal_detector.reset()
        first_signal = self.signal_detector.analyze_frame(
            first_frame,
            override=self.config.signal_override,
            timestamp_sec=0.0,
        )
        stop_cfg = self._resolve_stop_line(video_path, first_frame, first_signal)
        stop_geom = StopLineGeometry(stop_cfg)

        # Reset cap to frame 0 so frame 0 goes through tracking cleanly
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.signal_detector.reset()

        writer: Optional[_VideoStreamWriter] = None
        annotated_video_path: Optional[Path] = None
        if self.config.save_annotated_video:
            annotated_video_path = out_dir / f"{video_path.stem}_annotated.mp4"
            out_fps = max(1.0, fps / max(1, self.config.frame_stride))
            writer = _VideoStreamWriter(annotated_video_path, out_fps, width, height)

        tracks: Dict[int, TrackState] = {}
        events: List[CrossingEvent] = []
        evidence_paths: List[Path] = []
        class_counts: Counter = Counter()
        signal_timeline: Counter = Counter()

        frame_idx = 0
        processed_frames = 0
        max_frames = self.config.max_frames
        prev_frame_ms_seen = -1.0
        last_violation_ms: Optional[float] = None

        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                if max_frames is not None and processed_frames >= max_frames:
                    break

                if self.config.frame_stride > 1 and (frame_idx % self.config.frame_stride != 0):
                    frame_idx += 1
                    continue

                pts_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                fallback_ms = (frame_idx / fps) * 1000.0
                if pts_ms > prev_frame_ms_seen and (frame_idx == 0 or pts_ms > 0.0):
                    timestamp_ms = pts_ms
                else:
                    timestamp_ms = fallback_ms
                prev_frame_ms_seen = timestamp_ms
                timestamp_sec = timestamp_ms / 1000.0

                signal_res = self.signal_detector.analyze_frame(
                    frame,
                    override=self.config.signal_override,
                    timestamp_sec=timestamp_sec,
                    timestamp_ms=timestamp_ms,
                    schedule=self.config.signal_schedule,
                )
                signal_timeline[signal_res.state.value] += 1

                # If stop line was fallback and model finds one early, upgrade geometry before crossings occur
                if (
                    stop_cfg.source == "fallback_horizontal"
                    and self.config.auto_detect_stop_line
                    and signal_res.stop_line_boxes
                    and not events
                ):
                    best_box = max(signal_res.stop_line_boxes, key=lambda b: b[4])
                    stop_cfg = fit_stop_line_from_box(frame, best_box[:4], stop_cfg.direction)
                    stop_geom = StopLineGeometry(stop_cfg)

                track_res = self.vehicle_model.track(
                    frame,
                    persist=True,
                    tracker=self.config.tracker,
                    conf=self.config.vehicle_conf,
                    iou=self.config.vehicle_iou,
                    imgsz=self.config.imgsz,
                    verbose=False,
                )[0]

                raw_dets: List[Tuple[Tuple[float, float, float, float], str, float, Optional[int]]] = []
                if track_res.boxes is not None:
                    names = self.vehicle_model.names
                    for box in track_res.boxes:
                        xyxy = tuple(float(v) for v in box.xyxy[0].tolist())
                        cls_id = int(box.cls[0])
                        conf = float(box.conf[0])
                        cls_name = names.get(cls_id, str(cls_id))
                        tid = int(box.id[0]) if box.id is not None else None
                        raw_dets.append((xyxy, cls_name, conf, tid))

                filtered_dets = _filter_overlapping_generic_boxes(raw_dets)
                active_ids: List[int] = []
                frame_new_events: List[CrossingEvent] = []

                for xyxy, cls_name, conf, tid in filtered_dets:
                    if tid is None:
                        continue
                    active_ids.append(tid)
                    tr = tracks.setdefault(tid, TrackState(track_id=tid))
                    tr.class_votes[cls_name] += conf
                    tr.last_bbox = xyxy
                    tr.last_conf = conf

                    anchor = get_bbox_anchor(xyxy, mode=self.config.anchor_mode)
                    tr.points.append((frame_idx, timestamp_ms, anchor[0], anchor[1]))

                    if (
                        len(tr.points) >= self.config.min_track_frames
                        and (frame_idx - tr.last_crossing_frame) > self.config.cooldown_frames
                    ):
                        prev_pt: Point = (tr.points[-2][2], tr.points[-2][3])
                        curr_pt: Point = (tr.points[-1][2], tr.points[-1][3])
                        prev_ms = tr.points[-2][1]
                        curr_ms = tr.points[-1][1]
                        chk = stop_geom.check_crossing(prev_pt, curr_pt)
                        if chk.crossed and chk.crossing_point is not None:
                            tr.last_crossing_frame = frame_idx
                            best_cls = tr.best_class()
                            class_counts[best_cls] += 1

                            # Sub-frame millisecond crossing interpolation
                            cross_ms = prev_ms + chk.subframe_alpha * (curr_ms - prev_ms)
                            cross_sec = cross_ms / 1000.0

                            # Speed estimate over up to last 5 tracked observations
                            speed_px_s = 0.0
                            if len(tr.points) >= 2:
                                p_old = tr.points[max(0, len(tr.points) - 5)]
                                dt_sec = max(1e-4, (curr_ms - p_old[1]) / 1000.0)
                                dist = math.hypot(curr_pt[0] - p_old[2], curr_pt[1] - p_old[3])
                                speed_px_s = dist / dt_sec

                            # Evaluate signal state at the exact interpolated crossing millisecond
                            if (self.config.signal_override or "").strip().upper() == "CYCLE":
                                sig_state_at_cross, _, _, _ = self.config.signal_schedule.state_at_ms(cross_ms)
                                sig_conf_at_cross = 1.0
                                sig_src_at_cross = "simulated_cycle_ms"
                            else:
                                sig_state_at_cross = signal_res.state
                                sig_conf_at_cross = signal_res.confidence
                                sig_src_at_cross = signal_res.source

                            if sig_state_at_cross == SignalState.RED:
                                v_status = "RED_LIGHT_VIOLATION"
                                is_viol = True
                            elif sig_state_at_cross == SignalState.YELLOW:
                                is_viol = self.config.violate_on_yellow
                                v_status = "YELLOW_LIGHT_VIOLATION" if is_viol else "YELLOW_WARNING_CROSSING"
                            elif sig_state_at_cross == SignalState.GREEN:
                                v_status = "LEGAL_GREEN_CROSSING"
                                is_viol = False
                            else:
                                v_status = "UNKNOWN_SIGNAL_CROSSING"
                                is_viol = False

                            if is_viol:
                                tr.is_violator = True
                                last_violation_ms = cross_ms

                            ev = CrossingEvent(
                                event_id=len(events) + 1,
                                video=video_path.name,
                                track_id=tid,
                                vehicle_class=best_cls,
                                vehicle_label=VEHICLE_CLASS_LABELS.get(best_cls, best_cls),
                                confidence=round(conf, 3),
                                frame_index=frame_idx,
                                timestamp_seconds=round(cross_sec, 3),
                                timestamp_ms=round(cross_ms, 2),
                                timecode=_format_ms(cross_ms),
                                subframe_alpha=round(chk.subframe_alpha, 4),
                                prev_frame_ms=round(prev_ms, 2),
                                curr_frame_ms=round(curr_ms, 2),
                                signal_state=sig_state_at_cross.value,
                                signal_confidence=sig_conf_at_cross,
                                signal_source=sig_src_at_cross,
                                violation_status=v_status,
                                is_violation=is_viol,
                                crossing_x=round(chk.crossing_point[0], 1),
                                crossing_y=round(chk.crossing_point[1], 1),
                                speed_px_per_sec=round(speed_px_s, 1),
                            )
                            events.append(ev)
                            frame_new_events.append(ev)

                total_violations = sum(1 for e in events if e.is_violation)
                annotated = self._annotate_frame(
                    frame=frame,
                    stop_geom=stop_geom,
                    signal_res=signal_res,
                    tracks=tracks,
                    active_ids=active_ids,
                    frame_idx=frame_idx,
                    timestamp_ms=timestamp_ms,
                    total_crossings=len(events),
                    total_violations=total_violations,
                    last_violation_ms=last_violation_ms,
                )

                if self.config.save_evidence_images and frame_new_events:
                    for ev in frame_new_events:
                        ev_name = f"event_{ev.event_id}_track_{ev.track_id}_{ev.timestamp_seconds:.2f}s.jpg"
                        ev_path = evidence_dir / ev_name
                        cv2.imwrite(str(ev_path), annotated)
                        ev.evidence_image = ev_name
                        if ev.is_violation:
                            evidence_paths.append(ev_path)

                        # Also save zoomed vehicle crop
                        tr = tracks[ev.track_id]
                        if tr.last_bbox is not None:
                            x1, y1, x2, y2 = [int(round(v)) for v in tr.last_bbox]
                            pad = 24
                            cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
                            cx2, cy2 = min(width, x2 + pad), min(height, y2 + pad)
                            if cx2 > cx1 and cy2 > cy1:
                                crop_name = f"crop_{ev.event_id}_track_{ev.track_id}.jpg"
                                cv2.imwrite(str(evidence_dir / crop_name), annotated[cy1:cy2, cx1:cx2])
                                ev.crop_image = crop_name

                if writer is not None:
                    writer.write(annotated)

                processed_frames += 1
                frame_idx += 1
                if progress_callback is not None:
                    progress_callback(frame_idx, total_frames or frame_idx)
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        # Export CSVs, JSON summary, and contact sheet
        crossings_csv = out_dir / "crossings.csv"
        violations_csv = out_dir / "violations.csv"
        summary_json = out_dir / "summary.json"
        contact_sheet_path: Optional[Path] = None

        fieldnames = list(CrossingEvent.__dataclass_fields__.keys())
        with crossings_csv.open("w", newline="", encoding="utf-8") as f:
            w_csv = csv.DictWriter(f, fieldnames=fieldnames)
            w_csv.writeheader()
            for ev in events:
                w_csv.writerow(ev.to_dict())

        violation_events = [ev for ev in events if ev.is_violation]
        with violations_csv.open("w", newline="", encoding="utf-8") as f:
            w_csv = csv.DictWriter(f, fieldnames=fieldnames)
            w_csv.writeheader()
            for ev in violation_events:
                w_csv.writerow(ev.to_dict())

        if self.config.save_evidence_images and evidence_paths:
            contact_sheet_path = _create_contact_sheet(
                evidence_paths,
                evidence_dir / "violation_contact_sheet.jpg",
            )

        elapsed_sec = round(time.perf_counter() - t0, 2)
        summary = {
            "video": video_path.name,
            "resolution": {"width": width, "height": height},
            "fps": round(fps, 3),
            "total_frames_in_video": total_frames,
            "processed_frames": processed_frames,
            "elapsed_seconds": elapsed_sec,
            "stop_line": stop_cfg.to_dict(),
            "signal_override": self.config.signal_override,
            "signal_schedule": self.config.signal_schedule.to_dict(),
            "signal_frame_distribution": dict(signal_timeline),
            "total_unique_tracks": len(tracks),
            "total_crossings": len(events),
            "total_violations": len(violation_events),
            "crossing_by_vehicle_class": dict(class_counts),
            "violation_by_vehicle_class": dict(Counter(e.vehicle_class for e in violation_events)),
            "outputs": {
                "annotated_video": str(annotated_video_path) if annotated_video_path else None,
                "crossings_csv": str(crossings_csv),
                "violations_csv": str(violations_csv),
                "contact_sheet": str(contact_sheet_path) if contact_sheet_path else None,
            },
            "events": [ev.to_dict() for ev in events],
        }
        summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    def process_image(self, image_path: Path | str, out_dir: Optional[Path] = None) -> dict:
        """Run traffic light + stopline + vehicle detection on a single image."""
        image_path = Path(image_path)
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        self.signal_detector.reset()
        signal_res = self.signal_detector.analyze_frame(
            frame,
            override=self.config.signal_override,
            timestamp_sec=0.0,
        )

        veh_res = self.vehicle_model.predict(
            frame,
            conf=self.config.vehicle_conf,
            iou=self.config.vehicle_iou,
            imgsz=self.config.imgsz,
            verbose=False,
        )[0]

        raw_dets: List[Tuple[Tuple[float, float, float, float], str, float, Optional[int]]] = []
        if veh_res.boxes is not None:
            names = self.vehicle_model.names
            for box in veh_res.boxes:
                xyxy = tuple(float(v) for v in box.xyxy[0].tolist())
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                cls_name = names.get(cls_id, str(cls_id))
                raw_dets.append((xyxy, cls_name, conf, None))

        vehicles = _filter_overlapping_generic_boxes(raw_dets)
        vis = frame.copy()
        h, w = vis.shape[:2]
        thick = max(2, int(round(min(w, h) / 400.0)))

        # Draw stop_line boxes if detected
        for sl in signal_res.stop_line_boxes:
            x1, y1, x2, y2, sconf = sl
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (255, 200, 0), thick)
            cv2.putText(vis, f"stop_line {sconf:.2f}", (int(x1), max(20, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)

        for tl in signal_res.detections:
            x1, y1, x2, y2 = [int(round(v)) for v in tl.bbox]
            col = _signal_bgr(tl.predicted_state)
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, thick)
            cv2.putText(vis, f"TL:{tl.predicted_state.value} {tl.hybrid_conf:.2f}", (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)

        veh_items = []
        for xyxy, cls_name, conf, _ in vehicles:
            x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (60, 220, 100), thick)
            cv2.putText(vis, f"{cls_name} {conf:.2f}", (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 220, 100), 2)
            veh_items.append({
                "class": cls_name,
                "label": VEHICLE_CLASS_LABELS.get(cls_name, cls_name),
                "confidence": round(conf, 3),
                "bbox": [round(v, 1) for v in xyxy],
            })

        out_path = None
        if out_dir is not None:
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{image_path.stem}_detected.jpg"
            cv2.imwrite(str(out_path), vis)

        return {
            "image": image_path.name,
            "resolution": {"width": w, "height": h},
            "signal_state": signal_res.state.value,
            "signal_confidence": signal_res.confidence,
            "traffic_lights": [
                {
                    "bbox": [round(v, 1) for v in d.bbox],
                    "yolo_label": d.yolo_label,
                    "predicted_state": d.predicted_state.value,
                    "confidence": round(d.hybrid_conf, 3),
                    "zone_brightness": d.zone_brightness,
                }
                for d in signal_res.detections
            ],
            "stop_lines": [
                {"bbox": [round(v, 1) for v in s[:4]], "confidence": round(s[4], 3)}
                for s in signal_res.stop_line_boxes
            ],
            "vehicles": veh_items,
            "annotated_image": str(out_path) if out_path else None,
        }
