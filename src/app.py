"""FastAPI web dashboard and REST API for Traffic Light & Stopline Violation Detection."""

from __future__ import annotations

import json
import shutil
import threading
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import (
    DATA_DIR,
    DEFAULT_CALIBRATIONS_PATH,
    DirectionMode,
    MODELS_DIR,
    OUTPUTS_DIR,
    PipelineConfig,
    SignalState,
    SimulatedSignalSchedule,
    StopLineConfig,
    get_calibration_for_video,
)
from .dataset_tools import summarize_yolo_dataset
from .signal_detector import HybridSignalDetector, fit_stop_line_from_box
from .violation_engine import ViolationDetectionEngine


STATIC_DIR = Path(__file__).resolve().parent / "static"
UPLOADS_DIR = DATA_DIR / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Traffic Light & Stopline Violation Detection System", version="1.0.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_JOBS: Dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()


class VideoDetectRequest(BaseModel):
    video_name: str
    vehicle_model: str = "yolo11n_three_wheeler_improved.pt"
    tl_model: str = "red_light_detector.pt"
    p1: Optional[List[float]] = None
    p2: Optional[List[float]] = None
    direction: str = "right_to_left"
    signal_override: Optional[str] = None
    red_ms: int = 3500
    green_ms: int = 3500
    yellow_ms: int = 1500
    start_phase: str = "RED"
    vehicle_conf: float = 0.30
    tl_conf: float = 0.25
    frame_stride: int = 1
    max_frames: Optional[int] = None


class AutoStopLineRequest(BaseModel):
    video_name: str
    tl_model: str = "red_light_detector.pt"


def _find_video(video_name: str) -> Path:
    safe_name = Path(video_name).name
    for folder in (DATA_DIR / "videos", UPLOADS_DIR):
        candidate = folder / safe_name
        if candidate.exists() and candidate.is_file():
            return candidate
    raise HTTPException(status_code=404, detail=f"Video not found: {safe_name}")


def _list_videos() -> List[dict]:
    items = []
    for folder, source in ((DATA_DIR / "videos", "library"), (UPLOADS_DIR, "upload")):
        if not folder.exists():
            continue
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
                cap = cv2.VideoCapture(str(p))
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = round(cap.get(cv2.CAP_PROP_FPS) or 24.0, 2)
                frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                cap.release()
                cal = get_calibration_for_video(p, DEFAULT_CALIBRATIONS_PATH)
                items.append({
                    "name": p.name,
                    "source": source,
                    "width": w,
                    "height": h,
                    "fps": fps,
                    "frames": frames,
                    "calibration": cal.to_dict() if cal else None,
                })
    return items


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>Traffic Violation Detection System</h1><p>UI missing.</p>")
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/api/assets")
def get_assets() -> dict:
    models = sorted(p.name for p in MODELS_DIR.glob("*.pt")) if MODELS_DIR.exists() else []
    datasets = []
    ds_root = DATA_DIR / "datasets"
    if ds_root.exists():
        for sub in sorted(ds_root.iterdir()):
            if sub.is_dir() and (sub / "data.yaml").exists():
                datasets.append(summarize_yolo_dataset(sub))
    return {
        "models": models,
        "videos": _list_videos(),
        "datasets": datasets,
    }


@app.get("/api/videos/{video_name}/frame")
def get_video_first_frame(video_name: str, frame_idx: int = 0) -> Response:
    video_path = _find_video(video_name)
    cap = cv2.VideoCapture(str(video_path))
    if frame_idx > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise HTTPException(status_code=400, detail="Could not read frame")
    ok_enc, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok_enc:
        raise HTTPException(status_code=500, detail="Failed to encode JPEG")
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.post("/api/upload/video")
async def upload_video(file: UploadFile = File(...)) -> dict:
    safe_name = Path(file.filename or "uploaded_video.mp4").name
    dest = UPLOADS_DIR / safe_name
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    return {"name": safe_name, "saved": str(dest)}


@app.post("/api/auto-stopline")
def auto_detect_stopline(req: AutoStopLineRequest) -> dict:
    video_path = _find_video(req.video_name)
    tl_path = MODELS_DIR / Path(req.tl_model).name
    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise HTTPException(status_code=400, detail="Could not read frame")

    detector = HybridSignalDetector(model_path=tl_path)
    sig = detector.analyze_frame(frame)
    if not sig.stop_line_boxes:
        return {"detected": False, "message": "No stop_line detected in frame 0"}
    best = max(sig.stop_line_boxes, key=lambda b: b[4])
    cfg = fit_stop_line_from_box(frame, best[:4], DirectionMode.ANY)
    return {"detected": True, **cfg.to_dict()}


@app.post("/api/detect/video")
def start_video_detection(req: VideoDetectRequest) -> dict:
    video_path = _find_video(req.video_name)
    vehicle_model_path = MODELS_DIR / Path(req.vehicle_model).name
    tl_model_path = MODELS_DIR / Path(req.tl_model).name
    if not vehicle_model_path.exists():
        raise HTTPException(status_code=404, detail=f"Model not found: {vehicle_model_path.name}")

    stop_line = None
    try:
        direction = DirectionMode(req.direction)
    except ValueError:
        direction = DirectionMode.ANY

    if req.p1 and req.p2 and len(req.p1) == 2 and len(req.p2) == 2:
        stop_line = StopLineConfig(
            p1=(float(req.p1[0]), float(req.p1[1])),
            p2=(float(req.p2[0]), float(req.p2[1])),
            direction=direction,
            source="web_ui",
        )

    try:
        start_state = SignalState(req.start_phase.upper())
    except ValueError:
        start_state = SignalState.RED

    schedule = SimulatedSignalSchedule(
        red_ms=max(100, req.red_ms),
        green_ms=max(100, req.green_ms),
        yellow_ms=max(100, req.yellow_ms),
        start_phase=start_state,
    )

    job_id = uuid.uuid4().hex[:10]
    out_dir = OUTPUTS_DIR / f"job_{job_id}"
    cfg = PipelineConfig(
        vehicle_model_path=vehicle_model_path,
        traffic_light_model_path=tl_model_path,
        stop_line=stop_line,
        signal_override=req.signal_override or None,
        signal_schedule=schedule,
        vehicle_conf=req.vehicle_conf,
        tl_conf=req.tl_conf,
        frame_stride=max(1, req.frame_stride),
        max_frames=req.max_frames,
        output_dir=out_dir,
    )

    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "status": "running",
            "progress": 0.0,
            "current_frame": 0,
            "total_frames": 0,
            "summary": None,
            "error": None,
        }

    def _run() -> None:
        try:
            engine = ViolationDetectionEngine(cfg)

            def _cb(cur: int, tot: int) -> None:
                with _JOBS_LOCK:
                    _JOBS[job_id]["current_frame"] = cur
                    _JOBS[job_id]["total_frames"] = tot
                    _JOBS[job_id]["progress"] = round(min(100.0, (cur / max(1, tot)) * 100.0), 1)

            summary = engine.process_video(video_path, progress_callback=_cb)
            with _JOBS_LOCK:
                _JOBS[job_id]["status"] = "completed"
                _JOBS[job_id]["progress"] = 100.0
                _JOBS[job_id]["summary"] = summary
        except Exception as exc:
            with _JOBS_LOCK:
                _JOBS[job_id]["status"] = "failed"
                _JOBS[job_id]["error"] = str(exc)

    threading.Thread(target=_run, daemon=True).start()
    return {"job_id": job_id, "status": "running"}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> dict:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return dict(job)


@app.get("/api/jobs/{job_id}/files/{file_path:path}")
def get_job_file(job_id: str, file_path: str) -> FileResponse:
    base = (OUTPUTS_DIR / f"job_{job_id}").resolve()
    target = (base / file_path).resolve()
    if not str(target).startswith(str(base)) or not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Artifact file not found")
    return FileResponse(path=str(target))


@app.post("/api/detect/image")
async def detect_uploaded_image(
    file: UploadFile = File(...),
    vehicle_model: str = "yolo11n_three_wheeler_improved.pt",
    tl_model: str = "red_light_detector.pt",
) -> dict:
    safe_name = Path(file.filename or "upload.jpg").name
    dest = UPLOADS_DIR / safe_name
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    job_id = f"img_{uuid.uuid4().hex[:8]}"
    out_dir = OUTPUTS_DIR / f"job_{job_id}"
    cfg = PipelineConfig(
        vehicle_model_path=MODELS_DIR / Path(vehicle_model).name,
        traffic_light_model_path=MODELS_DIR / Path(tl_model).name,
    )
    engine = ViolationDetectionEngine(cfg)
    result = engine.process_image(dest, out_dir=out_dir)
    result["job_id"] = job_id
    if result.get("annotated_image"):
        result["annotated_image_url"] = f"/api/jobs/{job_id}/files/{Path(result['annotated_image']).name}"
    return result


@app.get("/api/datasets/{dataset_name}/samples")
def list_dataset_samples(dataset_name: str, split: str = "test", limit: int = 12) -> dict:
    ds_dir = (DATA_DIR / "datasets" / Path(dataset_name).name / split / "images").resolve()
    if not ds_dir.exists():
        raise HTTPException(status_code=404, detail="Dataset split not found")
    files = sorted(p.name for p in ds_dir.iterdir() if p.is_file())[:limit]
    return {"dataset": dataset_name, "split": split, "images": files}


@app.post("/api/datasets/{dataset_name}/samples/{split}/{image_name}/detect")
def detect_dataset_sample(
    dataset_name: str,
    split: str,
    image_name: str,
    vehicle_model: str = "yolo11n_three_wheeler_improved.pt",
    tl_model: str = "red_light_detector.pt",
) -> dict:
    img_path = (DATA_DIR / "datasets" / Path(dataset_name).name / split / "images" / Path(image_name).name).resolve()
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Sample image not found")

    job_id = f"ds_{uuid.uuid4().hex[:8]}"
    out_dir = OUTPUTS_DIR / f"job_{job_id}"
    cfg = PipelineConfig(
        vehicle_model_path=MODELS_DIR / Path(vehicle_model).name,
        traffic_light_model_path=MODELS_DIR / Path(tl_model).name,
    )
    engine = ViolationDetectionEngine(cfg)
    result = engine.process_image(img_path, out_dir=out_dir)
    result["job_id"] = job_id
    if result.get("annotated_image"):
        result["annotated_image_url"] = f"/api/jobs/{job_id}/files/{Path(result['annotated_image']).name}"
    return result
