# Traffic Light & Stopline Violation Detection System

End-to-end computer vision pipeline and interactive web dashboard for detecting traffic signal states, tracking multi-class vehicles, and capturing stopline red-light violations from video and image datasets.

## Project Structure

- `src/config.py`: Pipeline configuration, enums (`SignalState`, `DirectionMode`), vehicle class mappings, and per-video stopline calibration loader.
- `src/geometry.py`: Oriented 2D stopline geometry supporting arbitrary angled lines, directional crossing checks, and segment boundary constraints.
- `src/signal_detector.py`: Hybrid traffic light recognizer combining YOLO11 (`red_light_detector.pt`) with spatial bulb position + HSV brightness analysis and temporal smoothing, plus automatic stopline fitting.
- `src/violation_engine.py`: ByteTrack multi-object tracking, confidence-weighted class voting, crossing/violation event logging, annotated video writer, and evidence snapshot/contact sheet generator.
- `src/dataset_tools.py`: Dataset split & class analyzer, Ultralytics `.val()` evaluator, and YOLO11 fine-tuning utility.
- `src/app.py` & `src/static/index.html`: Interactive FastAPI web dashboard with click-to-calibrate stopline canvas, live progress tracking, event tables, evidence gallery, and dataset sample inspector.
- `src/cli.py`: CLI entry point (`detect-video`, `detect-image`, `dataset-info`, `evaluate`, `train`, `serve`).

## Quick Start

Activate the environment or use `.venv\Scripts\python.exe`:

```powershell
# 1. Run automated test suite
.\.venv\Scripts\python.exe -m pytest -v

# 2. Run video violation detection (uses calibrated stopline for IMG_0795.MOV)
.\.venv\Scripts\python.exe -m src.cli detect-video --video data/videos/IMG_0795.MOV --signal-override RED

# 3. Evaluate red_light_detector.pt on the Red Light Violation test split
.\.venv\Scripts\python.exe -m src.cli evaluate --model models/red_light_detector.pt --dataset data/datasets/red_light_violation --split test

# 4. Launch the interactive Web Dashboard
.\.venv\Scripts\python.exe -m src.cli serve --host 127.0.0.1 --port 8000
```
