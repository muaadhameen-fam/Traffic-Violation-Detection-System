"""Command-line interface for Traffic Light & Stopline Violation Detection System."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from .config import (
    DATA_DIR,
    DirectionMode,
    MODELS_DIR,
    OUTPUTS_DIR,
    PipelineConfig,
    SignalState,
    SimulatedSignalSchedule,
    StopLineConfig,
)
from .dataset_tools import evaluate_model_on_dataset, summarize_yolo_dataset, train_yolo_model
from .violation_engine import ViolationDetectionEngine


def _parse_stop_line(raw: Optional[str], direction: DirectionMode) -> Optional[StopLineConfig]:
    if not raw:
        return None
    parts = [float(x.strip()) for x in raw.split(",")]
    if len(parts) != 4:
        raise ValueError("--stop-line must be x1,y1,x2,y2")
    return StopLineConfig(
        p1=(parts[0], parts[1]),
        p2=(parts[2], parts[3]),
        direction=direction,
        source="cli_manual",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="traffic-violation-detector",
        description="Traffic Light, Vehicle Tracking & Stopline Violation Detection System",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # detect-video
    p_vid = sub.add_parser("detect-video", help="Run violation detection on a video file")
    p_vid.add_argument("--video", required=True, help="Path to input video")
    p_vid.add_argument("--vehicle-model", default=str(MODELS_DIR / "yolo11n_three_wheeler_improved.pt"))
    p_vid.add_argument("--tl-model", default=str(MODELS_DIR / "red_light_detector.pt"))
    p_vid.add_argument("--stop-line", default=None, help="Manual stop line x1,y1,x2,y2")
    p_vid.add_argument(
        "--direction",
        default="right_to_left",
        choices=[d.value for d in DirectionMode],
        help="Traffic crossing direction",
    )
    p_vid.add_argument(
        "--signal-override",
        default=None,
        help="Optional override: RED, YELLOW, GREEN, or CYCLE",
    )
    p_vid.add_argument("--red-ms", type=int, default=3500, help="Simulated RED duration in ms")
    p_vid.add_argument("--green-ms", type=int, default=3500, help="Simulated GREEN duration in ms")
    p_vid.add_argument("--yellow-ms", type=int, default=1500, help="Simulated YELLOW duration in ms")
    p_vid.add_argument("--start-phase", default="RED", choices=["RED", "GREEN", "YELLOW"])
    p_vid.add_argument("--vehicle-conf", type=float, default=0.30)
    p_vid.add_argument("--tl-conf", type=float, default=0.25)
    p_vid.add_argument("--imgsz", type=int, default=640)
    p_vid.add_argument("--frame-stride", type=int, default=1)
    p_vid.add_argument("--max-frames", type=int, default=None)
    p_vid.add_argument("--no-video", action="store_true", help="Skip writing annotated MP4")
    p_vid.add_argument("--out-dir", default=None, help="Output directory")

    # detect-image
    p_img = sub.add_parser("detect-image", help="Run traffic light + stopline + vehicle detection on an image")
    p_img.add_argument("--image", required=True, help="Path to input image")
    p_img.add_argument("--vehicle-model", default=str(MODELS_DIR / "yolo11n_three_wheeler_improved.pt"))
    p_img.add_argument("--tl-model", default=str(MODELS_DIR / "red_light_detector.pt"))
    p_img.add_argument("--out-dir", default=str(OUTPUTS_DIR / "images"))

    # dataset-info
    p_ds = sub.add_parser("dataset-info", help="Summarize local YOLO datasets")
    p_ds.add_argument("--datasets-root", default=str(DATA_DIR / "datasets"))

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Evaluate a YOLO model on a local dataset split")
    p_eval.add_argument("--model", required=True)
    p_eval.add_argument("--dataset", required=True)
    p_eval.add_argument("--split", default="val", choices=["train", "val", "test"])
    p_eval.add_argument("--imgsz", type=int, default=640)

    # train
    p_tr = sub.add_parser("train", help="Fine-tune YOLO11 on a local dataset")
    p_tr.add_argument("--dataset", required=True)
    p_tr.add_argument("--base-model", default=str(MODELS_DIR / "red_light_detector.pt"))
    p_tr.add_argument("--epochs", type=int, default=10)
    p_tr.add_argument("--imgsz", type=int, default=640)
    p_tr.add_argument("--batch", type=int, default=8)
    p_tr.add_argument("--name", default="traffic_yolo11_finetune")

    # serve
    p_srv = sub.add_parser("serve", help="Start the interactive FastAPI web dashboard")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.command == "detect-video":
        video_path = Path(args.video)
        direction = DirectionMode(args.direction)
        out_dir = Path(args.out_dir) if args.out_dir else (OUTPUTS_DIR / video_path.stem)
        schedule = SimulatedSignalSchedule(
            red_ms=args.red_ms,
            green_ms=args.green_ms,
            yellow_ms=args.yellow_ms,
            start_phase=SignalState(args.start_phase),
        )
        cfg = PipelineConfig(
            vehicle_model_path=Path(args.vehicle_model),
            traffic_light_model_path=Path(args.tl_model),
            stop_line=_parse_stop_line(args.stop_line, direction),
            signal_override=args.signal_override,
            signal_schedule=schedule,
            vehicle_conf=args.vehicle_conf,
            tl_conf=args.tl_conf,
            imgsz=args.imgsz,
            frame_stride=args.frame_stride,
            max_frames=args.max_frames,
            save_annotated_video=not args.no_video,
            output_dir=out_dir,
        )
        engine = ViolationDetectionEngine(cfg)
        summary = engine.process_video(video_path)
        print(json.dumps(summary, indent=2))

    elif args.command == "detect-image":
        cfg = PipelineConfig(
            vehicle_model_path=Path(args.vehicle_model),
            traffic_light_model_path=Path(args.tl_model),
        )
        engine = ViolationDetectionEngine(cfg)
        res = engine.process_image(Path(args.image), out_dir=Path(args.out_dir))
        print(json.dumps(res, indent=2))

    elif args.command == "dataset-info":
        root = Path(args.datasets_root)
        summaries = []
        for sub_dir in sorted(root.iterdir()):
            if sub_dir.is_dir() and (sub_dir / "data.yaml").exists():
                summaries.append(summarize_yolo_dataset(sub_dir))
        print(json.dumps(summaries, indent=2))

    elif args.command == "evaluate":
        res = evaluate_model_on_dataset(
            model_path=Path(args.model),
            dataset_dir=Path(args.dataset),
            split=args.split,
            imgsz=args.imgsz,
        )
        print(json.dumps(res, indent=2))

    elif args.command == "train":
        res = train_yolo_model(
            dataset_dir=Path(args.dataset),
            base_model=Path(args.base_model),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            run_name=args.name,
        )
        print(json.dumps(res, indent=2))

    elif args.command == "serve":
        import uvicorn
        uvicorn.run("src.app:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
