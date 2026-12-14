"""Dataset inspection, evaluation, and YOLO11 training utilities."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import yaml
from ultralytics import YOLO


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def summarize_yolo_dataset(dataset_dir: Path) -> dict:
    """Summarize splits, image counts, and class instance counts for a YOLO dataset."""
    dataset_dir = Path(dataset_dir)
    yaml_path = dataset_dir / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"data.yaml not found in {dataset_dir}")

    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    raw_names = cfg.get("names", [])
    if isinstance(raw_names, dict):
        names = {int(k): str(v) for k, v in raw_names.items()}
    else:
        names = {i: str(v) for i, v in enumerate(raw_names)}

    splits: Dict[str, dict] = {}
    for split in ("train", "valid", "test"):
        img_dir = dataset_dir / split / "images"
        lbl_dir = dataset_dir / split / "labels"
        if not img_dir.exists():
            continue
        images = [p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        class_counts: Counter = Counter()
        labeled_files = 0
        if lbl_dir.exists():
            for lbl_file in lbl_dir.glob("*.txt"):
                lines = [ln.strip() for ln in lbl_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if lines:
                    labeled_files += 1
                for ln in lines:
                    parts = ln.split()
                    try:
                        cid = int(float(parts[0]))
                        class_counts[names.get(cid, str(cid))] += 1
                    except (ValueError, IndexError):
                        continue

        splits[split] = {
            "images": len(images),
            "labeled_files": labeled_files,
            "instances_by_class": dict(class_counts),
        }

    return {
        "dataset": dataset_dir.name,
        "path": str(dataset_dir),
        "num_classes": len(names),
        "names": names,
        "splits": splits,
    }


def _resolve_val_yaml(dataset_dir: Path) -> Path:
    """Create a resolved absolute-path YAML copy so Ultralytics finds splits regardless of CWD."""
    yaml_path = dataset_dir / "data.yaml"
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    resolved = dict(cfg)
    resolved["path"] = str(dataset_dir.resolve())
    for split, folder in (("train", "train"), ("val", "valid"), ("test", "test")):
        if (dataset_dir / folder / "images").exists():
            resolved[split] = f"{folder}/images"
    out_yaml = dataset_dir / "data_resolved.yaml"
    out_yaml.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
    return out_yaml


def evaluate_model_on_dataset(
    model_path: Path,
    dataset_dir: Path,
    split: str = "val",
    imgsz: int = 640,
    conf: float = 0.25,
) -> dict:
    """Evaluate a YOLO model on a dataset split using Ultralytics val()."""
    resolved_yaml = _resolve_val_yaml(Path(dataset_dir))
    model = YOLO(str(model_path))
    metrics = model.val(
        data=str(resolved_yaml),
        split=split,
        imgsz=imgsz,
        conf=conf,
        verbose=False,
    )
    box = getattr(metrics, "box", None)
    return {
        "model": Path(model_path).name,
        "dataset": Path(dataset_dir).name,
        "split": split,
        "map50": round(float(box.map50), 4) if box is not None else None,
        "map50_95": round(float(box.map), 4) if box is not None else None,
        "precision": round(float(box.mp), 4) if box is not None else None,
        "recall": round(float(box.mr), 4) if box is not None else None,
        "names": dict(model.names),
    }


def train_yolo_model(
    dataset_dir: Path,
    base_model: Path,
    epochs: int = 10,
    imgsz: int = 640,
    batch: int = 8,
    project_dir: Optional[Path] = None,
    run_name: str = "traffic_yolo11_finetune",
) -> dict:
    """Fine-tune a YOLO11 model on a local YOLO dataset."""
    resolved_yaml = _resolve_val_yaml(Path(dataset_dir))
    model = YOLO(str(base_model))
    results = model.train(
        data=str(resolved_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=str(project_dir or (Path(dataset_dir).parent.parent.parent / "outputs" / "training")),
        name=run_name,
        exist_ok=True,
    )
    save_dir = Path(results.save_dir) if hasattr(results, "save_dir") else None
    best_pt = save_dir / "weights" / "best.pt" if save_dir else None
    return {
        "save_dir": str(save_dir) if save_dir else None,
        "best_weights": str(best_pt) if best_pt and best_pt.exists() else None,
    }
