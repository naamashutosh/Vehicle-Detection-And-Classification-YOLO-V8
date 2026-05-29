import argparse
import json
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained YOLOv8 vehicle weights.")
    parser.add_argument("--model", default="models/yolov8s_vehicle_best.pt")
    parser.add_argument("--data", default="data/vehicle_dataset.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--output", default="reports/eval_metrics.json")
    return parser.parse_args()


def read_metric(source: object, name: str) -> float | None:
    if source is None or not hasattr(source, name):
        return None
    value = getattr(source, name)
    try:
        return round(float(value), 4)
    except (TypeError, ValueError):
        return None


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    data_path = Path(args.data)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    model = YOLO(str(model_path))
    val_kwargs = {
        "data": str(data_path),
        "imgsz": args.imgsz,
        "batch": args.batch,
        "split": args.split,
        "plots": True,
    }
    if args.device is not None:
        val_kwargs["device"] = args.device

    metrics = model.val(**val_kwargs)
    box = getattr(metrics, "box", None)

    summary = {
        "model": str(model_path),
        "data": str(data_path),
        "split": args.split,
        "mAP@0.5": read_metric(box, "map50"),
        "mAP@0.5:0.95": read_metric(box, "map"),
        "precision": read_metric(box, "mp"),
        "recall": read_metric(box, "mr"),
        "speed_ms": getattr(metrics, "speed", None),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
