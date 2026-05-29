import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Jetson inference for YOLOv8 vehicle detection.")
    parser.add_argument("--model", default="models/yolov8s_vehicle_best.engine")
    parser.add_argument("--source", default="0", help="Camera index, video path, image path, or RTSP URL.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--device", default=0)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--project", default="outputs")
    parser.add_argument("--name", default="jetson_inference")
    return parser.parse_args()


def parse_source(source: str) -> int | str:
    return int(source) if source.isdigit() else source


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = YOLO(str(model_path))
    model.predict(
        source=parse_source(args.source),
        imgsz=args.imgsz,
        conf=args.confidence,
        iou=args.iou,
        device=args.device,
        show=args.show,
        save=args.save,
        project=args.project,
        name=args.name,
        verbose=True,
    )


if __name__ == "__main__":
    main()
