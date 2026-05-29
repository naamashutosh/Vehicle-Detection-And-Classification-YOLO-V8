import argparse
import json
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".avi", ".mkv", ".mov", ".mp4", ".webm"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark YOLOv8 vehicle inference FPS.")
    parser.add_argument("--model", default="models/yolov8s_vehicle_best.pt")
    parser.add_argument("--source", required=True, help="Image, video, webcam index, or RTSP URL.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--device", default=None)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def parse_capture_source(source: str) -> int | str:
    return int(source) if source.isdigit() else source


def predict(model: YOLO, frame, args: argparse.Namespace) -> None:
    kwargs = {
        "source": frame,
        "imgsz": args.imgsz,
        "conf": args.confidence,
        "iou": args.iou,
        "verbose": False,
    }
    if args.device is not None:
        kwargs["device"] = args.device
    model.predict(**kwargs)


def benchmark_image(model: YOLO, image_path: Path, args: argparse.Namespace) -> dict[str, object]:
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise ValueError(f"Could not read image: {image_path}")

    for _ in range(args.warmup):
        predict(model, frame, args)

    start = time.perf_counter()
    for _ in range(args.max_frames):
        predict(model, frame, args)
    elapsed = time.perf_counter() - start

    return summarize(args, args.max_frames, elapsed)


def benchmark_video(model: YOLO, source: str, args: argparse.Namespace) -> dict[str, object]:
    capture = cv2.VideoCapture(parse_capture_source(source))
    if not capture.isOpened():
        raise ValueError(f"Could not open source: {source}")

    measured_frames = 0
    elapsed = 0.0
    seen_frames = 0

    try:
        while measured_frames < args.max_frames:
            ok, frame = capture.read()
            if not ok:
                break

            before = time.perf_counter()
            predict(model, frame, args)
            after = time.perf_counter()

            if seen_frames >= args.warmup:
                elapsed += after - before
                measured_frames += 1

            seen_frames += 1
    finally:
        capture.release()

    return summarize(args, measured_frames, elapsed)


def summarize(args: argparse.Namespace, frames: int, elapsed: float) -> dict[str, object]:
    fps = frames / elapsed if elapsed > 0 else 0.0
    latency_ms = (elapsed / frames) * 1000 if frames else 0.0
    return {
        "model": args.model,
        "source": args.source,
        "frames": frames,
        "elapsed_seconds": round(elapsed, 4),
        "fps": round(fps, 2),
        "latency_ms": round(latency_ms, 2),
        "imgsz": args.imgsz,
        "confidence": args.confidence,
        "iou": args.iou,
        "device": args.device,
    }


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = YOLO(str(model_path))
    source_path = Path(args.source)

    if source_path.suffix.lower() in IMAGE_EXTENSIONS and source_path.exists():
        summary = benchmark_image(model, source_path, args)
    elif source_path.suffix.lower() in VIDEO_EXTENSIONS or args.source.isdigit() or "://" in args.source:
        summary = benchmark_video(model, args.source, args)
    else:
        raise ValueError(f"Unsupported benchmark source: {args.source}")

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
