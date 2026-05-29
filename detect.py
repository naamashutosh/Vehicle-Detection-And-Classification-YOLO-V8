import argparse
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vehicle_detection import VehicleDetector
from vehicle_detection.analytics import summarize_detections
from vehicle_detection.config import DEFAULT_CONFIDENCE, DEFAULT_IOU, DEFAULT_MODEL


IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".avi", ".mkv", ".mov", ".mp4", ".webm"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect and classify vehicles in an image or video."
    )
    parser.add_argument("--source", required=True, help="Input image or video path.")
    parser.add_argument(
        "--output",
        help="Output path. Defaults to outputs/<source_name>_detected.<ext>.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="YOLO model path.")
    parser.add_argument(
        "--confidence",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help="Minimum detection confidence.",
    )
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU, help="NMS IoU value.")
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help="For videos, process every Nth frame.",
    )
    return parser.parse_args()


def default_output_path(source: Path) -> Path:
    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    suffix = source.suffix.lower()
    if suffix in VIDEO_EXTENSIONS:
        suffix = ".mp4"

    return output_dir / f"{source.stem}_detected{suffix}"


def main() -> None:
    args = parse_args()
    source = Path(args.source)

    if not source.exists():
        raise FileNotFoundError(f"Source file not found: {source}")

    output = Path(args.output) if args.output else default_output_path(source)
    output.parent.mkdir(parents=True, exist_ok=True)

    detector = VehicleDetector(
        model_path=args.model,
        confidence=args.confidence,
        iou=args.iou,
    )

    source_suffix = source.suffix.lower()
    if source_suffix in IMAGE_EXTENSIONS:
        image = Image.open(source).convert("RGB")
        detections = detector.predict_image(image)
        annotated = detector.annotate_image(image, detections)
        Image.fromarray(annotated).save(output)

        summary = summarize_detections(detections)
        summary["output_path"] = str(output)
    elif source_suffix in VIDEO_EXTENSIONS:
        summary = detector.predict_video(
            source_path=source,
            output_path=output,
            frame_stride=max(1, args.frame_stride),
        )
    else:
        raise ValueError(f"Unsupported source type: {source_suffix}")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

