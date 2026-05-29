import argparse
import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vehicle_detection import VehicleDetector
from vehicle_detection.analytics import summarize_detections
from vehicle_detection.config import DEFAULT_CONFIDENCE, DEFAULT_IOU, DEFAULT_MODEL


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run vehicle detection on webcam or video streams.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--source", default="0", help="Webcam index, video file, or RTSP URL.")
    parser.add_argument("--output", default=None, help="Optional annotated video output path.")
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE)
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means run until stopped.")
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV preview window.")
    return parser.parse_args()


def parse_capture_source(source: str) -> int | str:
    return int(source) if source.isdigit() else source


def main() -> None:
    args = parse_args()
    detector = VehicleDetector(args.model, confidence=args.confidence, iou=args.iou)

    capture = cv2.VideoCapture(parse_capture_source(args.source))
    if not capture.isOpened():
        raise ValueError(f"Could not open stream source: {args.source}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

    total_detections = []
    frame_count = 0
    start = time.perf_counter()

    try:
        while True:
            ok, frame_bgr = capture.read()
            if not ok:
                break

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            detections = detector.predict_image(frame_rgb)
            total_detections.extend(detections)
            annotated_rgb = detector.annotate_image(frame_rgb, detections)
            annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)

            if writer is not None:
                writer.write(annotated_bgr)

            if not args.no_display:
                cv2.imshow("Vehicle Detection", annotated_bgr)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_count += 1
            if args.max_frames and frame_count >= args.max_frames:
                break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - start
    summary = summarize_detections(total_detections)
    summary["frames_processed"] = frame_count
    summary["fps"] = round(frame_count / elapsed, 2) if elapsed > 0 else 0.0
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
