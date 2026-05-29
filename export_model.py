import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
EXPORT_DIR = ROOT / "models"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLOv8 vehicle weights.")
    parser.add_argument("--model", default="models/yolov8s_vehicle_best.pt")
    parser.add_argument(
        "--format",
        default="onnx",
        choices=["onnx", "engine", "torchscript", "openvino"],
        help="Export format. Use engine for TensorRT on Jetson.",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--device", default=None)
    parser.add_argument("--half", action="store_true", help="Export FP16 where supported.")
    parser.add_argument("--dynamic", action="store_true", help="Enable dynamic input shapes.")
    parser.add_argument("--simplify", action="store_true", help="Simplify ONNX graph.")
    parser.add_argument("--workspace", type=float, default=None, help="TensorRT workspace size in GiB.")
    parser.add_argument("--copy-to-models", action="store_true", help="Copy export artifact to models/.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = YOLO(str(model_path))
    export_kwargs = {
        "format": args.format,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "half": args.half,
        "dynamic": args.dynamic,
        "simplify": args.simplify,
    }
    if args.device is not None:
        export_kwargs["device"] = args.device
    if args.workspace is not None:
        export_kwargs["workspace"] = args.workspace

    exported_path = Path(model.export(**export_kwargs))
    copied_path = None

    if args.copy_to_models:
        EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        copied_path = EXPORT_DIR / exported_path.name
        if exported_path.resolve() != copied_path.resolve():
            shutil.copy2(exported_path, copied_path)

    summary = {
        "source_model": str(model_path),
        "format": args.format,
        "exported_path": str(exported_path),
        "copied_path": str(copied_path) if copied_path else None,
        "fp16": args.half,
        "dynamic": args.dynamic,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
