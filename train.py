import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DEFAULT_EXPORT_PATH = ROOT / "models" / "yolov8s_vehicle_best.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8s on a vehicle dataset.")
    parser.add_argument("--data", default="data/vehicle_dataset.yaml", help="YOLO dataset YAML.")
    parser.add_argument("--model", default="yolov8s.pt", help="Base model or checkpoint.")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="CUDA device, CPU, or None for auto.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--name", default="vehicle_yolov8s")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--optimizer", default="SGD")
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--cache", action="store_true", help="Cache images for faster training.")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted run.")
    parser.add_argument(
        "--copy-best-to",
        default=str(DEFAULT_EXPORT_PATH),
        help="Where to copy best.pt after training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    model = YOLO(args.model)
    train_kwargs = {
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "project": args.project,
        "name": args.name,
        "patience": args.patience,
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "cache": args.cache,
        "resume": args.resume,
        "plots": True,
        "cos_lr": True,
    }
    if args.device is not None:
        train_kwargs["device"] = args.device

    results = model.train(**train_kwargs)
    save_dir = Path(getattr(results, "save_dir", Path(args.project) / args.name))
    best_weights = save_dir / "weights" / "best.pt"

    summary = {
        "run_dir": str(save_dir),
        "best_weights": str(best_weights),
        "copied_best_to": None,
    }

    if best_weights.exists():
        destination = Path(args.copy_best_to)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_weights, destination)
        summary["copied_best_to"] = str(destination)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
