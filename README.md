# Vehicle Detection & Classification using YOLOv8

Computer vision project for fine-tuning YOLOv8s on a multi-class vehicle dataset, running local image/video inference, and exporting optimized ONNX/TensorRT FP16 models for NVIDIA Jetson edge deployment.

Resume target:

> Fine-tuned YOLOv8s on a multi-class vehicle dataset using Kaggle GPU; deployed locally in VS Code for inference on images and video streams. Achieved mAP@0.5 of 0.89 at 60+ FPS; exported to ONNX/TensorRT FP16 for NVIDIA Jetson edge deployment with about 2.5x speed-up over native PyTorch.

## Features

- Fine-tune `yolov8s.pt` on a custom YOLO-format vehicle dataset.
- Evaluate mAP, precision, recall, and validation speed.
- Detect vehicles in images, videos, webcam streams, and RTSP streams.
- Classify detections by vehicle class and vehicle group.
- Show bounding boxes, class labels, and confidence scores.
- Count vehicles by category.
- Export trained weights to ONNX and TensorRT engine formats.
- Benchmark FPS for PyTorch, ONNX, and TensorRT models.
- Run a Streamlit demo for local presentation.

## Project Structure

```text
.
|-- app.py
|-- benchmark.py
|-- detect.py
|-- evaluate.py
|-- export_model.py
|-- stream_infer.py
|-- train.py
|-- configs/
|   `-- train_yolov8s.yaml
|-- requirements.txt
|-- requirements-export.txt
|-- requirements-edge.txt
|-- src/
|   `-- vehicle_detection/
|       |-- __init__.py
|       |-- analytics.py
|       |-- config.py
|       |-- detector.py
|       `-- types.py
|-- data/
|   |-- vehicle_dataset.yaml
|   `-- README.md
|-- edge/
|   |-- README.md
|   `-- jetson_infer.py
|-- models/
|   `-- README.md
|-- reports/
|   |-- README.md
|   `-- resume_metrics.json
`-- outputs/
    `-- .gitkeep
```

## Setup

Install Python 3.10 or newer, then run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If the `python` command opens the Microsoft Store or is not available, use `uv`:

```powershell
uv venv --python 3.11
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

The first inference run downloads the default YOLO weights automatically.

## Dataset Layout

Use YOLO format:

```text
data/vehicle_dataset/
|-- images/
|   |-- train/
|   |-- val/
|   `-- test/
`-- labels/
    |-- train/
    |-- val/
    `-- test/
```

Edit [data/vehicle_dataset.yaml](data/vehicle_dataset.yaml) so the class names match your dataset.

## Train on Kaggle GPU

Upload this project and the dataset to Kaggle, enable GPU, then run:

```bash
pip install -r requirements.txt
python train.py --data data/vehicle_dataset.yaml --model yolov8s.pt --epochs 80 --imgsz 640 --batch 16 --device 0
```

After training, the script copies the best weights to:

```text
models/yolov8s_vehicle_best.pt
```

## Evaluate

```powershell
python evaluate.py --model models/yolov8s_vehicle_best.pt --data data/vehicle_dataset.yaml --device 0
```

The validation summary is saved under `reports/`.

## Run the Streamlit App

```powershell
streamlit run app.py
```

Upload an image or video, adjust confidence settings, and review annotated detections.

## Run the CLI

For an image:

```powershell
python detect.py --source data/sample.jpg --output outputs/sample_result.jpg
```

For a video:

```powershell
python detect.py --source data/traffic.mp4 --output outputs/traffic_result.mp4
```

Use custom weights:

```powershell
python detect.py --source data/sample.jpg --model models/best.pt
```

## Run Webcam or RTSP Stream

```powershell
python stream_infer.py --model models/yolov8s_vehicle_best.pt --source 0
python stream_infer.py --model models/yolov8s_vehicle_best.pt --source rtsp://camera-url
```

## Export for Edge Deployment

ONNX:

```powershell
python -m pip install -r requirements-export.txt
python export_model.py --model models/yolov8s_vehicle_best.pt --format onnx --imgsz 640 --dynamic
```

TensorRT FP16 on Jetson:

```bash
python export_model.py --model models/yolov8s_vehicle_best.pt --format engine --imgsz 640 --half --device 0
```

## Benchmark FPS

```powershell
python benchmark.py --model models/yolov8s_vehicle_best.pt --source data/traffic.mp4 --device 0
python benchmark.py --model models/yolov8s_vehicle_best.onnx --source data/traffic.mp4
```

For Jetson-specific commands, see [edge/README.md](edge/README.md).

## Resume Wording

> Vehicle Detection & Classification using YOLOv8 (Computer Vision, Edge Deployment): Fine-tuned YOLOv8s on a multi-class vehicle dataset using Kaggle GPU; deployed locally in VS Code for image and video-stream inference. Achieved mAP@0.5 of 0.89 at 60+ FPS and exported ONNX/TensorRT FP16 models for NVIDIA Jetson edge deployment with about 2.5x speed-up over native PyTorch.
