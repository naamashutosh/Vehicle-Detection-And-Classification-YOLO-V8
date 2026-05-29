# Jetson Edge Deployment

This folder contains the Jetson-side inference entry point for the exported YOLOv8 vehicle model.

## Recommended Jetson Setup

Use a Jetson image with JetPack installed because TensorRT is provided by JetPack.

```bash
sudo nvpmodel -m 0
sudo jetson_clocks
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements-edge.txt
```

## Export TensorRT FP16

Run this on the Jetson so the TensorRT engine is built for the exact device:

```bash
python3 export_model.py --model models/yolov8s_vehicle_best.pt --format engine --imgsz 640 --half --device 0 --copy-to-models
```

## Run Edge Inference

Camera:

```bash
python3 edge/jetson_infer.py --model models/yolov8s_vehicle_best.engine --source 0 --show
```

Video:

```bash
python3 edge/jetson_infer.py --model models/yolov8s_vehicle_best.engine --source data/traffic.mp4 --save
```

Benchmark:

```bash
python3 benchmark.py --model models/yolov8s_vehicle_best.engine --source data/traffic.mp4 --device 0 --output reports/benchmark_tensorrt.json
```

Compare that file with `reports/benchmark_pytorch.json` to calculate TensorRT speed-up over native PyTorch.
