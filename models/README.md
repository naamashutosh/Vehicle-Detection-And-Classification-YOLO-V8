# Models

Place custom trained YOLO weights in this folder.

Important files:

- `yolov8s_vehicle_best.pt`: best PyTorch weights copied from training.
- `yolov8s_vehicle_best.onnx`: ONNX export for portable inference.
- `yolov8s_vehicle_best.engine`: TensorRT FP16 engine for Jetson.

The base `yolov8s.pt` model is downloaded automatically by Ultralytics when first used.
