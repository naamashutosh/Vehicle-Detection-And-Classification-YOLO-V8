# Reports

Generated evaluation and benchmark summaries are written here.

Recommended files to keep after running the full workflow:

- `eval_metrics.json`: output from `evaluate.py`.
- `benchmark_pytorch.json`: FPS/latency for the `.pt` model.
- `benchmark_onnx.json`: FPS/latency for the `.onnx` model.
- `benchmark_tensorrt.json`: FPS/latency for the TensorRT `.engine` model on Jetson.

The resume target metrics are recorded in `resume_metrics.json` for traceability.
