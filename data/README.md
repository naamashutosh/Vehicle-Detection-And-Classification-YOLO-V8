# Data

Place input images, videos, or custom YOLO datasets in this folder.

Example files:

- `sample.jpg`
- `traffic.mp4`
- `vehicle_dataset.yaml`

Expected training dataset layout:

```text
vehicle_dataset/
|-- images/train
|-- images/val
|-- images/test
|-- labels/train
|-- labels/val
`-- labels/test
```

Large datasets are ignored by Git.
