from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

from .analytics import summarize_detections
from .config import (
    DEFAULT_CONFIDENCE,
    DEFAULT_IOU,
    DEFAULT_MODEL,
    DEFAULT_VEHICLE_LABELS,
    VEHICLE_GROUPS,
)
from .types import Detection


class VehicleDetector:
    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL,
        confidence: float = DEFAULT_CONFIDENCE,
        iou: float = DEFAULT_IOU,
        vehicle_labels: Iterable[str] = DEFAULT_VEHICLE_LABELS,
    ) -> None:
        self.model = YOLO(str(model_path))
        self.confidence = confidence
        self.iou = iou
        self.vehicle_labels = {label.lower() for label in vehicle_labels}

    def predict_image(self, image: Image.Image | np.ndarray | str | Path) -> list[Detection]:
        image_array = self._to_rgb_array(image)
        result = self.model.predict(
            image_array,
            conf=self.confidence,
            iou=self.iou,
            verbose=False,
        )[0]

        detections: list[Detection] = []
        names = result.names

        for box in result.boxes:
            class_id = int(box.cls[0])
            label = str(names[class_id]).lower()

            if label not in self.vehicle_labels:
                continue

            confidence = float(box.conf[0])
            x1, y1, x2, y2 = [int(value) for value in box.xyxy[0].tolist()]
            detections.append(
                Detection(
                    label=label,
                    confidence=confidence,
                    box=(x1, y1, x2, y2),
                    group=VEHICLE_GROUPS.get(label, "vehicle"),
                )
            )

        return detections

    def annotate_image(
        self,
        image: Image.Image | np.ndarray | str | Path,
        detections: list[Detection] | None = None,
    ) -> np.ndarray:
        image_array = self._to_rgb_array(image)
        annotated = image_array.copy()

        if detections is None:
            detections = self.predict_image(image_array)

        for detection in detections:
            x1, y1, x2, y2 = detection.box
            color = self._color_for_label(detection.label)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            caption = f"{detection.label} {detection.confidence:.2f}"
            text_size, _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            text_width, text_height = text_size
            y_label = max(y1, text_height + 10)

            cv2.rectangle(
                annotated,
                (x1, y_label - text_height - 8),
                (x1 + text_width + 8, y_label + 4),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                caption,
                (x1 + 4, y_label - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return annotated

    def predict_video(
        self,
        source_path: str | Path,
        output_path: str | Path,
        frame_stride: int = 1,
    ) -> dict[str, object]:
        source_path = Path(source_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        capture = cv2.VideoCapture(str(source_path))
        if not capture.isOpened():
            raise ValueError(f"Could not open video source: {source_path}")

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS) or 25
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

        frame_index = 0
        all_detections: list[Detection] = []

        try:
            while True:
                ok, frame_bgr = capture.read()
                if not ok:
                    break

                if frame_index % frame_stride == 0:
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    detections = self.predict_image(frame_rgb)
                    all_detections.extend(detections)
                    annotated_rgb = self.annotate_image(frame_rgb, detections)
                    annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
                    writer.write(annotated_bgr)
                else:
                    writer.write(frame_bgr)

                frame_index += 1
        finally:
            capture.release()
            writer.release()

        summary = summarize_detections(all_detections)
        summary["frames_processed"] = frame_index
        summary["output_path"] = str(output_path)
        return summary

    @staticmethod
    def _to_rgb_array(image: Image.Image | np.ndarray | str | Path) -> np.ndarray:
        if isinstance(image, (str, Path)):
            return np.array(Image.open(image).convert("RGB"))

        if isinstance(image, Image.Image):
            return np.array(image.convert("RGB"))

        if isinstance(image, np.ndarray):
            if image.ndim == 2:
                return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            if image.shape[-1] == 4:
                return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
            return image

        raise TypeError(f"Unsupported image type: {type(image)!r}")

    @staticmethod
    def _color_for_label(label: str) -> tuple[int, int, int]:
        palette = {
            "bicycle": (0, 170, 255),
            "car": (35, 180, 90),
            "motorcycle": (255, 145, 0),
            "bus": (220, 90, 90),
            "truck": (150, 95, 220),
            "train": (80, 140, 240),
        }
        return palette.get(label, (80, 160, 220))

