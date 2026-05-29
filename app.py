import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vehicle_detection import VehicleDetector
from vehicle_detection.analytics import summarize_detections
from vehicle_detection.config import (
    DEFAULT_CONFIDENCE,
    DEFAULT_IOU,
    DEFAULT_MODEL,
    TRAINED_MODEL,
)


st.set_page_config(
    page_title="Vehicle Detection",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def load_detector(model_path: str, confidence: float, iou: float) -> VehicleDetector:
    return VehicleDetector(model_path=model_path, confidence=confidence, iou=iou)


def detections_to_frame(detections):
    return pd.DataFrame([detection.to_dict() for detection in detections])


st.title("Vehicle Object Detection and Classification")

trained_model_path = ROOT / TRAINED_MODEL
default_model_path = str(trained_model_path) if trained_model_path.exists() else DEFAULT_MODEL

with st.sidebar:
    st.header("Model Settings")
    model_path = st.text_input("YOLO model", value=default_model_path)
    confidence = st.slider("Confidence", 0.05, 0.95, DEFAULT_CONFIDENCE, 0.05)
    iou = st.slider("IoU", 0.10, 0.90, DEFAULT_IOU, 0.05)
    frame_stride = st.number_input("Video frame stride", min_value=1, max_value=30, value=1)

uploaded_file = st.file_uploader(
    "Upload an image or video",
    type=["jpg", "jpeg", "png", "webp", "bmp", "mp4", "mov", "avi", "mkv", "webm"],
)

if uploaded_file is None:
    st.info("Upload an image or video to start detection.")
    st.stop()

detector = load_detector(model_path, confidence, iou)
file_suffix = Path(uploaded_file.name).suffix.lower()

if file_suffix in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
    image = Image.open(uploaded_file).convert("RGB")
    detections = detector.predict_image(image)
    annotated = detector.annotate_image(image, detections)
    summary = summarize_detections(detections)

    left, right = st.columns([1.35, 1])
    with left:
        st.image(annotated, caption="Annotated output", use_container_width=True)

    with right:
        st.metric("Vehicles detected", summary["total"])
        st.subheader("Class counts")
        st.dataframe(
            pd.DataFrame(
                [{"class": label, "count": count} for label, count in summary["by_label"].items()]
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Detections")
        frame = detections_to_frame(detections)
        st.dataframe(frame, use_container_width=True, hide_index=True)
        st.download_button(
            "Download detection CSV",
            data=frame.to_csv(index=False).encode("utf-8"),
            file_name="vehicle_detections.csv",
            mime="text/csv",
            disabled=frame.empty,
        )

else:
    st.warning("Video processing can take time depending on video length and hardware.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=file_suffix) as source_file:
        source_file.write(uploaded_file.getbuffer())
        source_path = Path(source_file.name)

    output_path = ROOT / "outputs" / f"{Path(uploaded_file.name).stem}_detected.mp4"

    with st.spinner("Processing video..."):
        summary = detector.predict_video(
            source_path=source_path,
            output_path=output_path,
            frame_stride=int(frame_stride),
        )

    st.metric("Vehicle detections across processed frames", summary["total"])
    st.dataframe(
        pd.DataFrame(
            [{"class": label, "count": count} for label, count in summary["by_label"].items()]
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.video(str(output_path))
    st.download_button(
        "Download annotated video",
        data=output_path.read_bytes(),
        file_name=output_path.name,
        mime="video/mp4",
    )
