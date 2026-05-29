from collections import Counter

from .types import Detection


def summarize_detections(detections: list[Detection]) -> dict[str, object]:
    label_counts = Counter(detection.label for detection in detections)
    group_counts = Counter(detection.group for detection in detections)

    return {
        "total": len(detections),
        "by_label": dict(sorted(label_counts.items())),
        "by_group": dict(sorted(group_counts.items())),
    }

