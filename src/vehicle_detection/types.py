from dataclasses import dataclass


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple[int, int, int, int]
    group: str

    def to_dict(self) -> dict[str, object]:
        x1, y1, x2, y2 = self.box
        return {
            "label": self.label,
            "group": self.group,
            "confidence": round(self.confidence, 4),
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
        }

