BASE_MODEL = "yolov8s.pt"
TRAINED_MODEL = "models/yolov8s_vehicle_best.pt"
DEFAULT_MODEL = BASE_MODEL
DEFAULT_CONFIDENCE = 0.35
DEFAULT_IOU = 0.45

DEFAULT_VEHICLE_LABELS = {
    "ambulance",
    "auto rickshaw",
    "autorickshaw",
    "bicycle",
    "car",
    "jeep",
    "motorcycle",
    "pickup",
    "bus",
    "tractor",
    "truck",
    "train",
    "van",
}

VEHICLE_GROUPS = {
    "ambulance": "emergency_vehicle",
    "auto rickshaw": "three_wheeler",
    "autorickshaw": "three_wheeler",
    "bicycle": "two_wheeler",
    "motorcycle": "two_wheeler",
    "car": "light_vehicle",
    "jeep": "light_vehicle",
    "pickup": "light_vehicle",
    "van": "light_vehicle",
    "bus": "heavy_vehicle",
    "tractor": "heavy_vehicle",
    "truck": "heavy_vehicle",
    "train": "rail_vehicle",
}
