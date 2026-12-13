"""
Detection class taxonomy (v2).

Order matters: the index is the YOLO class id written to label files and
baked into trained weights. Never reorder; only append.
"""

from __future__ import annotations

CLASSES: list[str] = [
    "person",           # 0  pedestrians, people on rooftops
    "vehicle",          # 1  cars, auto-rickshaws, two-wheelers, trucks
    "bird",             # 2  crows, pigeons, kites — collision hazard at altitude
    "drone",            # 3  other UAVs in the airspace
    "tree",             # 4  crowns are obstacles; trunks are part of the object
    "building",         # 5  any structure (roof + walls)
    "rooftop_clutter",  # 6  water tanks, AC units, dishes, stairwell heads, laundry
    "power_line",       # 7  overhead wire spans (incl. their poles)
    "safe_landing",     # 8  clear, flat drop zone (roof or open lot)
]

CLASS_ID: dict[str, int] = {name: i for i, name in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)

# Classes that move — the planner treats these as dynamic obstacles that are
# NOT on the static map and must be seen live by the camera.
DYNAMIC_CLASSES = {"person", "vehicle", "bird", "drone"}

# Classes that are airborne hazards during cruise (forward camera).
AIRBORNE_HAZARDS = {"bird", "drone", "power_line"}

# Typical physical size in metres (longest visible dimension). Used to estimate
# range from a detected box when no depth sensor is available.
TYPICAL_SIZE_M: dict[str, float] = {
    "person": 1.7,
    "vehicle": 4.0,
    "bird": 0.7,
    "drone": 0.9,
    "tree": 6.0,
    "building": 12.0,
    "rooftop_clutter": 1.2,
    "power_line": 30.0,
    "safe_landing": 3.0,
}

# Per-class minimum visible pixels for a label to count (smaller -> dropped).
MIN_PIXELS: dict[str, int] = {
    "person": 6, "vehicle": 12, "bird": 4, "drone": 5, "tree": 20,
    "building": 60, "rooftop_clutter": 8, "power_line": 12, "safe_landing": 40,
}

# Colours used when drawing detections (RGB).
CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "person": (255, 64, 160),
    "vehicle": (255, 170, 0),
    "bird": (0, 220, 255),
    "drone": (255, 255, 0),
    "tree": (60, 200, 60),
    "building": (170, 120, 255),
    "rooftop_clutter": (255, 90, 60),
    "power_line": (255, 255, 255),
    "safe_landing": (40, 255, 120),
}
