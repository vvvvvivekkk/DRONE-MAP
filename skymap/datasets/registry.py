"""
Registry of supported real drone-view datasets.

`covered` = classes the dataset annotates EXHAUSTIVELY. Anything else in its
images is unlabeled and gets filled in by the teacher (complete_labels.py).
Licences: almost all are research / non-commercial. Check before any
commercial use — the training pipeline keeps sources separate so you can
drop one later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from . import converters as C


@dataclass
class DatasetSpec:
    name: str
    title: str
    view: str
    covered: list[str]
    license: str
    homepage: str
    convert: Callable
    download_url: Optional[str] = None          # direct, scriptable download (if any)
    manual: str = ""                            # how to get it otherwise
    defaults: dict = field(default_factory=dict)


DATASETS: dict[str, DatasetSpec] = {
    "visdrone": DatasetSpec(
        name="visdrone", title="VisDrone2019-DET", view="low-altitude oblique + nadir, Asian cities",
        covered=["person", "vehicle"], license="Research use only (non-commercial)",
        homepage="https://github.com/VisDrone/VisDrone-Dataset", convert=C.visdrone_det,
        download_url="https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-{split}.zip",
        manual="Auto-download works (train ~1.4 GB, val ~80 MB)."),
    "visdrone_vid": DatasetSpec(
        name="visdrone_vid", title="VisDrone2019-VID (video)", view="drone video, Asian cities",
        covered=["person", "vehicle"], license="Research use only (non-commercial)",
        homepage="https://github.com/VisDrone/VisDrone-Dataset", convert=C.visdrone_vid,
        manual="Download 'VisDrone2019-VID-train' from the GitHub page (Google Drive / Baidu links), unzip, "
               "point --src at the folder containing sequences/ and annotations/.",
        defaults={"every_n": 10}),
    "sdd": DatasetSpec(
        name="sdd", title="Stanford Drone Dataset", view="top-down campus video",
        covered=["person", "vehicle"], license="CC BY-NC-SA 3.0",
        homepage="https://cvgl.stanford.edu/projects/uav_data/", convert=C.stanford_drone,
        manual="Request/download the zip (~70 GB, or pick a few scenes), unzip so --src has videos/ and annotations/.",
        defaults={"every_n": 30}),
    "semantic_drone": DatasetSpec(
        name="semantic_drone", title="Semantic Drone Dataset (TU Graz)", view="nadir, 5–30 m over houses",
        covered=["person", "vehicle", "tree", "building", "safe_landing"],
        license="Research / non-commercial (see site)",
        homepage="https://www.tugraz.at/index.php?id=22387", convert=C.semantic_drone,
        manual="Kaggle: `kaggle datasets download -d bulentsiyah/semantic-drone-dataset` then unzip; "
               "--src must contain original_images/ and label_images_semantic/."),
    "uavid": DatasetSpec(
        name="uavid", title="UAVid", view="oblique 4K city video",
        covered=["person", "vehicle", "tree", "building"], license="CC BY-NC-SA 4.0",
        homepage="https://uavid.nl/", convert=C.uavid,
        manual="Register at uavid.nl, download uavid_v1.5 (train + val); pass uavid_train and uavid_val separately."),
    "aeroscapes": DatasetSpec(
        name="aeroscapes", title="Aeroscapes", view="drone scenes, mixed altitude",
        covered=["person", "vehicle", "drone", "building"], license="Research use",
        homepage="https://github.com/ishann/aeroscapes", convert=C.aeroscapes,
        manual="Download from the GitHub README link; --src must contain JPEGImages/ and SegmentationClass/."),
    "aot": DatasetSpec(
        name="aot", title="Amazon Airborne Object Tracking", view="air-to-air from a flying aircraft",
        covered=["bird", "drone"], license="CDLA-Permissive-1.0",
        homepage="https://registry.opendata.aws/airborne-object-tracking/", convert=C.aot,
        manual="Public S3, no account: `aws s3 sync --no-sign-request "
               "s3://airborne-obj-detection-challenge-training/part1/ImageSets/ aot/ImageSets/` then sync a few "
               "flight folders from part1/Images/<flight_id>/ (each is a few GB — start with 3–5 flights).",
        defaults={"every_n": 10}),
    "detfly": DatasetSpec(
        name="detfly", title="Det-Fly (drone-to-drone)", view="air-to-air, drone filming drones",
        covered=["drone"], license="Research use",
        homepage="https://github.com/Jake-WU/Det-Fly", convert=C.voc,
        manual="Download from the GitHub README link (Pascal VOC XML). --src is the extracted folder.",
        defaults={"prefix": "detfly", "class_map": {"drone": "drone", "uav": "drone"}}),
    "ttpla": DatasetSpec(
        name="ttpla", title="TTPLA (power lines)", view="aerial, power lines + towers",
        covered=["power_line"], license="Research use",
        homepage="https://github.com/R3ab/ttpla_dataset", convert=C.labelme,
        manual="Download from the GitHub README link (LabelMe JSON + images).",
        defaults={"prefix": "ttpla"}),
    "own_video": DatasetSpec(
        name="own_video", title="Your own drone footage (unlabeled)", view="whatever you filmed",
        covered=[], license="Yours", homepage="", convert=C.video_frames_only,
        manual="Put .mp4/.mov files in a folder and pass it as --src. Then run scripts/autolabel_video.py.",
        defaults={"every_n": 15}),
}
