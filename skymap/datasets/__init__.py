"""
Real drone-view dataset ingestion.

Every public dataset labels only SOME of our 9 classes. Each converter writes
a YOLO-format folder plus a `source.json` manifest that records which classes
are fully annotated ("covered"). Downstream:

  scripts/complete_labels.py  — a teacher model fills in the uncovered classes
  scripts/build_mix.py        — merges synthetic + real into one training set
"""

from .registry import DATASETS, DatasetSpec

__all__ = ["DATASETS", "DatasetSpec"]
