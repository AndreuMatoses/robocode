"""The models of the study (``models.txt``), for the Python scripts."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL = "opus55"


@dataclass(frozen=True)
class StudyModel:
    """One row of ``models.txt``."""

    tag: str
    backend: str  # a file of experiments/conf/approach/backend
    provider: str  # "claude" or "codex"
    image: str  # "" for the default strict image
    account: str


def study_models() -> dict[str, StudyModel]:
    """All rows of ``models.txt``, by tag."""
    out = {}
    path = Path(__file__).resolve().with_name("models.txt")
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            row = StudyModel(*line.split(":"))
            out[row.tag] = row
    return out


def current_model() -> StudyModel:
    """The model of ``STUDY_MODEL``."""
    tag = os.environ.get("STUDY_MODEL") or DEFAULT_MODEL
    models = study_models()
    if tag not in models:
        raise SystemExit(f"STUDY_MODEL={tag}: models.txt has {', '.join(models)}")
    return models[tag]


def model_of_method(method: str) -> str:
    """The model tag of a method name, ``<tag>`` or ``<tag>-div<K>``."""
    return re.sub(r"-div\d+[a-z]*(-p\d+)?$", "", method)
