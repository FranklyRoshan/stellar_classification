"""Finding the models folder, checking what is available, and loading a model."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import NamedTuple

import joblib
import numpy as np
import streamlit as st

from ..config import CLASS_META, DEFAULT_CLASS_NAMES, ROOT
from .backends import SklearnBackend, XGBoostBackend
from .classifier import Classifier
from .mlp_numpy import NumpyResidualMLP
from .specs import BY_TAB, SPECS, ModelSpec


class Unavailable(NamedTuple):
    reason: str
    fix: str


def find_model_dir() -> Path | None:
    """The first folder that holds any of the model files: ./models, then ./artifacts/models."""
    env = os.environ.get("STELLAR_MODEL_DIR")
    bases = [ROOT, Path.cwd(), ROOT.parent]
    candidates = [Path(env)] if env else []
    for sub in ("models", "artifacts/models"):
        candidates += [base / sub for base in bases]
    for folder in candidates:
        if any((folder / spec.files[0]).is_file() for spec in SPECS):
            return folder
    return None


def check_available(name: str, model_dir: Path) -> Unavailable | None:
    """Why this model cannot be used right now, or None when it is ready."""
    spec = BY_TAB[name]
    missing = [f for f in spec.files if not (model_dir / f).is_file()]
    if missing:
        return Unavailable(
            f"These files were not found in the models folder: {', '.join(missing)}.",
            "Copy them from the notebook's models folder next to app.py, then reload the page.",
        )
    if spec.package and importlib.util.find_spec(spec.package) is None:
        return Unavailable(
            f"The Python package '{spec.package}' is not installed in this environment.",
            f"Run  python -m pip install {spec.package}  and restart the app.",
        )
    return None


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def _sklearn_backend(spec: ModelSpec, folder: Path, meta: dict, class_names: list[str]):
    estimator = joblib.load(folder / spec.files[0])
    weights = None
    # KNN only: the notebook keeps the prior correction when it improved the out-of-fold macro-F1
    if str(meta.get("decision_rule", "")).lower().startswith("prior"):
        raw = meta.get("class_weights_for_prior_correction") or {}
        weights = np.array([float(raw[str(i)]) for i in range(len(class_names))])
    return SklearnBackend(estimator, weights)


def _xgboost_backend(spec: ModelSpec, folder: Path, meta: dict, class_names: list[str]):
    from xgboost import XGBClassifier

    classifier = XGBClassifier()
    classifier.load_model(str(folder / spec.files[0]))
    return XGBoostBackend(classifier)


def _mlp_backend(spec: ModelSpec, folder: Path, meta: dict, class_names: list[str]):
    from safetensors.numpy import load_file

    tensors = load_file(str(folder / spec.files[0]))
    scaler = joblib.load(folder / spec.files[1])
    return NumpyResidualMLP(tensors, scaler, n_classes=len(class_names))


_BACKENDS = {"sklearn": _sklearn_backend, "xgboost": _xgboost_backend, "mlp": _mlp_backend}


@st.cache_resource(show_spinner=False)  # the skeleton covers the first load, so no loading text
def load_classifier(name: str, model_dir: str) -> Classifier:
    spec, folder = BY_TAB[name], Path(model_dir)

    meta = _read_json(folder / spec.summary_file)
    config = _read_json(folder / "mlp_config.json") if spec.kind == "mlp" else {}

    features = list(config.get("features") or meta.get("features") or spec.fallback_features)
    class_names = list(config.get("class_names") or meta.get("class_names") or DEFAULT_CLASS_NAMES)
    if set(class_names) != set(CLASS_META):
        class_names = list(DEFAULT_CLASS_NAMES)

    backend = _BACKENDS[spec.kind](spec, folder, meta, class_names)
    return Classifier(spec=spec, backend=backend, features=features, class_names=class_names, meta=meta, model_dir=folder, config=config)
