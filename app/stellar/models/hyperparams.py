"""The hyperparameter boxes shown first in the model status panel.

Values come from the model's *summary.json file(s) in the models folder (what the notebook recorded when it trained
the model). Only when a value is missing there does the app fall back to the loaded model itself.
"""

from __future__ import annotations

import json
from pathlib import Path

_MISSING = object()

# Dicts that usually hold the tuned values; they are searched before the rest of the file.
_PARAM_BLOCKS = {"best_parameters", "best_params", "hyperparameters", "hyper_parameters", "params", "parameters"}


# ---- Reading the summary files ---------------------------------------------------------------------------------

def _summary_files(model_dir: Path | None, spec) -> list[dict]:
    """Every <something>summary.json in the models folder that belongs to this model, best match first.

    A folder can hold more than one summary for the same model family (for example several XGBoost runs), so all of
    them are read, with `<key>_summary.json` first.
    """
    if model_dir is None or not Path(model_dir).is_dir():
        return []
    aliases = {spec.key.replace("_", ""), spec.key}
    if spec.key == "xgboost":
        aliases |= {"xgb"}
    found = []
    for path in Path(model_dir).iterdir():
        name = path.name.lower()
        if not (path.is_file() and name.endswith("summary.json")):
            continue
        squashed = name.replace("_", "").replace("-", "")
        if any(a.replace("_", "") in squashed for a in aliases):
            found.append(path)
    found.sort(key=lambda p: (p.name != spec.summary_file, p.name))
    out = []
    for path in found:
        try:
            data = json.loads(path.read_text())
            if isinstance(data, dict):
                out.append(data)
        except Exception:
            continue
    return out


def _matches(key: str, names: tuple[str, ...]) -> bool:
    """`C` matches `C`, `c` and `logisticregression__C` (a scikit-learn pipeline prefix)."""
    k = str(key).lower()
    return any(k == n or k.endswith("__" + n) for n in names)


def _search(obj, names: tuple[str, ...], blocks_only: bool, inside_block: bool = False):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if (inside_block or not blocks_only) and _matches(key, names) and not isinstance(value, (dict, list)):
                return value
        for key, value in obj.items():
            if isinstance(value, dict):
                hit = _search(value, names, blocks_only, inside_block or str(key).lower() in _PARAM_BLOCKS)
                if hit is not _MISSING:
                    return hit
    return _MISSING


def _lookup(sources: list[dict], names: tuple[str, ...]):
    """First value for any of `names`: the tuned-parameter blocks of every file first, then anywhere in the files."""
    for blocks_only in (True, False):
        for source in sources:
            hit = _search(source, names, blocks_only)
            if hit is not _MISSING:
                return hit
    return _MISSING


# ---- What to show for each model --------------------------------------------------------------------------------
# (label on the box, parameter names to look for, key on the loaded model for the fallback)
_SKLEARN = {
    "random_forest": [
        ("Trees", ("n_estimators", "trees", "n_trees"), "n_estimators"),
        ("Max depth", ("max_depth",), "max_depth"),
        ("Min leaf size", ("min_samples_leaf",), "min_samples_leaf"),
        ("Criterion", ("criterion",), "criterion"),
    ],
    "logistic_regression": [
        ("C (strength)", ("c",), "C"),
        ("Class weight", ("class_weight",), "class_weight"),
    ],
    "knn": [
        ("Neighbours (k)", ("n_neighbors", "k"), "n_neighbors"),
        ("Vote weights", ("weights",), "weights"),
        ("Distance", ("metric",), "metric"),
    ],
}
_XGBOOST = [
    ("Trees", ("n_estimators", "trees", "n_trees", "num_boost_round"), "n_estimators"),
    ("Max depth", ("max_depth",), "max_depth"),
    ("Subsample", ("subsample",), "subsample"),
    ("Learning rate", ("learning_rate", "eta", "lr"), "learning_rate"),
]
_MLP_WIDTH = ("width", "hidden_dim", "hidden_size", "hidden", "d_model")
_MLP_BLOCKS = ("n_blocks", "num_blocks", "blocks", "n_layers", "num_layers", "depth")
_MLP_LR = ("lr", "learning_rate")
_MLP_DROPOUT = ("dropout", "dropout_rate", "p_drop")


def _fmt(value, label: str = "") -> str:
    if value is None:
        return "Unlimited" if label == "Max depth" else "None"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return str(int(value)) if label.startswith("Trees") and value.is_integer() else str(value)
    return str(value)


def _from_model(params: dict, key: str):
    value = params.get(key, _MISSING)
    return value if not isinstance(value, (dict, list)) else _MISSING


def _boxes(wanted, sources: list[dict], fallback_params: dict) -> list[tuple[str, str]]:
    boxes = []
    for label, names, model_key in wanted:
        value = _lookup(sources, names)
        if value is _MISSING:  # not in any summary file: ask the loaded model
            value = _from_model(fallback_params, model_key)
            if value is None:  # an unset value on the model is not a real answer
                value = _MISSING
        if value is not _MISSING:
            boxes.append((label, _fmt(value, label)))
    return boxes


def _final_estimator(estimator):
    """A scikit-learn Pipeline hides the model in its last step."""
    steps = getattr(estimator, "steps", None)
    return steps[-1][1] if steps else estimator


def _mlp_boxes(sources: list[dict]) -> list[tuple[str, str]]:
    boxes = [("Architecture", "Residual")]
    width, blocks = _lookup(sources, _MLP_WIDTH), _lookup(sources, _MLP_BLOCKS)
    if width is not _MISSING and blocks is not _MISSING:
        boxes.append(("Capacity", f'{width} width x {blocks} depth',))
    elif width is not _MISSING:
        boxes.append(("Width", str(width)))
    elif blocks is not _MISSING:
        boxes.append(("Blocks", str(blocks)))
    for label, names in (("Learning rate", _MLP_LR), ("Dropout", _MLP_DROPOUT)):
        value = _lookup(sources, names)
        if value is not _MISSING:
            boxes.append((label, _fmt(value, label)))
    return boxes


def read(spec, backend, meta: dict, config: dict, model_dir: Path | None = None) -> list[tuple[str, str]]:
    """Return the (label, value) boxes for the model in `spec`. Never raises: falls back to the model's name."""
    found: list[tuple[str, str]] = []
    try:
        sources = _summary_files(model_dir, spec) or ([meta] if meta else [])
        if spec.kind == "mlp":
            found = _mlp_boxes(sources + ([config] if config else []))
        elif spec.kind == "xgboost":
            found = _boxes(_XGBOOST, sources, backend.classifier.get_params())
        elif spec.kind == "sklearn":
            found = _boxes(_SKLEARN.get(spec.key, []), sources, _final_estimator(backend.estimator).get_params())
    except Exception:
        found = []
    if not found:  # always at least one box
        found = [("Model type", {"sklearn": spec.tab, "xgboost": "Boosted trees", "mlp": "Residual MLP"}.get(spec.kind, spec.tab))]
    return found
