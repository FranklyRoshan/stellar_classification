"""One loaded model, wherever it came from, behind a single interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ..features import derive, inputs_for
from ..notebook_results import BEST_MODEL, results_for
from .hyperparams import read as read_hyperparameters
from .specs import ModelSpec


@dataclass
class Classifier:
    spec: ModelSpec
    backend: Any              # has predict_proba(X: DataFrame) -> array in class-index order
    features: list[str]       # exact columns the model was trained on, in order
    class_names: list[str]
    meta: dict                # the model's summary JSON (may be empty)
    model_dir: Path
    config: dict | None = None  # mlp_config.json (MLP only)

    @property
    def name(self) -> str:
        return self.spec.tab

    @property
    def inputs(self) -> list[str]:
        """Raw columns a user has to provide (always u, g, r, i, z and redshift; plus alpha and delta for some models)."""
        return inputs_for(self.features)

    @property
    def uses_sky_position(self) -> bool:
        return "alpha" in self.inputs or "delta" in self.inputs

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        """df needs the columns in self.inputs. Returns one probability column per class."""
        X = derive(df[self.inputs])[self.features]
        proba = self.backend.predict_proba(X)
        return pd.DataFrame(proba, columns=self.class_names, index=df.index)

    def facts(self) -> dict:
        """Values for the model card."""
        results = results_for(self.spec.results_name)
        feature_set = str(self.meta.get("feature_set", "")).split("_")[0]
        total_bytes = sum((self.model_dir / f).stat().st_size for f in self.spec.files if (self.model_dir / f).is_file())
        return {
            "name": self.name,
            "file": self.spec.files[0],
            "size_mb": total_bytes / 1e6,
            "f1": f"{results['Macro F1']:.4f}" if results else "n/a",
            "accuracy": f"{results['Accuracy']:.4f}" if results else "n/a",
            "roc_auc": f"{results['Macro ROC-AUC']:.4f}" if results else "n/a",
            "blurb": self.spec.blurb,
            "n_inputs": len(self.inputs),
            "features": len(self.features),
            "hyperparams": read_hyperparameters(self.spec, self.backend, self.meta, self.config or {}, self.model_dir),
            "feature_set": feature_set if feature_set in {"A", "B", "C"} else "",
            "best": self.spec.results_name == BEST_MODEL,
            "tuned": self.spec.tuned,
            "inputs": self.inputs,
        }

    def sklearn_mismatch(self) -> tuple[str, str] | None:
        """(trained_with, running) when the scikit-learn versions differ, otherwise None."""
        import sklearn

        trained = self.meta.get("scikit_learn_version")
        if trained and trained != sklearn.__version__:
            return trained, sklearn.__version__
        return None
