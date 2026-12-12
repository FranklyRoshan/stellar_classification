"""The five models, in tab order (Random Forest, XGBoost, MLP, KNN, Logistic Regression). Feature lists are fallbacks: the real ones are read from each model's summary JSON."""

from __future__ import annotations

from dataclasses import dataclass

from ..config import COLOR_COLS, RAW_BANDS

# Notebook Section 7.2: ML sets use raw magnitudes, DL sets use the low-collinearity representation
ML_B = [*RAW_BANDS, *COLOR_COLS, "redshift"]
ML_C = [*ML_B, "alpha", "delta"]
DL_B = ["r", *COLOR_COLS, "redshift_symlog"]
DL_C = [*DL_B, "alpha_sin", "alpha_cos", "delta"]


@dataclass(frozen=True)
class ModelSpec:
    tab: str                       # label on the tab
    key: str                       # file prefix, e.g. "random_forest" -> random_forest_summary.json
    kind: str                      # "sklearn", "xgboost" or "mlp"
    files: tuple[str, ...]         # every file that must exist in the models folder
    results_name: str              # row name in notebook_results.LEADERBOARD
    fallback_features: tuple[str, ...]
    blurb: str = ""                 # one plain-language sentence about how the model works
    package: str | None = None     # extra pip package needed to run it
    tuned: bool = False            # shows the "Hyperparameter-tuned model" pill on the model card

    @property
    def summary_file(self) -> str:
        return f"{self.key}_summary.json"


SPECS = [
    ModelSpec("Random Forest", "random_forest", "sklearn", ("random_forest.joblib",), "Random Forest", tuple(ML_B),
              blurb="500 decision trees that each vote on the class. The most common vote wins.", tuned=True),
    ModelSpec("XGBoost", "xgboost", "xgboost", ("xgboost_model.json",), "XGBoost", tuple(ML_C), package="xgboost",
              blurb="Boosted decision trees: each new tree is trained to correct the mistakes of the trees before it."),
    ModelSpec("MLP", "mlp", "mlp", ("mlp_residual.safetensors", "mlp_scaler.joblib", "mlp_config.json"),
              "Residual MLP", tuple(DL_B), package="safetensors",
              blurb="A small neural network that learns patterns in the scaled colours and redshift."),
    ModelSpec("KNN", "knn", "sklearn", ("knn.joblib",), "KNN", tuple(DL_B),
              blurb="Finds the most similar known objects and lets them vote on the class."),
    ModelSpec("Logistic Regression", "logistic_regression", "sklearn", ("logistic_regression.joblib",),
              "Logistic Regression", tuple(DL_C),
              blurb="A simple model that weighs each input and turns the total into class probabilities."),
]

BY_TAB = {spec.tab: spec for spec in SPECS}
TAB_ORDER = [spec.tab for spec in SPECS]
DEFAULT_MODEL = "Random Forest"  # the best model in the notebook, preloaded by default
