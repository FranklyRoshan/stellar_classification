"""Results printed in main.ipynb (Sections 10.7, 10.8, 14.1, 14.2, 14.3), shown on the About section."""

from __future__ import annotations

import pandas as pd

TEST_ROWS, TRAIN_ROWS = 19_999, 79_994

LEADERBOARD = pd.DataFrame(
    {
        "Model": ["Random Forest", "XGBoost", "Residual MLP", "KNN", "Logistic Regression"],
        "Features": ["Set B", "Set C", "Set B", "Set B", "Set C"],
        "Accuracy": [0.9801, 0.9775, 0.9722, 0.9685, 0.9675],
        "Macro F1": [0.9769, 0.9742, 0.9686, 0.9635, 0.9623],
        "Macro ROC-AUC": [0.9969, 0.9970, 0.9960, 0.9843, 0.9893],
    }
)

PER_CLASS = pd.DataFrame(
    {
        "Class": ["GALAXY", "QSO", "STAR"],
        "Precision": [0.979, 0.964, 0.996],
        "Recall": [0.987, 0.935, 0.999],
        "F1": [0.983, 0.950, 0.998],
        "Test rows": [11889, 3792, 4318],
    }
)

# Permutation importance: drop in macro-F1 when the feature is shuffled
IMPORTANCE = pd.DataFrame(
    {
        "Feature": ["redshift", "u_g", "g_r", "r_i", "g", "z", "r", "u", "i_z", "i"],
        "Importance": [0.5664, 0.0297, 0.0172, 0.0086, 0.0044, 0.0004, 0.0004, 0.0003, 0.0003, -0.0001],
    }
)


def results_for(model_name: str) -> dict | None:
    """The leaderboard row of one model (by its notebook name), or None."""
    rows = LEADERBOARD[LEADERBOARD["Model"] == model_name]
    return None if rows.empty else rows.iloc[0].to_dict()


BEST_MODEL = LEADERBOARD.loc[LEADERBOARD["Macro F1"].idxmax(), "Model"]
