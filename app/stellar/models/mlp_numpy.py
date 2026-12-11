"""The residual MLP from the notebook (Section 9), run with NumPy so PyTorch is not needed to use the app.

Architecture (notebook build_mlp), evaluated in eval mode:
    Linear -> [ResidualBlock] x n_blocks -> BatchNorm -> ReLU -> Linear -> softmax
    ResidualBlock(x) = x + Linear(Dropout(ReLU(BatchNorm(Linear(ReLU(BatchNorm(x)))))))
Dropout does nothing at inference, and BatchNorm uses its stored running statistics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BN_EPS = 1e-5  # PyTorch BatchNorm1d default


class MLPFormatError(ValueError):
    """The weights file does not look like the notebook's residual MLP."""


class NumpyResidualMLP:
    def __init__(self, tensors: dict[str, np.ndarray], scaler, n_classes: int):
        self.scaler = scaler
        self.t = {name: np.asarray(value, dtype=np.float32) for name, value in tensors.items()
                  if not name.endswith("num_batches_tracked")}

        # Residual blocks are the modules that own "<i>.block.0.weight"
        self.blocks = sorted(int(name.split(".")[0]) for name in self.t if name.endswith(".block.0.weight"))
        self.final_bn = (self.blocks[-1] if self.blocks else 0) + 1
        self.final_linear = self.final_bn + 3  # BatchNorm, ReLU, Dropout, then the output Linear

        for needed in ("0.weight", f"{self.final_bn}.running_mean", f"{self.final_linear}.weight"):
            if needed not in self.t:
                raise MLPFormatError(f"tensor '{needed}' not found in the weights file")
        if self.t[f"{self.final_linear}.weight"].shape[0] != n_classes:
            raise MLPFormatError("the output layer does not match the number of classes")

    # ---- layers ---------------------------------------------------------
    def _linear(self, x: np.ndarray, prefix: str) -> np.ndarray:
        return x @ self.t[f"{prefix}.weight"].T + self.t[f"{prefix}.bias"]

    def _batch_norm(self, x: np.ndarray, prefix: str) -> np.ndarray:
        t = self.t
        scale = t[f"{prefix}.weight"] / np.sqrt(t[f"{prefix}.running_var"] + BN_EPS)
        return (x - t[f"{prefix}.running_mean"]) * scale + t[f"{prefix}.bias"]

    @staticmethod
    def _relu(x: np.ndarray) -> np.ndarray:
        return np.maximum(x, 0.0)

    def logits(self, scaled: np.ndarray) -> np.ndarray:
        x = self._linear(scaled.astype(np.float32), "0")
        for i in self.blocks:
            h = self._relu(self._batch_norm(x, f"{i}.block.0"))
            h = self._linear(h, f"{i}.block.2")
            h = self._relu(self._batch_norm(h, f"{i}.block.3"))
            h = self._linear(h, f"{i}.block.6")
            x = x + h
        x = self._relu(self._batch_norm(x, str(self.final_bn)))
        return self._linear(x, str(self.final_linear))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Class probabilities (float64, rows sum to 1) for raw feature rows."""
        logits = self.logits(self.scaler.transform(X)).astype(np.float64)
        logits -= logits.max(axis=1, keepdims=True)  # numerical stability
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)
