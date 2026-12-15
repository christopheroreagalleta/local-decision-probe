"""Cabezas de decisión tipadas y calibradas en NumPy puro (sin scikit-learn).

Implementa:
- NearestCentroidHead (similitud coseno con temperatura)
- DualRidgeHead (closed-form kernel ridge sobre embeddings L2-normalizados)
- SoftmaxLinearHead (regresión logística multinomial con regularización L2 + clase balanceada opcional)
- TemperatureScaler (calibración ECE/NLL sobre el split `val`)
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    return matrix / (np.linalg.norm(matrix, axis=-1, keepdims=True) + 1e-9)


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(temperature, 1e-3)
    shifted = scaled - scaled.max(axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / (exp_vals.sum(axis=-1, keepdims=True) + 1e-12)


class NearestCentroidHead:
    def __init__(self) -> None:
        self.centroids: np.ndarray | None = None
        self.n_classes: int = 0

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, n_classes: int) -> NearestCentroidHead:
        self.n_classes = n_classes
        Xn = l2_normalize(X_train)
        self.centroids = np.vstack([
            l2_normalize(Xn[y_train == c].mean(axis=0, keepdims=True))
            for c in range(n_classes)
        ])
        return self

    def logits(self, X: np.ndarray) -> np.ndarray:
        assert self.centroids is not None
        return l2_normalize(X) @ self.centroids.T

    def cosine_margin(self, X: np.ndarray, y_true: np.ndarray) -> float:
        scores = self.logits(X)
        margins = []
        for i in range(len(y_true)):
            own = scores[i, y_true[i]]
            other = max(scores[i, c] for c in range(self.n_classes) if c != y_true[i])
            margins.append(float(own - other))
        return float(np.mean(margins))


class DualRidgeHead:
    def __init__(self, reg_lambda: float = 1.0) -> None:
        self.reg_lambda = reg_lambda
        self.X_support: np.ndarray | None = None
        self.alpha: np.ndarray | None = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, n_classes: int) -> DualRidgeHead:
        Xn = l2_normalize(X_train)
        Y_onehot = np.eye(n_classes, dtype=np.float32)[y_train]
        kernel = Xn @ Xn.T
        self.alpha = np.linalg.solve(kernel + self.reg_lambda * np.eye(kernel.shape[0]), Y_onehot)
        self.X_support = Xn
        return self

    def logits(self, X: np.ndarray) -> np.ndarray:
        assert self.X_support is not None and self.alpha is not None
        return (l2_normalize(X) @ self.X_support.T) @ self.alpha


class SoftmaxLinearHead:
    def __init__(self, l2_reg: float = 0.05, lr: float = 0.4, epochs: int = 350) -> None:
        self.l2_reg = l2_reg
        self.lr = lr
        self.epochs = epochs
        self.weights: np.ndarray | None = None
        self.bias: np.ndarray | None = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, n_classes: int) -> SoftmaxLinearHead:
        Xn = l2_normalize(X_train).astype(np.float64)
        n_samples, dim = Xn.shape
        Y_onehot = np.eye(n_classes, dtype=np.float64)[y_train]

        # Inverse-frequency class weighting for imbalanced binary/multi tasks
        counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
        class_w = n_samples / (n_classes * np.maximum(counts, 1.0))
        sample_w = class_w[y_train][:, None]

        W = np.zeros((dim, n_classes), dtype=np.float64)
        b = np.zeros((n_classes,), dtype=np.float64)

        for _ in range(self.epochs):
            probs = softmax(Xn @ W + b)
            diff = (probs - Y_onehot) * sample_w / n_samples
            grad_W = Xn.T @ diff + self.l2_reg * W
            grad_b = diff.sum(axis=0)
            W -= self.lr * grad_W
            b -= self.lr * grad_b

        self.weights = W.astype(np.float32)
        self.bias = b.astype(np.float32)
        return self

    def logits(self, X: np.ndarray) -> np.ndarray:
        assert self.weights is not None and self.bias is not None
        return l2_normalize(X) @ self.weights + self.bias


def fit_temperature(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    """Ajusta un escalar T > 0 minimizando Negative Log-Likelihood en el split `val`."""
    def nll(temp: float) -> float:
        probs = softmax(val_logits, temperature=temp)
        p_true = np.clip(probs[np.arange(len(val_y)), val_y], 1e-9, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded")
    return float(res.x)
