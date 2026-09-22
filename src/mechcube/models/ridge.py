"""The matched scikit-learn Ridge predictor used after each representation."""

from __future__ import annotations

from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def ridge_pipeline(alpha: float = 1.0) -> Pipeline:
    """Create train-only feature scaling followed by scikit-learn Ridge."""
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))
