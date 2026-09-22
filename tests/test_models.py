import numpy as np
from sklearn.linear_model import Ridge

from mechcube.models import ridge_pipeline


def test_ridge_pipeline_uses_sklearn_and_predicts():
    x = np.arange(30, dtype=float).reshape(10, 3)
    y = np.arange(10, dtype=float)
    model = ridge_pipeline(alpha=0.5).fit(x, y)
    assert isinstance(model.named_steps["ridge"], Ridge)
    assert model.predict(x[:2]).shape == (2,)
