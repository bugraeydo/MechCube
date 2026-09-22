import numpy as np
from sklearn.decomposition import PCA

from mechcube.representations import TrainingPCA


def test_training_pca_wraps_sklearn():
    rng = np.random.default_rng(19)
    x = rng.normal(size=(12, 20))
    model = TrainingPCA(components=5).fit(x)
    assert isinstance(model.model_, PCA)
    assert model.transform(x[:3]).shape == (3, 5)
