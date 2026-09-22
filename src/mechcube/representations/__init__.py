from typing import TYPE_CHECKING

from .empr import (
    EMPRPairProjector,
    empr_components,
    empr_components_hdmrlib,
    empr_components_vectorized,
)
from .hdmr import (
    HDMRPairProjector,
    hdmr_components,
    hdmr_components_hdmrlib,
    hdmr_components_vectorized,
)
from .raw import raw_features
from .tucker import TrainingTucker

if TYPE_CHECKING:
    from .pca import TrainingPCA


def __getattr__(name: str):
    """Load the scikit-learn PCA wrapper only when it is requested."""
    if name == "TrainingPCA":
        from .pca import TrainingPCA

        return TrainingPCA
    raise AttributeError(name)


__all__ = [
    "EMPRPairProjector",
    "HDMRPairProjector",
    "TrainingPCA",
    "TrainingTucker",
    "empr_components",
    "empr_components_hdmrlib",
    "empr_components_vectorized",
    "hdmr_components",
    "hdmr_components_hdmrlib",
    "hdmr_components_vectorized",
    "raw_features",
]
