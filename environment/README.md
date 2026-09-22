# Environment

`environment.yml` is the preferred reproducible environment. `requirements.txt` supports a pip-only installation. Abaqus is intentionally absent: its Python runtime and solver are proprietary and must be installed separately for `fe_validation/`.

The decomposition reference is pinned to the HDMRLib 1.0.0 distribution. The experiment checkout reports `hdmrlib.__version__ = "0.1.2"`, but its project metadata and NumPy backend match distribution 1.0.0 exactly; the older PyPI 0.1.2 wheel does not. TensorLy 0.9.0 provides tensor algebra in the readable Tucker API; scikit-learn provides PCA and Ridge. PyTorch is optional (`pip install -e ".[legacy-cnn]"`) because it is used only by historical CNN code. Abaqus/Standard 2024 remains a separate licensed requirement for the representative FE campaign.
