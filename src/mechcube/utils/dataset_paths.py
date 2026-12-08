"""Resolve the public dataset layout without changing numerical protocols."""

from pathlib import Path


def _first_file(*candidates: Path) -> Path:
    """Prefer the first existing file; retain a useful path if data are absent."""
    return next((path for path in candidates if path.is_file()), candidates[0])


def resolve_manifest(root: Path, data_root: Path) -> Path:
    return _first_file(
        data_root / "mechcube_manifest.csv",
        data_root / "manifests" / "mechcube_manifest.csv",
        root / "manifests" / "canonical_manifest.csv",
        data_root / "canonical_manifest.csv",
    )


def resolve_raw(data_root: Path, *, holes: bool) -> Path:
    public = "mechcube_raw_holes.npy" if holes else "mechcube_raw_noholes.npy"
    historical = (
        "All_Holes_3cases_rawdata_combined.npy" if holes
        else "More_3cases_rawdata_combined.npy"
    )
    return _first_file(
        data_root / public,
        data_root / "raw" / public,
        data_root / historical,
        data_root / "raw" / historical,
    )


def resolve_split(root: Path, data_root: Path, relative: str) -> Path:
    path = Path(relative)
    candidates = [
        data_root / "splits" / path,
        data_root / path,
        root / "splits" / path,
    ]
    if path.name == "grouped_load_family_seed42.npz":
        candidates.extend([
            data_root / "splits" / "low_data" / path.name,
            data_root / "low_data" / path.name,
        ])
    if path.name == "ood_angle_extrapolation.npz":
        candidates.extend([
            data_root / "splits" / "angle_ood" / path.name,
            data_root / "angle_ood" / path.name,
        ])
    return _first_file(*candidates)
