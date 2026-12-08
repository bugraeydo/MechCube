from pathlib import Path

from mechcube.utils.dataset_paths import resolve_manifest, resolve_raw, resolve_split


def touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


def test_public_flat_layout(tmp_path):
    root = tmp_path / "repo"
    data = tmp_path / "dataset"
    manifest = touch(data / "mechcube_manifest.csv")
    assert resolve_manifest(root, data) == manifest
    noholes = touch(data / "mechcube_raw_noholes.npy")
    holes = touch(data / "mechcube_raw_holes.npy")
    assert resolve_raw(data, holes=False) == noholes
    assert resolve_raw(data, holes=True) == holes
    split = touch(data / "splits" / "low_data" / "grouped_load_family_seed42.npz")
    assert resolve_split(root, data, split.name) == split


def test_historical_layout(tmp_path):
    root = tmp_path / "repo"
    data = root / "data_external"
    manifest = touch(root / "manifests" / "canonical_manifest.csv")
    noholes = touch(data / "More_3cases_rawdata_combined.npy")
    holes = touch(data / "All_Holes_3cases_rawdata_combined.npy")
    split = touch(root / "splits" / "grouped_load_family_seed42.npz")
    assert resolve_manifest(root, data) == manifest
    assert resolve_raw(data, holes=False) == noholes
    assert resolve_raw(data, holes=True) == holes
    assert resolve_split(root, data, split.name) == split


def test_nested_public_layout(tmp_path):
    root = tmp_path / "repo"
    data = tmp_path / "dataset"
    manifest = touch(data / "manifests" / "mechcube_manifest.csv")
    raw = touch(data / "raw" / "mechcube_raw_holes.npy")
    angle = touch(data / "splits" / "angle_ood" / "ood_angle_extrapolation.npz")
    geometry = touch(data / "splits" / "geometry_logo" / "ood_geometry_holes_ec_seed42.npz")
    assert resolve_manifest(root, data) == manifest
    assert resolve_raw(data, holes=True) == raw
    assert resolve_split(root, data, angle.name) == angle
    assert resolve_split(root, data, f"geometry_logo/{geometry.name}") == geometry
