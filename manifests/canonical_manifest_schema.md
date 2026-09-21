# Canonical manifest schema

| Column group | Fields | Meaning |
|---|---|---|
| Identity | `sample_id`, `load_family_id`, `case_id` | Unique sample, grouped physical family, and parameterized case. |
| Geometry | `geometry`, `has_holes`, `angle_deg`, `load_mpa`, `crack_length_mm`, `crack_tip` | Physical/design metadata. Internal length is half-length; active IC tip is LeftCircle. |
| Labels | `K1_contour_1` ... `K1_contour_4`, `K1_target` | Archived contours; target is contour 1. |
| Alignment | `raw_index`, `tucker_index`, `cp_index`, `hdmr_index`, `empr_index` | Representation-specific source indices. |
| Source files | `raw_source_group`, `raw_file`, decomposition-map files, K1 source fields | Historical lineage. Local paths must be treated as private provenance. |
| FE availability | `odb_available`, `odb_count`, `odb_path`, coordinate/ROI/mesh fields | Partial historical FE recoverability. |

Expected row and unique-ID counts are both 122,339. The tracked validation report confirms exact sample-set alignment across Raw, Tucker, CP, HDMR, and EMPR.

