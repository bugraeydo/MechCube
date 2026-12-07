# Data inventory and inclusion decision

The source audit covered the complete first-paper working tree plus the frozen V4 and final representative FE-validation directories. The working tree also contains Paper B/polar studies and unrelated projects; those are outside this repository.

| Data class | Observed form/scale | Purpose | Redistribution status | Required for paper audit? | Repository decision |
|---|---|---|---|---|---|
| Canonical manifest | CSV, 160,193,329 bytes, 122,339 rows | Cross-representation alignment, labels, provenance | Not yet cleared; contains local lineage paths | Full reruns only | Exclude; track schema, sanitized validation summary, and SHA-256 |
| Controlled raw fields | Two NPY files, 319,910,048 and 326,040,128 bytes | Raw/Tucker/HDMR/EMPR/PCA reruns | Not yet cleared | Full ML reruns | Exclude; checksum and expected layout documented |
| Historical combined representations | Raw 645,950,048 bytes; four packed decompositions 322,975,088 bytes each | Historical provenance and alignment | Not yet cleared | Not needed for stored-summary audit | Exclude and checksum |
| Labels | Five NPY files, 978,840 bytes each | Historical alignment verification | Not yet cleared | Full reruns/legacy audit | Exclude and checksum |
| Split archives | NPZ, approximately 0.67--1.41 MB each; sample assignment CSVs about 16 MB each | Exact grouped/OOD sample indices | Not yet cleared | Full reruns | Exclude sample-level artifacts; include family-level fold assignment and checksums |
| Per-sample predictions | Confirmatory, low-data, and geometry-OOD NPZ files | Bootstrap, tail, macro aggregation | Not yet cleared | Exact post-processing, not headline-value regression checks | Exclude; track checksums and schemas in result JSONs |
| Small result summaries | JSON/CSV, generally under 250 KB | Audit manuscript values | Derived, private-review use | Yes | Track |
| Publication figures | Four PNGs, about 1.2 MB total | Reproduce V4 figures 5--8 | Derived, private-review use | Yes | Track |
| Representative FE summaries | CSV/JSON, under 100 KB each | Mesh/contour audit | Derived, private-review use | Yes | Track |
| Abaqus solver outputs | ODB/INP/DAT/MSG/STA/COM/PRT; campaign archive hundreds of MB | Full FE rerun provenance | Abaqus/provenance and redistribution review required | No for summary audit; yes for deep forensic rerun | Exclude; regenerate under `fe_validation/work/` where permitted |
| Model checkpoints/caches | PT/PTH/CKPT/joblib and temporary arrays | Historical training state | Not assessed | No | Exclude |
| Paper B/polar/mixed-mode data | NPY/NPZ/ODB/results under separate research branches | Engineering Fracture Mechanics / Paper B | Out of scope | No | Exclude categorically |

No replacement predictions were generated. The tracked numerical files are copies of small authoritative summaries or explicit regression fixtures transcribed from V4.

The external-data checksum catalog is `manifests/checksums/data_checksums.csv`. A future Zenodo or equivalent deposit can mirror the documented `external/` logical layout without restructuring this code repository, subject to licensing and institutional approval.


For the JBSMSE submission, see [the proposed Zenodo dataset plan](docs/ZENODO_DATASET_PLAN.md). The existing inventory and original-file hashes are historical evidence; newly sanitized or repackaged artifacts require their own checksums.
