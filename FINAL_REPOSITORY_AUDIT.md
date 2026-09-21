# Final repository audit

Audit date: 2026-09-21

## Scope and scientific isolation

- [x] Repository content is limited to the first MechCube/EAAI V4 manuscript
  evidence and its controlled validation materials.
- [x] No Paper B/EFM manuscript, supplement, figure, prediction, or data artifact
  was copied.
- [x] No unrelated unpublished project was copied.
- [x] Raw, Tucker, HDMR, EMPR-DAS, PCA, parameter-only, grouped/OOD, low-data,
  tensorization, efficiency, and representative FE materials have documented
  provenance.
- [x] Controlled EMPR-DAS is separated from the historical ones-support CNN
  implementation under `legacy/`.
- [x] Historical CNN and CP implementations are explicitly labeled as legacy
  and are not presented as the controlled benchmark.

## Data and result integrity

- [x] No large benchmark array, prediction array, model checkpoint, ODB, or
  temporary Abaqus job output is tracked.
- [x] Excluded reproducibility inputs have logical paths, sizes, descriptions,
  and SHA-256 checksums where feasible.
- [x] Stored final summary values were copied without numerical modification.
- [x] Lightweight regression tests compare the stored summaries with exact V4
  manuscript fixtures; they do not generate replacement predictions.
- [x] The manuscript copy differs from V4 only in the Data and code availability
  paragraph.

## Software, security, and portability

- [x] Primary code uses repository-relative or configurable paths.
- [x] No credential, private key, token, password, API key, or private URL is
  present.
- [x] No author-specific absolute Windows path remains in executable code.
- [x] Normal tests and CI exclude proprietary Abaqus execution.
- [x] Abaqus/Standard 2024 is documented as a separately installed proprietary
  dependency.
- [x] Python sources compile successfully.
- [x] Non-Abaqus pytest suite: 9 passed, 1 deselected.
- [x] Ruff checks pass for the maintained package, tests, and the lightweight
  manifest/table/figure reproduction entry points used by CI. The preserved
  controlled and legacy research scripts are syntax-checked but intentionally
  not mechanically reformatted during migration.
- [x] Stored tables and figure checksums reproduce from committed summaries.

## Git and hosting

- [x] Local Git repository uses branch `main`.
- [x] The repository is small enough for normal source-control use; exact size
  and file count are reported in the task handoff.
- [ ] Private GitHub remote created and verified. Blocked only by invalid local
  GitHub CLI authentication; the exact continuation commands are in
  `PRIVATE_REPOSITORY_SETUP_REPORT.md`.
- [x] No public repository, GitHub Pages site, GitHub Release, Zenodo deposit, or
  DOI was created.

Conclusion: the local repository is ready for private review and for a later
private push once GitHub authentication is restored. It is not yet approved for
public release; the remaining release gates are listed in
`PUBLIC_RELEASE_PLAN.md`.
