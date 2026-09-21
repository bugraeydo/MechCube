# Security and privacy audit

Audit date: 2026-09-21

## Scope

The complete staged repository was searched for credential patterns, private
keys, access tokens, passwords, API-key assignments, private URLs, usernames,
and absolute workstation paths. Generated caches and `.git/` metadata were not
treated as repository content.

## Findings and remediation

- No credentials, private keys, access tokens, passwords, API keys, or private
  repository URLs were found.
- One historical Tucker preprocessing script contained an author's former
  Windows data and output directories. Those literals were replaced with the
  configurable `MECHCUBE_LEGACY_DATA_ROOT`; the historical algorithm itself was
  not changed.
- The FE documentation contains `C:\SIMULIA\Commands\abaqus.bat` solely as a
  generic installation example. It contains no username or author-specific
  directory.
- Author names in `CITATION.cff` are intentional scholarly metadata, not
  account credentials.
- Mentions of Paper B, EFM, polar, and mixed-mode work occur only in explicit
  exclusion/provenance statements or in the preserved V4 tensorization
  limitation. No corresponding data, predictions, manuscript files, figures,
  or result packages are present.

## Repository controls

- `.env`, credential-like local files, IDE metadata, caches, model
  checkpoints, Abaqus outputs, and large numerical arrays are ignored.
- Primary scripts use repository-relative paths and/or documented environment
  variables.
- Large external artifacts are identified by logical path and SHA-256 in
  `manifests/checksums/data_checksums.csv`; the source files are not committed.
- A future public release requires a fresh secret/path scan and licensing
  review, as recorded in `PUBLIC_RELEASE_PLAN.md`.

Result: no secret or author-specific executable path remains in repository
content.
