# Private repository setup report

Audit date: 2026-09-21

| Item | Status |
|---|---|
| GitHub owner | `bugraeydo` |
| Repository name | `MechCube` |
| Visibility | **PRIVATE**, verified with the GitHub API |
| Local repository | `MechCube_repository` |
| Default branch | `main` |
| Latest commit | Resolve authoritatively with `git rev-parse HEAD` (a commit cannot embed its own final hash) |
| Local CI-equivalent checks | Passed; see `FINAL_REPOSITORY_AUDIT.md` |
| Remote GitHub Actions | Triggered by the initial push; inspect with `gh run list --repo bugraeydo/MechCube` |

The repository was created under the authenticated personal account
`bugraeydo`, not under an organization. The `main` branch was pushed to the
`origin` remote and GitHub reported the repository visibility as `PRIVATE`.
Nothing was made public.

To re-check the hosting state from the repository root:

```powershell
gh repo view bugraeydo/MechCube --json nameWithOwner,visibility,defaultBranchRef
gh run list --repo bugraeydo/MechCube
```

The first command must continue to report `PRIVATE` before authorized access is granted.
GitHub Pages, Releases, and Zenodo integration must remain disabled during peer
review.
