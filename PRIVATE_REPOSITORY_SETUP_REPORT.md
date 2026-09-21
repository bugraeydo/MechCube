# Private repository setup report

Audit date: 2026-09-21

| Item | Status |
|---|---|
| GitHub owner detected by `gh` | `NeoFoldAI` |
| Repository name | `MechCube` |
| Visibility | Intended **private**; remote repository not created because GitHub authentication is invalid |
| Local repository | `MechCube_repository` |
| Default branch | `main` |
| Latest commit | Resolve authoritatively with `git rev-parse HEAD` (a commit cannot embed its own final hash) |
| Local CI-equivalent checks | Passed; see `FINAL_REPOSITORY_AUDIT.md` |
| Remote GitHub Actions | Not run because no remote repository was created or pushed |

The GitHub CLI found the active personal account `NeoFoldAI`, but its keyring
token was invalid. No organization repository was created, no remote URL was
written, and nothing was made public.

After authenticating, run from the repository root:

```powershell
gh auth login -h github.com
gh repo create MechCube --private --source . --remote origin --push
gh repo view --json nameWithOwner,visibility,defaultBranchRef
```

The final command must report `PRIVATE` before reviewer access is granted.
GitHub Pages, Releases, and Zenodo integration must remain disabled during peer
review.
