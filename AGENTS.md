# AGENTS.md — OpenCode Rules for This Repository

## Auto-Commit Workflow

After **every completed and verified change** in this repository, you (OpenCode) MUST:

1. Check `git status` before staging anything.
2. Confirm that **no secrets, browser profiles, virtualenvs, caches, runtime captures, or hand-history files** are staged or tracked. Never commit:
   - `venv/`
   - `__pycache__/`, `*.pyc`, `.pytest_cache/`
   - `brave_profile/`, `chrome_profile/` (cookies/sessions/local storage)
   - `bot/dom_snapshot.html`, `bot/dom_summary.json`
   - `storage/*.json` (keep `storage/.gitkeep` tracked)
   - `.env`, `*.log`
   - any other credentials, tokens, API keys, or private account data
3. Commit the change with a clean, conventional commit message using one of these prefixes:
   - `feat:` for a new feature or capability
   - `fix:` for a bug fix
   - `chore:` for maintenance, docs, tests, configuration, or refactoring
4. Push the commit to `origin main`:

   ```bash
   git push origin main
   ```

5. If no `origin` remote is configured or the push fails, do not force-push or rewrite history. Report the failure and the exact command(s) needed to configure or fix the remote.

**Never skip these steps silently.** A change is not considered finished until it is committed and pushed (or a push blocker is clearly reported).

## Verification

Run the relevant tests before committing. For this project, the default verification command is:

```bash
./venv/bin/python -m pytest -q
```

## Protected Runtime Files

- `.gitignore` must continue to exclude all paths listed above.
- If a new runtime artifact, credential file, or browser profile directory is added to the project, add it to `.gitignore` immediately and verify it with `git status --ignored`.
