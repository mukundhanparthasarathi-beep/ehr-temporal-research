# Development and GitHub workflow

## Environment and tests

Use Python 3.12. After approving package installation, each developer can create
an independent environment from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

For the original Windows environment snapshot, use `requirements-lock.txt`
instead. On this original laptop an existing environment is also available:

```powershell
& ..\..\work\.venv\Scripts\python.exe -m pytest -q
```

On Linux/macOS, create an environment with `python3.12 -m venv .venv`, then
use `.venv/bin/python` for the same pip and pytest commands. No activation is
required. See the root README for training and optional GPU setup.

Tests cover synthetic-data generation, leakage prevention, split separation,
model gradients and invariances, evaluation metrics, and the local Flask app.
The saved-model integration test requires completed experiment artifacts and
skips on a clean clone. CI does not run the full research benchmark.

CI installs CPU dependencies on its ephemeral GitHub runner, then executes
`python -m pytest -q`. The workflow uses read-only repository permissions and
runs for pull requests, pushes to `main`, and manual dispatch. Action usage follows
the official [checkout](https://github.com/actions/checkout) and
[setup-python](https://github.com/actions/setup-python) documentation.
The portable dependency ranges can resolve newer versions; record `pip freeze`
and the Git revision for each research run. The historical Windows lock file
is not a tested Linux lock file.

## First commit: review before committing

The setup initializes the local repository on `main` without staging or committing.
If initializing a separate copy, first run `git status`; only when it is not a
repository, run `git init -b main`.

Review candidate files and ignore rules before staging:

```powershell
git status --short --untracked-files=all
git status --short --ignored
```

Generated `results/`, local datasets, environments, credentials, and checkpoints
are ignored. The directories `src/data/` and `src/models/` contain source guidance
and must remain trackable. Reports and source files still need a content review;
ignore patterns cannot detect every secret or private datum. Review binary reports
visually before sharing them, and check for unexpectedly large files.

After approving the file set, stage and inspect it **before** the commit:

```powershell
git add .
git status
git diff --cached --stat
git diff --cached --check
git diff --cached
```

Only after the review is satisfactory:

```powershell
git commit -m "Set up collaborative research project"
```

## Private GitHub publication

After approving publication, use VS Code Source Control to publish the branch to
a **private** GitHub repository, or create an empty private repository on GitHub
and use the commands below with its actual URL. Do not initialize that remote
with another README or license when publishing this existing local repository.

```powershell
git remote -v
git remote add origin https://github.com/YOUR-OWNER/YOUR-REPOSITORY.git
git push -u origin main
```

If `origin` already points to the intended repository, skip `remote add`; if it
points somewhere else, inspect it before changing anything. No remote, GitHub
repository, collaborator invitations, or branch rules are created by local setup.

Invite the other two developers through repository settings using their actual
GitHub usernames. Give the team appropriate write access. Where available for
the repository plan, protect `main` with pull requests, at least one teammate's
approval, and the `Python 3.12 CPU tests` check after its first successful run.
Avoid force-pushing the shared branch.

## Daily workflow for three developers

1. Agree on a small issue and an owner. Divide work across data, modeling/training,
   and evaluation as useful, and coordinate edits to shared configs/interfaces.
2. Start with a clean working tree, update `main`, and create a feature branch:

   ```powershell
   git switch main
   git pull --ff-only
   git switch -c feature/short-description
   ```

3. Make focused changes and run the relevant tests, then the full lightweight suite.
   Keep private data out of fixtures and do not run experiments at import time.
4. Review and commit the selected changes, push the feature branch, and open a pull
   request. Describe behavior changes, validation, and scientific assumptions.
5. Have another team member review and wait for CI before merging. Coordinate
   conflicts rather than overwriting another developer's work.

New clones do not include generated results. Recreate them with the documented
experiment commands, or obtain explicitly approved artifacts through a separate
channel. Commit configs and provenance for research changes; keep each run's
outputs in a distinct local directory. Existing reports describe historical runs.
