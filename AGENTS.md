# CARWatch agent guidance

CARWatch reconstructs registration-aware saliva sampling studies. Select the
relevant repository skill before modifying code or analysing data:

- `skills/carwatch-study-workflow/SKILL.md`: raw logs, registrations,
  conversion reports, manual diaries, and canonical Study Results.
- `skills/carwatch-saliva-analysis/SKILL.md`: laboratory merging, compliance,
  saliva features, and quality-control plots.
- `skills/carwatch-package-development/SKILL.md`: package architecture,
  invariants, tests, documentation, and public API changes.

Read the selected skill fully. Read its linked reference before the task it
names. For package changes, also read `carwatch-package-development`.

## Repository

The package `carwatch` lives in `src/carwatch`, tests in `tests`, notebooks in `examples`, sphinx-gallery scripts in
`examples/gallery`, documentation in `docs`, and helper scripts in `tools`.

## Package contracts

Non-negotiable:

- Raw events are immutable evidence; use conversion decisions for corrections.
- Sample IDs and filenames are opaque audit values. Do not infer protocol
  structure from their spelling.
- Complete Study Results are wide with participant index and day/sample/variable
  column levels. `simple=True` is display-only.
- Preserve registration, study-name, sample-position, timing, and source
  provenance through transformations.
- An issue ID can change when an upstream correction is applied; a submitted
  decision must not depend on its issue being reproduced.
- A conversion step that applies a decision must call
  `report.mark_handled(...)`; otherwise the decision is reported as not applied.

## Data protection

- This is a public repository (`carwatch-tools/carwatch-python`).
- `playground/` and `_debug/` are git-ignored and may hold real study data. Nothing from them may go into commits,
  tests, docs, PRs, issues, or `HANDOFF.md`.
- Use synthetic data from `carwatch.example_data` for tests and examples.

## Environment

- Use the existing `.venv` of the main checkout (Python 3.11). The package supports Python >= 3.10; CI tests 3.10
  and 3.11.
- Run every tool through uv without syncing: `uv run --no-sync <command>`. This also applies where `README.md` shows
  `uv sync` and `uv run`, which describe a fresh clone.
- Do not create new environments, do not use `pip install`, and never run a plain `uv sync`: it can remove
  undeclared packages or replace the shared editable install.
- Ask before changing dependencies.
- `uv.lock` is tracked although `.gitignore` lists it. A version bump changes it, so commit it together with
  `pyproject.toml`, `src/carwatch/__init__.py`, and `CITATION.cff`. Check the diff after
  any re-lock: a newer uv can rewrite unrelated entries. Do not commit such changes unasked.
- `poe version <version>` (or `poe version --bump <part>`) calls `uv version`, which rewrites `pyproject.toml` and
  re-locks `uv.lock`, and then updates `src/carwatch/__init__.py` and `CITATION.cff`. Without arguments it only prints
  the version. It does not update `date-released` in `CITATION.cff` or `CHANGELOG.md`. `uv version` syncs the
  environment unless `UV_NO_SYNC=1` is set, so run it as `UV_NO_SYNC=1 uv run --no-sync poe version ...`.

### Git worktrees

A git worktree has no `.venv` of its own. Use the main checkout's environment and put the worktree's sources first on
the import path, otherwise the editable install imports the main checkout's code. Shell state does not persist between
tool calls, so prefix **every** command with all three variables in the same call:

```bash
export UV_PROJECT_ENVIRONMENT="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/.venv" \
  UV_NO_SYNC=1 PYTHONPATH="$(git rev-parse --show-toplevel)/src" && \
  uv run --no-sync poe ci_check
```

- Never omit a variable. Without `UV_PROJECT_ENVIRONMENT`, uv creates a new `.venv` in the worktree. Without
  `UV_NO_SYNC=1`, nested uv calls can sync, re-point the main environment's editable install at the worktree, and
  change installed packages. Without `PYTHONPATH`, the main checkout's code is imported.
- Never run `uv sync` or `uv add` in a worktree: with `UV_PROJECT_ENVIRONMENT` set they modify the main checkout's
  environment. `uv lock` only writes `uv.lock` and is safe.
- Dependency changes in a worktree (after asking): edit `pyproject.toml`, run `uv lock`, and tell the user to sync the
  main checkout after the merge.
- Verify the setup: `uv run --no-sync python -c "import carwatch; print(carwatch.__file__)"` (with the variables
  above) must print a path inside the worktree, and no `.venv` may appear in the worktree.

### Main checkout

The main checkout may hold the user's uncommitted work (for example notebooks). Never stash, reset, check out, or
commit it.

## Commands

In a worktree, run each command with the variable prefix from "Git worktrees".

- Targeted tests first: `uv run --no-sync pytest tests/<file>`
- Full test suite with coverage: `uv run --no-sync poe test`
- Format (also applies Ruff's safe fixes, `src` only): `uv run --no-sync poe format`
- Lint (`src` only, fixes files in place): `uv run --no-sync poe lint`
- Format and lint check as in CI, without changing files: `uv run --no-sync poe ci_check`
- Clean documentation build (runs the gallery examples): `TMPDIR="$(mktemp -d)" uv run --no-sync poe docs_clean`. The
  gallery scripts overwrite fixed paths below the temporary directory, so each build needs its own `TMPDIR`, set in the
  same call (as the prefix in a worktree).

`ci_check` covers only `src`. CI runs `ci_check` and `test`, but does not build the docs, so run `docs_clean` after
changes to docstrings, `docs`, or `examples/gallery`.

Before finishing a task, run the relevant tests and `poe ci_check`, and report what you ran and the result.

## Code style and tests

- Format and lint with Ruff using its default rules (line length 88); the repository has no Ruff configuration. Do not
  add other formatters or linters. Do not reformat files you are not otherwise changing (some files in `tests` are not
  Ruff-formatted).
- Write NumPy-style docstrings for public functions, classes, and methods; the docs render them with `numpydoc`. Ruff
  does not check this.
- Use type hints for public APIs and keep the code valid on Python 3.10.
- Add or update tests in `tests` for every behavior change. A regression test must fail without the fix.
- Quantify any numerical or scientific result change with a small reproducible before/after example, pin the new
  results in tests, and explicitly flag the change to the user.
- Record user-facing changes and changes to numerical or scientific results in `CHANGELOG.md` under "Unreleased" (add
  the section if it is missing).

## Handoff between agents

- The implementing worker who owns the worktree maintains `HANDOFF.md` in its root (it is git-ignored, never commit
  it). Read-only reviewers may read it but do not write it.
- If it exists when you start, read it first and continue from there.
- Update it after each meaningful step and before you stop for any reason (finished, blocked, usage or rate
  limit): goal, what is done, what is open, decisions made and why, commands/tests run with results, next step.
- If you learn something that holds for the whole repository, propose an addition to `AGENTS.md` in your final
  report instead of editing it.

## Lanes

Every change goes through one of three lanes. When in doubt, take the stricter lane.

- **Direct to main:** only documentation, typos, comments outside `src`/`tests`, `AGENTS.md`, and `CHANGELOG.md`;
  no code in `src` or `tests` (code always goes through a PR), no dependency changes. The orchestrator shows the diff
  and pushes to `main` only after explicit user approval.
- **Small PR:** a local change (roughly <= 3 files and <= 150 changed lines) with no change to the public API,
  dependencies, or numerical/scientific results. Draft PR, one reviewer, at most 3 review rounds.
- **Full PR:** everything else, in particular public API changes, changes to numerical or scientific results,
  dependency changes, and new algorithms. Draft PR, reviewer, and the change is explicitly flagged to the user.

## Git and pull requests

- Work only on your own feature branch (in a worktree). Never commit to, push to, or rebase `main`, except for a
  direct-to-main lane change that the user explicitly approved.
- Commit in logical chunks with imperative commit messages.
- Push your branch and open a pull request only when told to. Then use `git push -u origin <branch>` and
  `gh pr create --draft`; the PR description lists what changed and why, tests run with results, and open questions.
- Commits, PRs, issues, and test data must contain no participant data, internal study results, or unpublished paper
  names (see "Data protection").
- Never merge PRs, mark them ready for review, force-push, or delete remote branches.
- Never commit generated files (`coverage.xml`, `.coverage`, `build`, `dist`, `docs/_build`, `docs/auto_examples`,
  `.ipynb_checkpoints`) or `HANDOFF.md`.
- Stage explicit paths instead of using `git add -A`; check `git show --stat`.
- Before pushing, inspect the complete outgoing diff and all commit messages (`git log -p origin/main..HEAD`) for
  private data and unrelated files.
