# Computer Vision Projects - template

[![CI](https://github.com/imranbsh13/cv-template/actions/workflows/ci.yml/badge.svg)](https://github.com/imranbsh13/cv-template/actions/workflows/ci.yml)

Starter template for my computer vision projects. Every new project begins from here with
a typed Python package, tests, linting, type checks, Docker and CI already working.

It ships one small, fully tested CV utility: bounding-box area and IoU
(intersection over union), used later for detector evaluation.

## Quick start

```bash
git clone git@github.com:imranbsh13/cv-template.git
cd cv-template
uv sync
uv run pytest
```

From a fresh clone to passing tests in about 6 seconds (cold package cache).

Optional, for local checks on every commit:

```bash
uv run pre-commit install
```

## What CI checks

Every pull request runs four jobs, and `main` only accepts merges when all pass:

| Job | Command | Catches |
|---|---|---|
| lint | `ruff check`, `ruff format --check` | likely bugs, unused imports, formatting |
| typecheck | `mypy --strict src tests` | type mismatches across functions |
| test | `pytest --cov` | wrong behaviour; reports coverage |
| docker | build image, run tests inside it | broken Dockerfile or missing dependencies |

CI was verified by pushing deliberate bugs: each one turned the expected job red
and blocked the merge.

## Project layout

```
src/cv_template/   the package (boxes.py: box_area, iou)
tests/             pytest tests
Dockerfile         image that runs the test suite
.github/workflows/ CI definition
```

## Starting a new project from this template

1. On GitHub, click **Use this template** → **Create a new repository**.
2. Rename the package folder `src/cv_template` and the `name` in `pyproject.toml`.
3. Run `uv sync` and `uv run pytest` to confirm everything still passes.

## Tools

Python 3.12 · uv · pytest · ruff · mypy · pre-commit · Docker · GitHub Actions
