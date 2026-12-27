# Contributing

## Development Setup

1. Install dependencies: `uv sync --all-extras --dev`
2. Make your changes.
3. Ensure pre-commit hooks pass: `prek run --all-files`
4. Ensure tests pass: `uv run -m pytest`
5. Submit a PR.

## Releasing a New Version

The version must be updated in **three** places (keep them in sync):

1. `pyproject.toml` — `version = "X.Y.Z"`
2. `wyoming_pocket_tts/__init__.py` — `__version__ = "X.Y.Z"`
3. `config.yaml` — `version: X.Y.Z` (Home Assistant add-on version)

Then update `CHANGELOG.md` with the changes.

`tests/test_config_yaml.py` and `tests/test_packaging.py` fail when the three
files, the add-on image reference or the published image tag disagree, so a
mismatch cannot be released.

Publish the image before the version is visible to users: the workflow in
`.github/workflows/job-docker.yml` runs on every push to `main`, builds both
architectures and merges them into one manifest tagged `X.Y.Z` and `latest`.

The first image pushed to GHCR is private. Make the package public
(GitHub → Packages → `wyoming_pocket_tts` → Package settings → Change
visibility) before releasing, otherwise the Supervisor cannot pull it.

## Keeping Up with Upstream

This repository is a fork of
[araa47/wyoming_pocket_tts](https://github.com/araa47/wyoming_pocket_tts). The
`upstream` remote points at it:

```bash
git fetch upstream
git merge upstream/main
```

The fork only adds code, it does not restructure upstream code:

* German text normalization lives in its own module
  (`wyoming_pocket_tts/text_normalization.py`) and is wired into
  `handler.py` with a single call, so an upstream change to the streaming code
  merges cleanly.
* Fork-specific values are concentrated in `config.yaml`, `repository.yaml` and
  the docker workflow.
* Conflicts are therefore expected only in the release metadata (`version` in
  `pyproject.toml`/`config.yaml`/`__init__.py`), `CHANGELOG.md` and the README
  sections describing this fork. Resolve those by keeping the upstream version
  and re-applying the fork bump.
