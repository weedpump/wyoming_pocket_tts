"""Tests for config.yaml add-on schema.

Issue #29: the bogus ``environment:`` block (which templated ``HF_TOKEN`` via
``{{ .hf_token }}``) must stay removed -- the Supervisor does not perform
template substitution in add-on ``environment`` values, so the block only ever
exported the literal template string. The ``hf_token`` option/schema entry is
the supported path (read by ``run.sh``) and must remain.

The remaining tests keep the add-on metadata, the Python package version and the
published container image in sync, so a release cannot ship mismatched values.
"""

import re
import tomllib
from pathlib import Path

from wyoming_pocket_tts import __version__

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_YAML = REPO_ROOT / "config.yaml"
PYPROJECT = REPO_ROOT / "pyproject.toml"
REPOSITORY_YAML = REPO_ROOT / "repository.yaml"
DOCKER_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "job-docker.yml"

FORK_URL = "https://github.com/weedpump/wyoming_pocket_tts"
ADDON_IMAGE = "ghcr.io/weedpump/wyoming_pocket_tts"


def test_config_has_no_environment_block():
    """The bogus ``environment:`` block must be absent (see issue #29)."""
    text = CONFIG_YAML.read_text()
    assert "environment:" not in text
    # The orphaned comment that introduced the block must also be gone.
    assert "# Environment" not in text


def test_hf_token_option_is_preserved():
    """The ``hf_token`` option must still be exposed in the add-on UI."""
    text = CONFIG_YAML.read_text()
    assert "hf_token:" in text


def test_hf_token_schema_entry_is_preserved():
    """The ``hf_token`` schema entry (``password?``) must remain intact."""
    text = CONFIG_YAML.read_text()
    assert "hf_token: password?" in text


def test_addon_version_matches_package_version():
    """config.yaml, pyproject.toml and __init__.py must agree on the version."""
    pyproject_version = tomllib.loads(PYPROJECT.read_text())["project"]["version"]
    assert pyproject_version == __version__
    assert f"version: {pyproject_version}" in CONFIG_YAML.read_text()


def test_addon_url_points_at_this_fork():
    assert f"url: {FORK_URL}" in CONFIG_YAML.read_text()


def test_addon_image_points_at_this_fork():
    assert f"image: {ADDON_IMAGE}" in CONFIG_YAML.read_text()


def test_addon_image_has_no_arch_placeholder():
    """The workflow publishes one multi-arch manifest, not per-arch tags."""
    image = re.search(r"^image: (\S+)$", CONFIG_YAML.read_text(), re.MULTILINE)
    assert image is not None
    assert "{arch}" not in image.group(1)


def test_repository_yaml_points_at_this_fork():
    text = REPOSITORY_YAML.read_text()
    assert f"url: {FORK_URL}" in text
    assert "maintainer: weedpump" in text


def test_docker_workflow_publishes_the_addon_image():
    """The workflow must publish exactly the image the add-on config pulls."""
    workflow = DOCKER_WORKFLOW.read_text()
    assert f"IMAGE_NAME: {ADDON_IMAGE.removeprefix('ghcr.io/')}" in workflow
    assert "REGISTRY: ghcr.io" in workflow
