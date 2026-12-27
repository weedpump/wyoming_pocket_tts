"""Tests for the distribution setup: lockfile builds and image references.

These guard the release path rather than the runtime behaviour:

* The Docker images must install exactly what ``uv.lock`` pins; a fresh
  resolution can pick a package version the tests never saw (that is how
  ``tokenizers`` 1.x would slip in).
* The add-on metadata and the publishing workflow must describe the same image,
  tag and architectures, or the Supervisor pulls something that does not exist.
"""

import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = REPO_ROOT / "Dockerfile"
DOCKERFILE_CUDA = REPO_ROOT / "Dockerfile.cuda"
CONFIG_YAML = REPO_ROOT / "config.yaml"
LOCKFILE = REPO_ROOT / "uv.lock"
DOCKER_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "job-docker.yml"

# Dependencies that are intentionally installed from a dedicated index instead of
# the lockfile export (CPU or CUDA PyTorch build) plus the CUDA runtime that the
# PyPI torch metadata would pull in.
FILTERED_PREFIXES = ("torch", "triton", "nvidia-", "cuda-")


def _lock_packages() -> dict[str, str]:
    return {
        package["name"]: package["version"]
        for package in tomllib.loads(LOCKFILE.read_text())["package"]
    }


def _addon_config() -> dict:
    """Parse the subset of config.yaml these tests need, without PyYAML."""
    text = CONFIG_YAML.read_text()
    arch = re.search(r"^arch:\n((?:\s+- \w+\n)+)", text, re.MULTILINE)
    image = re.search(r"^image: (\S+)$", text, re.MULTILINE)
    version = re.search(r"^version: (\S+)$", text, re.MULTILINE)
    return {
        "arch": re.findall(r"- (\w+)", arch.group(1)) if arch else [],
        "image": image.group(1) if image else None,
        "version": version.group(1) if version else None,
    }


def test_dockerfiles_install_from_the_lockfile():
    for dockerfile in (DOCKERFILE, DOCKERFILE_CUDA):
        text = dockerfile.read_text()
        assert "COPY pyproject.toml uv.lock ./" in text
        assert "uv export --frozen" in text
        # No un-locked resolution of the project metadata any more.
        assert "uv pip install -r pyproject.toml" not in text


def test_dockerfiles_do_not_pull_cuda_torch_from_pypi():
    """torch/triton/nvidia-* come from the torch index, never from the export."""
    for dockerfile in (DOCKERFILE, DOCKERFILE_CUDA):
        text = dockerfile.read_text()
        filter_line = next(
            (line for line in text.splitlines() if line.strip().startswith("grep -vE")),
            None,
        )
        assert filter_line is not None
        for prefix in FILTERED_PREFIXES:
            assert prefix in filter_line
        # The export is a complete closure; re-resolving it would pull the CUDA
        # stack back in through torch metadata.
        assert "uv pip install --no-deps -r /tmp/requirements.locked.txt" in text


def test_cpu_dockerfile_torch_pin_matches_the_lockfile():
    torch_version = _lock_packages()["torch"]
    assert f'torch=={torch_version}"' in DOCKERFILE.read_text()


def test_lockfile_pins_tokenizers_below_one():
    """pocket-tts 4 uses the 0.x tokenizers API; 1.x removed it."""
    assert _lock_packages()["tokenizers"].startswith("0.")


def test_lockfile_contains_the_german_normalization_dependency():
    assert "num2words" in _lock_packages()


def test_addon_architectures_are_covered_by_the_workflow():
    """Every arch in config.yaml must be built and merged into the manifest."""
    config = _addon_config()
    workflow = DOCKER_WORKFLOW.read_text()

    # HA naming -> docker platform naming.
    platforms = {"amd64": "linux/amd64", "aarch64": "linux/arm64"}
    for arch in config["arch"]:
        assert arch in platforms, f"unexpected add-on architecture: {arch}"
        assert f"platform: {platforms[arch]}" in workflow
        assert f"hass_arch: {arch}" in workflow

    # Both platforms are merged into one multi-arch manifest.
    assert "docker buildx imagetools create" in workflow


def test_addon_image_is_published_with_the_addon_version_tag():
    config = _addon_config()
    workflow = DOCKER_WORKFLOW.read_text()

    assert config["image"] is not None
    assert f"IMAGE_NAME: {config['image'].removeprefix('ghcr.io/')}" in workflow
    # The Supervisor always pulls the tag that equals `version`.
    assert "type=raw,value=${{ steps.version.outputs.version }}" in workflow
    assert "Extract version from pyproject.toml" in workflow


def test_published_images_carry_home_assistant_labels():
    """Supervisor recognises a prebuilt image by its io.hass.* labels."""
    workflow = DOCKER_WORKFLOW.read_text()
    for label in (
        "io.hass.type=app",
        "io.hass.name=",
        "io.hass.description=",
        "io.hass.url=",
        "io.hass.version=",
        "io.hass.arch=",
    ):
        assert label in workflow


def test_io_hass_labels_match_the_addon_metadata():
    workflow = DOCKER_WORKFLOW.read_text()
    config_text = CONFIG_YAML.read_text()

    assert "io.hass.name=Wyoming Pocket TTS" in workflow
    assert re.search(r"^name: Wyoming Pocket TTS$", config_text, re.MULTILINE)
    assert "io.hass.url=https://github.com/weedpump/wyoming_pocket_tts" in workflow
    url = re.search(r"^url: (\S+)$", config_text, re.MULTILINE)
    assert url and url.group(1) == "https://github.com/weedpump/wyoming_pocket_tts"


def test_addon_version_is_the_tag_the_supervisor_pulls():
    """config.yaml `version` and pyproject `version` must never diverge."""
    config = _addon_config()
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    assert config["version"] == pyproject["project"]["version"]
