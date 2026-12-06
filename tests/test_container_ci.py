"""Offline validation tests for Phase P5 containerisation and CI gate artifacts."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import yaml

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

_PINNED_PYTHON_DIGEST = (
    "python:3.10-slim@sha256:6ff506466f8b1e981719b468cc0023b8ef000b983cdec0eafe119d01f379e31d"
)


def _normalize_pkg(name: str) -> str:
    base = re.split(r"[<>=!~;\[\s]", name.strip(), maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", base).lower()


def test_requirements_lock_pinned_cpu_only_and_hash_verified(repo_root: Path) -> None:
    lock_path = repo_root / "requirements.lock"
    assert lock_path.is_file(), "requirements.lock must exist at repository root"

    raw = lock_path.read_bytes()
    assert b"\r" not in raw, "requirements.lock must use LF-only line endings"

    text = raw.decode("utf-8")
    assert "torch==2.14.1+cpu" in text
    assert "--index-url https://pypi.org/simple" in text
    assert "--extra-index-url https://download.pytorch.org/whl/cpu" in text

    # Ensure no host-specific absolute drive or user home paths leaked into lockfile
    assert not re.search(r"(?<![A-Za-z])[A-Za-z]:[/\\]", text)
    assert "/Users/" not in text
    assert "/home/" not in text

    packages: list[tuple[str, list[str]]] = []
    cur_pkg: str | None = None
    cur_hashes: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("--index") or line.startswith(
            "--extra-index"
        ):
            continue
        if line.startswith("--hash=sha256:"):
            assert cur_pkg is not None, f"Orphan hash line: {line}"
            cur_hashes.append(line)
        else:
            if cur_pkg is not None:
                packages.append((cur_pkg, cur_hashes))
            cur_pkg = line.rstrip(" \\")
            cur_hashes = []
    if cur_pkg is not None:
        packages.append((cur_pkg, cur_hashes))

    assert len(packages) > 0
    locked_names: set[str] = set()
    for pkg_spec, hashes in packages:
        assert "==" in pkg_spec, f"Unpinned package in requirements.lock: {pkg_spec}"
        assert len(hashes) >= 1, f"Package missing sha256 hash: {pkg_spec}"
        pkg_name = _normalize_pkg(pkg_spec)
        assert not pkg_name.startswith("nvidia-"), f"Forbidden CUDA package: {pkg_spec}"
        assert pkg_name != "triton", f"Forbidden triton package: {pkg_spec}"
        locked_names.add(pkg_name)

    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    core_deps = {_normalize_pkg(dep) for dep in pyproject["project"]["dependencies"]}
    missing = sorted(core_deps - locked_names)
    assert missing == [], f"requirements.lock missing core dependencies: {missing}"


def test_dockerfile_multi_stage_hardened_contract(repo_root: Path) -> None:
    dockerfile_path = repo_root / "Dockerfile"
    assert dockerfile_path.is_file(), "Dockerfile must exist at repository root"

    raw = dockerfile_path.read_bytes()
    assert b"\r" not in raw, "Dockerfile must use LF-only line endings"

    text = raw.decode("utf-8")
    from_lines = [line.strip() for line in text.splitlines() if line.strip().startswith("FROM ")]
    assert len(from_lines) == 2, f"Expected 2 stages in Dockerfile, got: {from_lines}"
    assert from_lines[0] == f"FROM {_PINNED_PYTHON_DIGEST} AS builder"
    assert from_lines[1] == f"FROM {_PINNED_PYTHON_DIGEST} AS runtime"

    required_tokens = (
        "/opt/venv",
        "PIP_DISABLE_PIP_VERSION_CHECK=1",
        "PIP_NO_CACHE_DIR=1",
        "PYTHONDONTWRITEBYTECODE=1",
        "pip install --require-hashes --no-deps -r requirements.lock",
        "COPY pyproject.toml README.md ./",
        "COPY src ./src",
        "pip install --no-deps --no-build-isolation .",
        "/opt/venv/lib/python3.10/site-packages/pip*",
        "setuptools*",
        "_distutils_hack",
        "distutils-precedence.pth",
        "/opt/venv/bin/pip*",
        "__pycache__",
        "10001",
        "COPY --from=builder /opt/venv /opt/venv",
        "COPY --chown=regrag:regrag corpus/manifest.json ./corpus/manifest.json",
        "/app/data/index",
        "/app/data/cache/huggingface",
        "HF_HOME=/app/data/cache/huggingface",
        "SENTENCE_TRANSFORMERS_HOME=/app/data/cache/huggingface",
        "torch.version.cuda is None",
        "verify_startup_environment",
        "USER regrag",
        "EXPOSE 8000",
        "HEALTHCHECK",
        "http://127.0.0.1:${PORT:-8000}/health",
        "--host 0.0.0.0",
    )
    for token in required_tokens:
        assert token in text, f"Dockerfile missing required contract token: {token!r}"
    assert text.index("USER regrag") < text.index("verify_startup_environment"), (
        "Dockerfile must switch to non-root USER regrag before running verify_startup_environment()"
    )


def test_dockerignore_excludes_non_runtime_artifacts(repo_root: Path) -> None:
    dockerignore_path = repo_root / ".dockerignore"
    assert dockerignore_path.is_file(), ".dockerignore must exist at repository root"

    raw = dockerignore_path.read_bytes()
    assert b"\r" not in raw, ".dockerignore must use LF-only line endings"

    entries = {
        line.strip()
        for line in raw.decode("utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    required_excludes = (
        ".git/",
        ".github/",
        ".venv/",
        "__pycache__/",
        "*.py[cod]",
        ".pytest_cache/",
        ".mypy_cache/",
        ".ruff_cache/",
        ".coverage",
        "coverage.xml",
        "htmlcov/",
        "*.egg-info/",
        "build/",
        "dist/",
        ".env",
        ".env.*",
        "*.log",
        "tests/",
        "docs/",
        "data/",
        "spike/",
        "*.pdf",
        "*.sqlite",
        "*.sqlite3",
        "*.db",
        "*.npy",
    )
    for item in required_excludes:
        assert item in entries, f".dockerignore missing required exclusion: {item!r}"


def test_github_ci_workflow_structure_and_security(repo_root: Path) -> None:
    ci_path = repo_root / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file(), ".github/workflows/ci.yml must exist"

    raw = ci_path.read_bytes()
    assert b"\r" not in raw, ".github/workflows/ci.yml must use LF-only line endings"

    text = raw.decode("utf-8")
    assert "--privileged" not in text

    data: dict[Any, Any] = yaml.safe_load(text)
    assert isinstance(data, dict)
    assert data["name"] == "CI"
    assert data["permissions"] == {"contents": "read"}

    # PyYAML parses unquoted YAML 1.1 `on:` as boolean True
    triggers = data.get("on") if "on" in data else data.get(True)
    assert isinstance(triggers, dict)
    assert "push" in triggers and "pull_request" in triggers

    concurrency = data["concurrency"]
    assert concurrency["group"] == "ci-${{ github.ref }}"
    assert concurrency["cancel-in-progress"] is True

    jobs = data["jobs"]
    assert list(jobs.keys()) == ["gate", "docker"]

    gate_job = jobs["gate"]
    assert gate_job["runs-on"] == "ubuntu-latest"
    gate_checkout = gate_job["steps"][0]
    assert gate_checkout["uses"] == "actions/checkout@v4"
    assert gate_checkout["with"]["persist-credentials"] is False

    gate_setup_py = gate_job["steps"][1]
    assert gate_setup_py["uses"] == "actions/setup-python@v5"
    assert gate_setup_py["with"]["python-version"] == "3.10"
    assert gate_setup_py["with"]["cache"] == "pip"

    gate_scripts = "\n".join(str(step.get("run", "")) for step in gate_job["steps"])
    for token in (
        "--extra-index-url https://pypi.org/simple",
        "torch==2.14.1+cpu",
        "make install PYTHON=python",
        "make check",
        "make eval",
        "GATE VERDICT: PASS",
        "50df94c5",
        "c641c62e",
        "make gate-negative",
        "NEGATIVE-CONTROL GATE: PASS",
        "git diff --exit-code",
    ):
        assert token in gate_scripts, f"CI gate job missing required step/check: {token!r}"

    eval_steps = [
        step
        for step in gate_job["steps"]
        if step.get("name") == "Run deterministic pinned evaluation gate"
    ]
    assert len(eval_steps) == 1, "Expected exactly one pinned evaluation gate step"
    eval_run = str(eval_steps[0].get("run", ""))
    assert "RC=$?" in eval_run
    assert 'echo "$EVAL_OUTPUT"' in eval_run
    assert 'exit "$RC"' in eval_run
    assert eval_run.index("RC=$?") < eval_run.index('echo "$EVAL_OUTPUT"') < eval_run.index(
        'exit "$RC"'
    ), "Pinned evaluation gate step must capture RC=$? and print EVAL_OUTPUT before exiting"

    docker_job = jobs["docker"]
    assert docker_job["needs"] == "gate"
    assert docker_job["runs-on"] == "ubuntu-latest"
    docker_checkout = docker_job["steps"][0]
    assert docker_checkout["uses"] == "actions/checkout@v4"
    assert docker_checkout["with"]["persist-credentials"] is False

    docker_scripts = "\n".join(str(step.get("run", "")) for step in docker_job["steps"])
    for token in (
        "make docker",
        "1572864000",
        "10001",
        "torch.version.cuda is None",
        "regrag eval --mode pinned --split test",
        "regrag gate-negative --mode pinned --split test",
        "corpus/manifest.json",
        "chmod 0644",
        "ManifestError",
        "ServiceError",
        "isinstance(exc.__cause__, ManifestError)",
        "verify_startup_environment",
        "REGRAG_RELOAD_TOKEN",
        "/health",
        "/ready",
        "/eval",
        "/metrics",
        "regrag_eval_gate_passed 1.0",
        "/query",
        "/reload",
        "docker rm -f",
    ):
        assert token in docker_scripts, f"CI docker job missing required check: {token!r}"
    assert "cp corpus/manifest.json" not in docker_scripts
