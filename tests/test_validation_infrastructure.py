"""Validation infrastructure regression tests for the offline safeguard.

These cover ``conftest.py``, not application code. The subprocess tests only
collect an existing test module in a fresh interpreter: nothing is downloaded and
no network request is made.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from huggingface_hub import constants as hf_constants
from transformers.utils import hub as transformers_hub

ROOT = Path(__file__).resolve().parents[1]
COLLECT_ARGS = [
    "--collect-only",
    "-q",
    "-p",
    "no:cacheprovider",
    "tests/test_dependency_smoke.py",
]


def test_huggingface_and_transformers_report_offline_mode():
    assert hf_constants.is_offline_mode() is True
    assert transformers_hub.is_offline_mode() is True


def run_pytest_in_fresh_process(preamble, env_overrides):
    env = os.environ.copy()
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "PYTEST_ADDOPTS"):
        env.pop(name, None)
    env.update(env_overrides)
    code = f"import sys, pytest\n{preamble}\nsys.exit(pytest.main({COLLECT_ARGS!r}))"
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


@pytest.mark.parametrize(
    "env_overrides",
    [{}, {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"}],
    ids=["unset", "explicitly-online"],
)
def test_conftest_establishes_offline_mode_before_first_import(env_overrides):
    # conftest's pytest_configure refuses to continue unless offline mode is active,
    # so a successful collection shows that it was established.
    result = run_pytest_in_fresh_process("", env_overrides)
    assert result.returncode == 0, result.stdout + result.stderr


def test_conftest_refuses_to_run_if_huggingface_was_imported_online():
    result = run_pytest_in_fresh_process("import huggingface_hub.constants", {})
    output = result.stdout + result.stderr
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, output
    assert "Hugging Face offline mode is not active" in output
