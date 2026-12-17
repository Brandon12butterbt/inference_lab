"""Shared test setup: every test runs offline.

Unit tests must never touch the network. The Hugging Face libraries are forced
offline and any socket connection attempt fails loudly.

``huggingface_hub`` reads ``HF_HUB_OFFLINE`` once, when it is first imported (and
Transformers takes its offline state from it), so the variables are set at the top
of this file, before pytest imports any test module. If the library was already
imported in online mode, the run is refused instead of continuing unprotected.
"""

import os
import socket

import pytest

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from huggingface_hub import constants as hf_constants


def pytest_configure(config):
    if hf_constants.is_offline_mode() is not True:
        raise pytest.UsageError(
            "Hugging Face offline mode is not active: huggingface_hub was imported "
            "before tests/conftest.py could set HF_HUB_OFFLINE=1. Refusing to run "
            "tests without offline protection."
        )


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    def refuse(self, *args, **kwargs):
        raise AssertionError("network access attempted during a test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
