"""Unit tests for ``inputs.py``: the shared validation and the extraction boundary.

The preparation behavior itself (positions, transfers, synchronization, error
mapping) keeps its existing tests in ``test_timing.py``, retargeted to this module.
Everything here is offline and uses fakes; no CUDA is touched.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from inference_lab import inputs as input_prep
from inference_lab import models, timing
from inference_lab.config import BenchmarkConfig
from inference_lab.errors import ErrorCode, InferenceLabError


class TinyModel(nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.fake_device = device


def cfg(device="cpu", batch_size=4):
    return BenchmarkConfig(device=device, batch_size=batch_size, cpu_threads=3)


def make_inputs(config, positions=range(60)):
    batches = tuple(
        SimpleNamespace(
            position=p, fixture_indices=[], input_ids=None, attention_mask=None
        )
        for p in positions
    )
    return input_prep.PreparedInputs(config.device, config.batch_size, batches)


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    monkeypatch.setattr(input_prep, "model_device", lambda m: m.fake_device)
    monkeypatch.setattr(models, "require_cuda_available", lambda device="cuda:0": None)


def test_a_consistent_setup_passes():
    config = cfg()
    input_prep.check_inputs(config, TinyModel().eval(), make_inputs(config))


def test_cuda_setup_checks_cuda_availability_first(monkeypatch):
    def unavailable(device="cuda:0"):
        raise InferenceLabError(ErrorCode.CUDA_UNAVAILABLE, "no cuda")

    monkeypatch.setattr(models, "require_cuda_available", unavailable)
    config = cfg("cuda:0")
    with pytest.raises(InferenceLabError) as err:
        input_prep.check_inputs(config, TinyModel("cuda:0").eval(), make_inputs(config))
    assert err.value.code is ErrorCode.CUDA_UNAVAILABLE


@pytest.mark.parametrize(
    "case",
    [
        "inputs-device",
        "inputs-batch-size",
        "missing-position",
        "training",
        "model-device",
    ],
)
def test_each_mismatch_is_config_invalid(case):
    config = cfg()
    model = TinyModel().eval()
    inputs = make_inputs(config)
    if case == "inputs-device":
        inputs = make_inputs(cfg("cuda:0"))
    elif case == "inputs-batch-size":
        inputs = make_inputs(cfg(batch_size=8))
    elif case == "missing-position":
        inputs = make_inputs(config, range(59))
    elif case == "training":
        model.train()
    else:
        model = TinyModel("cuda:0").eval()
    with pytest.raises(InferenceLabError) as err:
        input_prep.check_inputs(config, model, inputs)
    assert err.value.code is ErrorCode.CONFIG_INVALID


def test_moved_names_live_only_in_inputs():
    # The extraction leaves no compatibility aliases behind in timing.
    for name in ("prepare_inputs", "_check_inputs", "_to_device", "_synchronize"):
        assert not hasattr(timing, name)


def test_timing_uses_the_one_synchronize_seam(monkeypatch):
    """A patched ``inputs.synchronize`` must be the one the CUDA timed loop calls."""
    calls = []
    monkeypatch.setattr(input_prep, "synchronize", lambda d: calls.append(d))
    batch = SimpleNamespace(input_ids=None, attention_mask=None)
    timing._trial_cuda(lambda **kw: None, (batch, batch), "cuda:0")
    assert calls == ["cuda:0"] * 4  # before and after each of two forwards
