"""Unit tests for ``memory.py``.

Everything here uses fakes and is offline: the evidence is *mocked*. It shows the
code follows the protocol sequence and validation rules; it does not show how the
installed PyTorch allocator or a real GPU behave. Real-allocator behavior is covered
only by the opt-in ``gpu`` test in ``test_memory_integration.py``.
"""

import gc
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import psutil
import pytest
import torch
from torch import nn

from inference_lab import inputs as input_prep
from inference_lab import memory, models
from inference_lab.config import BenchmarkConfig
from inference_lab.dataset import batch_indices
from inference_lab.errors import ErrorCode, InferenceLabError

INT64_MAX = 2**63 - 1
HUGE = pytest.param(10**5000, id="huge-int")  # a 5000-digit int cannot be a test id
SEQ = 128


def make_fixture():
    ids = torch.arange(512, dtype=torch.int64).unsqueeze(1).repeat(1, SEQ)
    return SimpleNamespace(input_ids=ids, attention_mask=ids.clone())


def cfg(device="cpu", batch_size=4):
    return BenchmarkConfig(device=device, batch_size=batch_size, cpu_threads=3)


class FakeModel(nn.Module):
    def __init__(self, events, device="cpu", fail_on_call=None, error=None):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.events = events
        self.fake_device = device
        self.fail_on_call = fail_on_call
        self.error = error or RuntimeError("boom")
        self.calls = 0
        self.inference_flags = []
        self.gc_flags = []
        self.seen_rows = []

    def forward(self, input_ids, attention_mask):
        self.calls += 1
        self.events.append("forward")
        self.inference_flags.append(torch.is_inference_mode_enabled())
        self.gc_flags.append(gc.isenabled())
        self.seen_rows.append(input_ids[:, 0].tolist())
        if self.calls == self.fail_on_call:
            raise self.error
        return SimpleNamespace(logits=None)


@pytest.fixture
def events():
    return []


@pytest.fixture
def values():
    """The fake readings; tests change them before calling the code."""
    return {
        "allocated": 1000,
        "reserved": 2048,
        "max_allocated": 1500,
        "max_reserved": 4096,
        "backend": "native",
        "env": {},
        "host": SimpleNamespace(rss=5000, peak_wset=6000),
        "host_calls": 0,
    }


@pytest.fixture
def env(monkeypatch, events, values):
    """Fake device seams and CUDA statistics, recording the order of operations."""

    def record(name, key=None):
        def seam(*args):
            events.append(name)
            return values[key] if key else None

        return seam

    monkeypatch.setattr(input_prep, "synchronize", lambda d: events.append("sync"))
    monkeypatch.setattr(input_prep, "to_device", lambda t, d: t)
    monkeypatch.setattr(input_prep, "model_device", lambda m: m.fake_device)
    monkeypatch.setattr(models, "require_cuda_available", lambda device="cuda:0": None)
    monkeypatch.setattr(
        memory, "_allocator_backend", lambda: record("backend", "backend")()
    )
    monkeypatch.setattr(memory, "_env", lambda name: values["env"].get(name))
    monkeypatch.setattr(memory, "_empty_cache", record("empty_cache"))
    monkeypatch.setattr(memory, "_reset_peak", record("reset_peak"))
    monkeypatch.setattr(memory, "_memory_allocated", record("allocated", "allocated"))
    monkeypatch.setattr(memory, "_memory_reserved", record("reserved", "reserved"))
    monkeypatch.setattr(
        memory, "_max_memory_allocated", record("max_allocated", "max_allocated")
    )
    monkeypatch.setattr(
        memory, "_max_memory_reserved", record("max_reserved", "max_reserved")
    )

    def process_memory():
        events.append("host")
        values["host_calls"] += 1
        info = values["host"]
        if isinstance(info, BaseException):
            raise info
        return info

    monkeypatch.setattr(memory, "_process_memory", process_memory)


def setup_run(events, device="cpu", **model_kwargs):
    """Prepared inputs and a fake model; the event log is cleared afterwards."""
    config = cfg(device)
    inputs = input_prep.prepare_inputs(config, make_fixture())
    model = FakeModel(events, device, **model_kwargs).eval()
    events.clear()
    return config, model, inputs


CUDA_SEQUENCE = (
    ["backend", "sync", "empty_cache", "reset_peak", "allocated", "reserved"]
    + ["forward"] * 10
    + ["sync", "max_allocated", "max_reserved", "host"]
)


# --- the protocol sequence ----------------------------------------------------------------


def test_cuda_profile_follows_the_exact_protocol_sequence(env, events):
    config, model, inputs = setup_run(events, "cuda:0")
    profile = memory.profile_memory(config, model, inputs, 4000)
    assert events == CUDA_SEQUENCE
    assert model.seen_rows == [batch_indices(4, p) for p in range(10, 20)]
    assert profile.cuda_allocated_baseline_bytes == 1000
    assert profile.cuda_reserved_baseline_bytes == 2048
    assert profile.cuda_peak_allocated_bytes == 1500
    assert profile.cuda_peak_reserved_bytes == 4096
    assert profile.cuda_peak_allocated_above_baseline_bytes == 500
    assert profile.cuda_peak_reserved_above_baseline_bytes == 2048
    assert profile.cuda_allocator_backend == "native"


def test_cpu_profile_runs_10_forwards_and_reads_only_host_memory(env, events):
    config, model, inputs = setup_run(events)
    profile = memory.profile_memory(config, model, inputs, 4000)
    assert events == ["forward"] * 10 + ["host"]
    assert model.seen_rows == [batch_indices(4, p) for p in range(10, 20)]
    for name in memory._CUDA_INT_FIELDS:
        assert getattr(profile, name) is None
    assert profile.cuda_allocator_backend is None
    assert profile.cuda_allocator_settings is None


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_forwards_run_under_inference_mode_and_it_is_restored(env, events, device):
    config, model, inputs = setup_run(events, device)
    assert not torch.is_inference_mode_enabled()
    memory.profile_memory(config, model, inputs, 4000)
    assert model.inference_flags == [True] * 10
    assert not torch.is_inference_mode_enabled()


def test_inference_mode_is_restored_after_a_failing_forward(env, events):
    config, model, inputs = setup_run(events, fail_on_call=3)
    with pytest.raises(InferenceLabError):
        memory.profile_memory(config, model, inputs, 4000)
    assert not torch.is_inference_mode_enabled()


@pytest.mark.parametrize("enabled", [True, False])
def test_cyclic_gc_state_is_left_alone(env, events, enabled):
    config, model, inputs = setup_run(events)
    was = gc.isenabled()
    (gc.enable if enabled else gc.disable)()
    try:
        memory.profile_memory(config, model, inputs, 4000)
        assert model.gc_flags == [enabled] * 10
        assert gc.isenabled() is enabled
    finally:
        (gc.enable if was else gc.disable)()


# --- profile shape and JSON -------------------------------------------------------------------


def test_field_set_is_identical_for_cpu_and_cuda_and_json_safe(env, events):
    cpu = memory.profile_memory(*setup_run(events), 4000)
    cuda = memory.profile_memory(*setup_run(events, "cuda:0"), 4000)
    assert cpu.to_dict().keys() == cuda.to_dict().keys()
    for profile in (cpu, cuda):
        assert json.loads(json.dumps(profile.to_dict())) == profile.to_dict()
    assert all(getattr(cuda, name) is not None for name in memory._CUDA_INT_FIELDS)


def test_a_partial_cuda_profile_cannot_be_built(env, events):
    good = memory.profile_memory(*setup_run(events, "cuda:0"), 4000).to_dict()
    good["cuda_peak_reserved_bytes"] = None
    with pytest.raises(InferenceLabError) as err:
        memory.MemoryProfile(**good)
    assert err.value.code is ErrorCode.INVALID_MEASUREMENT


def test_descriptions_do_not_claim_model_ram_or_total_vram(env, events):
    profile = memory.profile_memory(*setup_run(events), 4000)
    assert "not model RAM" in profile.scope
    assert "not total VRAM" in profile.scope
    assert "inference_mode" in profile.method


# --- host memory ----------------------------------------------------------------------------------


def test_delta_is_stored_as_measured_including_negative_and_zero(env, events, values):
    config, model, inputs = setup_run(events)
    assert (
        memory.profile_memory(config, model, inputs, 4000).host_rss_delta_bytes == 1000
    )
    values["host"] = SimpleNamespace(rss=3000, peak_wset=3000)
    assert (
        memory.profile_memory(config, model, inputs, 4000).host_rss_delta_bytes == -1000
    )
    values["host"] = SimpleNamespace(rss=4000, peak_wset=4000)
    assert memory.profile_memory(config, model, inputs, 4000).host_rss_delta_bytes == 0


def test_after_rss_and_peak_come_from_one_snapshot(env, events, values):
    config, model, inputs = setup_run(events)
    memory.profile_memory(config, model, inputs, 4000)
    assert values["host_calls"] == 1


def test_missing_peak_working_set_is_none_and_other_fields_survive(env, events, values):
    values["host"] = SimpleNamespace(rss=5000)  # a platform without peak_wset
    profile = memory.profile_memory(*setup_run(events), 4000)
    assert profile.host_peak_working_set_bytes is None
    assert profile.host_rss_after_profile_bytes == 5000
    assert profile.host_rss_delta_bytes == 1000


@pytest.mark.parametrize(
    "error", [psutil.AccessDenied(), psutil.NoSuchProcess(1), OSError("denied")]
)
def test_unobtainable_host_reads_are_none_not_failures(env, events, values, error):
    values["host"] = error
    profile = memory.profile_memory(*setup_run(events), 4000)
    assert profile.host_rss_after_profile_bytes is None
    assert profile.host_peak_working_set_bytes is None
    assert profile.host_rss_delta_bytes is None
    assert profile.host_rss_baseline_bytes == 4000


def test_a_missing_baseline_gives_a_none_delta(env, events):
    profile = memory.profile_memory(*setup_run(events), None)
    assert profile.host_rss_baseline_bytes is None
    assert profile.host_rss_delta_bytes is None
    assert profile.host_rss_after_profile_bytes == 5000


@pytest.mark.parametrize("bad", [-1, True, 1.5, "5", 2**63, HUGE])
def test_an_obtained_but_invalid_host_reading_is_rejected(env, events, values, bad):
    values["host"] = SimpleNamespace(rss=bad, peak_wset=None)
    with pytest.raises(InferenceLabError) as err:
        memory.profile_memory(*setup_run(events), 4000)
    assert err.value.code is ErrorCode.INVALID_MEASUREMENT
    json.dumps(err.value.to_dict())
    assert len(str(err.value)) < 1000


def test_peak_working_set_below_rss_in_one_snapshot_is_rejected(env, events, values):
    values["host"] = SimpleNamespace(rss=5000, peak_wset=4999)
    with pytest.raises(InferenceLabError) as err:
        memory.profile_memory(*setup_run(events), 4000)
    assert err.value.code is ErrorCode.INVALID_MEASUREMENT
    assert err.value.details["readings"] == {"rss": 5000, "peak_working_set": 4999}


def test_peak_equal_to_rss_is_accepted(env, events, values):
    values["host"] = SimpleNamespace(rss=5000, peak_wset=5000)
    assert (
        memory.profile_memory(*setup_run(events), 4000).host_peak_working_set_bytes
        == 5000
    )


def test_capture_host_baseline(env, values):
    assert memory.capture_host_baseline() == 5000
    values["host"] = OSError("denied")
    assert memory.capture_host_baseline() is None
    values["host"] = SimpleNamespace(rss=-5)
    with pytest.raises(InferenceLabError) as err:
        memory.capture_host_baseline()
    assert err.value.code is ErrorCode.INVALID_MEASUREMENT


# --- arguments are validated before any profiling work -------------------------------------------


@pytest.mark.parametrize("bad", [-1, True, 1.5, "5", 2**63, HUGE, np.int64(5)])
def test_a_bad_supplied_baseline_is_rejected_before_any_work(env, events, bad):
    config, model, inputs = setup_run(events, "cuda:0")
    with pytest.raises(InferenceLabError) as err:
        memory.profile_memory(config, model, inputs, bad)
    assert err.value.code is ErrorCode.INVALID_MEASUREMENT
    assert events == [] and model.calls == 0
    json.dumps(err.value.to_dict())
    assert len(str(err.value)) < 1000


@pytest.mark.parametrize(
    "bad", ["", "SUBPROCESS", "thread", None, 1, ["shared_process"]]
)
def test_a_bad_process_isolation_is_rejected_before_any_work(env, events, bad):
    config, model, inputs = setup_run(events, "cuda:0")
    with pytest.raises(InferenceLabError) as err:
        memory.profile_memory(config, model, inputs, 4000, process_isolation=bad)
    assert err.value.code is ErrorCode.CONFIG_INVALID
    assert events == [] and model.calls == 0


@pytest.mark.parametrize("value", ["shared_process", "subprocess"])
def test_process_isolation_is_recorded(env, events, value):
    profile = memory.profile_memory(*setup_run(events), 4000, process_isolation=value)
    assert profile.process_isolation == value
    assert memory.profile_memory(*setup_run(events), 4000).process_isolation == (
        "shared_process"
    )


@pytest.mark.parametrize(
    "case", ["inputs-device", "inputs-batch-size", "training", "model-device"]
)
def test_the_shared_input_validation_applies_before_any_work(env, events, case):
    config, model, inputs = setup_run(events, "cuda:0")
    if case == "inputs-device":
        inputs = input_prep.prepare_inputs(cfg("cpu"), make_fixture())
    elif case == "inputs-batch-size":
        inputs = input_prep.prepare_inputs(cfg("cuda:0", 8), make_fixture())
    elif case == "training":
        model.train()
    else:
        model.fake_device = "cpu"
    events.clear()
    with pytest.raises(InferenceLabError) as err:
        memory.profile_memory(config, model, inputs, 4000)
    assert err.value.code is ErrorCode.CONFIG_INVALID
    assert events == [] and model.calls == 0


def test_cuda_unavailable_is_reported_without_touching_cuda(env, events, monkeypatch):
    config, model, inputs = setup_run(events, "cuda:0")

    def unavailable(device="cuda:0"):
        raise InferenceLabError(ErrorCode.CUDA_UNAVAILABLE, "no cuda")

    monkeypatch.setattr(models, "require_cuda_available", unavailable)
    with pytest.raises(InferenceLabError) as err:
        memory.profile_memory(config, model, inputs, 4000)
    assert err.value.code is ErrorCode.CUDA_UNAVAILABLE
    assert events == []


# --- allocator support ------------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["cudaMallocAsync", "something-new", "", "NATIVE"])
def test_a_non_native_or_unrecognized_backend_is_refused_before_any_change(
    env, events, values, backend
):
    values["backend"] = backend
    config, model, inputs = setup_run(events, "cuda:0")
    with pytest.raises(InferenceLabError) as err:
        memory.profile_memory(config, model, inputs, 4000)
    assert err.value.code is ErrorCode.CONFIG_INVALID
    assert events == ["backend"] and model.calls == 0  # nothing was modified
    json.dumps(err.value.to_dict())


def test_a_non_string_backend_is_refused_with_a_bounded_description(
    env, events, values
):
    values["backend"] = 10**5000
    config, model, inputs = setup_run(events, "cuda:0")
    with pytest.raises(InferenceLabError) as err:
        memory.profile_memory(config, model, inputs, 4000)
    assert err.value.code is ErrorCode.CONFIG_INVALID
    json.dumps(err.value.to_dict())
    assert len(str(err.value)) < 1000


@pytest.mark.parametrize(
    "flag",
    [
        "1",
        "true",
        # ids must differ other than by case: validate.ps1 matches results ignoring case
        pytest.param("TRUE", id="upper-case-true"),
        " yes ",
        "on",
        "y",
    ],
)
def test_caching_explicitly_disabled_is_refused(env, events, values, flag):
    values["env"] = {memory.NO_CACHING_VAR: flag}
    config, model, inputs = setup_run(events, "cuda:0")
    with pytest.raises(InferenceLabError) as err:
        memory.profile_memory(config, model, inputs, 4000)
    assert err.value.code is ErrorCode.CONFIG_INVALID
    assert events == ["backend"]


@pytest.mark.parametrize("flag", ["0", "false", "", "no"])
def test_caching_not_disabled_is_accepted(env, events, values, flag):
    values["env"] = {memory.NO_CACHING_VAR: flag}
    profile = memory.profile_memory(*setup_run(events, "cuda:0"), 4000)
    assert profile.cuda_allocator_settings[memory.NO_CACHING_VAR] == flag


def test_native_tuning_options_are_accepted_recorded_and_not_changed(
    env, events, values
):
    conf = "expandable_segments:True,max_split_size_mb:128"
    values["env"] = {"PYTORCH_CUDA_ALLOC_CONF": conf}
    before = dict(os.environ)
    profile = memory.profile_memory(*setup_run(events, "cuda:0"), 4000)
    assert profile.cuda_allocator_settings == {
        "PYTORCH_CUDA_ALLOC_CONF": conf,
        "PYTORCH_ALLOC_CONF": None,  # optional settings stay None when unset
        "PYTORCH_NO_CUDA_MEMORY_CACHING": None,
    }
    assert dict(os.environ) == before


def test_a_failing_backend_query_is_a_cuda_runtime_error(env, events, monkeypatch):
    def broken():
        raise RuntimeError("driver problem")

    monkeypatch.setattr(memory, "_allocator_backend", broken)
    with pytest.raises(InferenceLabError) as err:
        memory.profile_memory(*setup_run(events, "cuda:0"), 4000)
    assert err.value.code is ErrorCode.CUDA_RUNTIME_ERROR


# --- CUDA reading validation (pure) ----------------------------------------------------------------


def violations_of(*readings):
    with pytest.raises(InferenceLabError) as err:
        memory.validate_cuda_readings(*readings)
    assert err.value.code is ErrorCode.INVALID_MEASUREMENT
    return err.value


@pytest.mark.parametrize(
    ("readings", "expected"),
    [
        ((0, 100, 10, 100), "allocated baseline is zero"),
        ((200, 100, 300, 300), "allocated baseline exceeds reserved baseline"),
        ((100, 100, 500, 400), "peak allocated exceeds peak reserved"),
        ((100, 200, 50, 200), "peak allocated is below the allocated baseline"),
        ((100, 200, 150, 150), "peak reserved is below the reserved baseline"),
        # exact comparison: these are equal as float64 but not as integers
        ((2**53 + 1, 2**53 + 2, 2**53, 2**53 + 2), "below the allocated baseline"),
    ],
)
def test_inconsistent_readings_are_rejected_with_the_readings_preserved(
    readings, expected
):
    error = violations_of(*readings)
    assert any(expected in v for v in error.details["violations"])
    kept = list(error.details["readings"].values())
    assert kept == list(readings)
    json.dumps(error.to_dict())


@pytest.mark.parametrize(
    "bad",
    [-1, True, False, 1.5, None, "5", np.int64(5), 2**63, HUGE, float("nan")],
)
@pytest.mark.parametrize("slot", [0, 1, 2, 3])
def test_malformed_or_oversized_readings_are_rejected_with_safe_diagnostics(bad, slot):
    readings = [100, 200, 150, 250]
    readings[slot] = bad
    error = violations_of(*readings)
    json.dumps(error.to_dict())  # must not raise, even for a 5000-digit integer
    assert len(str(error)) < 1000
    shown = list(error.details["readings"].values())[slot]
    if type(bad) is int and -(2**63) <= bad <= INT64_MAX:
        assert shown == bad
    elif type(bad) is int:
        assert shown == {"type": "int", "bits": bad.bit_length()}
    else:
        assert shown == {"type": type(bad).__name__}


@pytest.mark.parametrize(
    ("readings", "above"),
    [
        ((1, 1, 1, 1), (0, 0)),
        ((1000, 4096, 1000, 4096), (0, 0)),
        ((1000, 8000, 1500, 9000), (500, 1000)),
        ((1, 10**9, 2, 10**9), (1, 0)),  # reserved far above allocated
        ((INT64_MAX, INT64_MAX, INT64_MAX, INT64_MAX), (0, 0)),
        ((2**53 + 1, 2**53 + 1, 2**53 + 3, 2**53 + 3), (2, 2)),  # exact, not float64
    ],
)
def test_legitimate_readings_are_accepted_and_returned_unclamped(readings, above):
    assert memory.validate_cuda_readings(*readings) == above


def test_inconsistent_readings_in_a_run_give_no_profile(env, events, values):
    values["max_allocated"] = 10  # below the allocated baseline of 1000
    config, model, inputs = setup_run(events, "cuda:0")
    with pytest.raises(InferenceLabError) as err:
        memory.profile_memory(config, model, inputs, 4000)
    assert err.value.code is ErrorCode.INVALID_MEASUREMENT
    assert err.value.details["readings"]["cuda_peak_allocated_bytes"] == 10


def test_a_zero_allocated_baseline_in_a_run_is_rejected(env, events, values):
    values["allocated"] = 0
    values["max_allocated"] = 0
    with pytest.raises(InferenceLabError) as err:
        memory.profile_memory(*setup_run(events, "cuda:0"), 4000)
    assert err.value.code is ErrorCode.INVALID_MEASUREMENT


# --- failures during the pass -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (torch.cuda.OutOfMemoryError("oom"), ErrorCode.CUDA_OOM),
        (RuntimeError("device-side assert"), ErrorCode.CUDA_RUNTIME_ERROR),
    ],
)
def test_a_failing_cuda_forward_maps_to_cuda_codes_and_is_not_retried(
    env, events, error, code
):
    config, model, inputs = setup_run(events, "cuda:0", fail_on_call=4, error=error)
    with pytest.raises(InferenceLabError) as err:
        memory.profile_memory(config, model, inputs, 4000)
    assert err.value.code is code
    assert model.calls == 4


def test_a_failing_cpu_forward_is_an_invalid_measurement(env, events):
    config, model, inputs = setup_run(events, fail_on_call=2)
    with pytest.raises(InferenceLabError) as err:
        memory.profile_memory(config, model, inputs, 4000)
    assert err.value.code is ErrorCode.INVALID_MEASUREMENT


@pytest.mark.parametrize(
    "seam",
    [
        "synchronize",
        "_empty_cache",
        "_reset_peak",
        "_memory_allocated",
        "_memory_reserved",
        "_max_memory_allocated",
        "_max_memory_reserved",
    ],
)
@pytest.mark.parametrize(
    ("error", "code"),
    [
        (torch.cuda.OutOfMemoryError("oom"), ErrorCode.CUDA_OOM),
        (RuntimeError("cuda failure"), ErrorCode.CUDA_RUNTIME_ERROR),
    ],
)
def test_cuda_call_failures_map_to_cuda_codes(
    env, events, monkeypatch, seam, error, code
):
    def broken(*args):
        raise error

    config, model, inputs = setup_run(events, "cuda:0")
    target = input_prep if seam == "synchronize" else memory
    monkeypatch.setattr(target, seam, broken)
    with pytest.raises(InferenceLabError) as err:
        memory.profile_memory(config, model, inputs, 4000)
    assert err.value.code is code


def test_an_inference_lab_error_from_a_seam_is_not_rewrapped(env, events, monkeypatch):
    original = InferenceLabError(ErrorCode.CUDA_UNAVAILABLE, "gone")

    def broken(*args):
        raise original

    monkeypatch.setattr(memory, "_empty_cache", broken)
    with pytest.raises(InferenceLabError) as err:
        memory.profile_memory(*setup_run(events, "cuda:0"), 4000)
    assert err.value is original


# --- CPU isolation ----------------------------------------------------------------------------------------


def forbid_cuda(monkeypatch):
    """Replace every CUDA discovery/allocator API with a counting stub."""
    calls = []

    def stub(label):
        def forbidden(*args, **kwargs):
            calls.append(label)
            raise AssertionError(f"CUDA API called on a CPU run: {label}")

        return forbidden

    names = [
        "is_available",
        "device_count",
        "get_device_properties",
        "get_device_name",
        "get_device_capability",
        "memory_allocated",
        "memory_reserved",
        "max_memory_allocated",
        "max_memory_reserved",
        "empty_cache",
        "reset_peak_memory_stats",
        "synchronize",
        "get_allocator_backend",
        "_lazy_init",
    ]
    for name in names:
        monkeypatch.setattr(torch.cuda, name, stub(f"torch.cuda.{name}"), raising=False)
    monkeypatch.setattr(
        torch.cuda.memory,
        "get_allocator_backend",
        stub("torch.cuda.memory.get_allocator_backend"),
        raising=False,
    )
    monkeypatch.setattr(
        torch.backends.cudnn, "version", stub("torch.backends.cudnn.version")
    )
    monkeypatch.setattr(models, "cuda_available", stub("models.cuda_available"))
    monkeypatch.setattr(
        models, "require_cuda_available", stub("models.require_cuda_available")
    )
    return calls


def test_a_cpu_run_invokes_no_cuda_discovery_or_allocator_api(monkeypatch):
    """Real seams and a real psutil read; every forbidden API only counts calls."""
    calls = forbid_cuda(monkeypatch)
    sink = []
    config = cfg()
    inputs = input_prep.prepare_inputs(config, make_fixture())
    model = FakeModel(sink).eval()
    baseline = memory.capture_host_baseline()
    profile = memory.profile_memory(config, model, inputs, baseline)
    assert calls == []  # zero invocations, not merely "no exception escaped"
    assert model.calls == 10
    assert type(profile.host_rss_after_profile_bytes) is int
    assert all(getattr(profile, n) is None for n in memory._CUDA_INT_FIELDS)


# --- boundaries ---------------------------------------------------------------------------------------------


def test_modules_do_not_import_the_ui_or_storage():
    root = Path(memory.__file__).parent
    for name in ("memory.py", "hardware.py", "inputs.py"):
        source = (root / name).read_text(encoding="utf-8")
        assert not re.search(
            r"^\s*(import|from)\s+(streamlit|sqlite3)\b", source, re.MULTILINE
        )
