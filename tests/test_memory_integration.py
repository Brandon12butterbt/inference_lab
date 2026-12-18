"""OPT-IN real-model memory-profile and hardware smoke tests (cached model; the CUDA
test also needs a GPU).

Skipped in the ordinary ``pytest`` run. To run them (cache-only and offline, per
``conftest.py``)::

    $env:INFERENCE_LAB_RUN_MODEL_INTEGRATION = "1"
    .\\.venv\\Scripts\\python.exe -m pytest tests/test_memory_integration.py -v -s

These are exploratory M2.3 runs of the memory and hardware components only. They are
NOT finalized protocol results: the integrated benchmark is M2.4 and nothing is
stored. Assertions check structure and the documented invariants, never magnitudes
(the host RSS values include the pytest process and are ``shared_process``).
"""

import json
import os
from pathlib import Path

import pytest
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

from inference_lab import hardware, memory, models, timing
from inference_lab import inputs as input_prep
from inference_lab.config import PINNED_MODEL_REVISION, BenchmarkConfig
from inference_lab.errors import ErrorCode, InferenceLabError
from inference_lab.manifest import verify_fixture
from inference_lab.parity import ParityStatus, run_parity_check

# Applied to the two real-model tests only (not module-wide), so the offline tests of
# the missing-asset guard below always run.
integration = pytest.mark.integration
opt_in = pytest.mark.skipif(
    os.environ.get("INFERENCE_LAB_RUN_MODEL_INTEGRATION") != "1",
    reason="opt-in: set INFERENCE_LAB_RUN_MODEL_INTEGRATION=1 (cache-only, needs "
    "the cached model; the CUDA test also needs a CUDA GPU)",
)


def require_cached_assets(config):
    """Skip only if the pinned model's required files are genuinely not cached.

    Cache-only: it never downloads. Skipped: the pinned revision is absent from the
    local Hugging Face cache, or its snapshot lacks a required file. NOT skipped, so
    the loader reports them: a wrong snapshot name, a checksum mismatch, a bad
    configuration, and any other error, including other ``FileNotFoundError`` or
    ``OSError``.
    """
    try:
        snapshot = Path(
            snapshot_download(
                repo_id=config.model_id,
                revision=config.model_revision,
                local_files_only=True,
                allow_patterns=list(models.REQUIRED_MODEL_FILES),
            )
        )
    except LocalEntryNotFoundError as exc:
        pytest.skip(f"the pinned model revision is not in the local cache: {exc}")
    missing = [n for n in models.REQUIRED_MODEL_FILES if not (snapshot / n).is_file()]
    if missing:
        pytest.skip(f"the cached snapshot lacks required files: {missing}")


def run_profile(config, model, fixture):
    """Protocol order: inputs, host baseline before warm-up, timing, memory pass."""
    inputs = input_prep.prepare_inputs(config, fixture)
    baseline = memory.capture_host_baseline()
    timing.run_timing(config, model, inputs)
    return memory.profile_memory(config, model, inputs, baseline)


def show(profile, snapshot):
    print("EXPLORATORY M2.3 memory profile (not a protocol result):")
    print(json.dumps(profile.to_dict(), indent=2))
    print("hardware snapshot:", json.dumps(snapshot, indent=2))


@integration
@opt_in
@pytest.mark.slow
def test_real_cpu_memory_profile_batch_4():
    config = BenchmarkConfig(device="cpu", batch_size=4)
    require_cached_assets(config)
    model, _ = models.load_model(config)
    tokenizer, tokenizer_meta = models.load_tokenizer(config)
    fixture = verify_fixture(tokenizer, tokenizer_meta)  # before any execution

    profile = run_profile(config, model, fixture)
    snapshot = hardware.capture_hardware(config)
    show(profile, snapshot)

    assert profile.process_isolation == "shared_process"
    assert type(profile.host_rss_baseline_bytes) is int
    assert type(profile.host_rss_after_profile_bytes) is int
    assert profile.host_rss_delta_bytes == (
        profile.host_rss_after_profile_bytes - profile.host_rss_baseline_bytes
    )
    assert all(getattr(profile, n) is None for n in memory._CUDA_INT_FIELDS)
    assert json.loads(json.dumps(snapshot)) == snapshot
    assert snapshot["cuda_runtime"]["cudnn_version"] is None  # CPU run: not queried


@integration
@opt_in
@pytest.mark.gpu
@pytest.mark.slow
def test_real_cuda_memory_profile_batch_4():
    # Checked here, after the opt-in gate, so ordinary collection never queries CUDA.
    if not models.cuda_available():
        pytest.skip("no CUDA device available on this machine")
    config = BenchmarkConfig(device="cuda:0", batch_size=4)
    require_cached_assets(config)
    model, _ = models.load_model(config)
    tokenizer, tokenizer_meta = models.load_tokenizer(config)
    fixture = verify_fixture(tokenizer, tokenizer_meta)  # before any execution

    parity, _ = run_parity_check(config, model, fixture)  # moves the model to CUDA
    assert parity.status is ParityStatus.PASSED

    profile = run_profile(config, model, fixture)
    snapshot = hardware.capture_hardware(config)
    show(profile, snapshot)

    # All six allocator measurements are present and mutually consistent. The code
    # already validated them; these are the documented invariants, restated.
    assert profile.cuda_allocator_backend == "native"
    assert all(type(getattr(profile, n)) is int for n in memory._CUDA_INT_FIELDS)
    assert profile.cuda_allocated_baseline_bytes > 0
    assert profile.cuda_allocated_baseline_bytes <= profile.cuda_reserved_baseline_bytes
    assert profile.cuda_peak_allocated_bytes >= profile.cuda_allocated_baseline_bytes
    assert profile.cuda_peak_reserved_bytes >= profile.cuda_reserved_baseline_bytes
    assert profile.cuda_peak_allocated_bytes <= profile.cuda_peak_reserved_bytes

    gpu = snapshot["gpu"]
    assert gpu["source"] == "torch" and gpu["name"]
    assert type(gpu["total_memory_bytes"]) is int
    assert snapshot["cuda_runtime"]["torch_version_cuda"]
    assert type(snapshot["cuda_runtime"]["cudnn_version"]) is int
    assert all(isinstance(v, bool) for v in snapshot["sdpa_flags"].values())
    assert snapshot["nvidia_driver_version"] is None or isinstance(
        snapshot["nvidia_driver_version"], str
    )


# --- the missing-asset guard (offline: always runs, no model, no GPU, no network) --------


def make_snapshot(
    tmp_path, name=PINNED_MODEL_REVISION, files=models.REQUIRED_MODEL_FILES
):
    snapshot = tmp_path / name
    snapshot.mkdir()
    for file in files:
        (snapshot / file).write_bytes(b"synthetic")
    return snapshot


@pytest.fixture
def cached(monkeypatch):
    """Replace the cache lookup (here and in the loader); record how it is called."""
    state = {"calls": [], "result": None}

    def fake(**kwargs):
        state["calls"].append(kwargs)
        if isinstance(state["result"], BaseException):
            raise state["result"]
        return str(state["result"])

    monkeypatch.setattr(__name__ + ".snapshot_download", fake)
    monkeypatch.setattr(models, "snapshot_download", fake)
    return state


def skipped(config):
    with pytest.raises(pytest.skip.Exception) as skip:
        require_cached_assets(config)
    return str(skip.value)


def cpu_config():
    return BenchmarkConfig(device="cpu", batch_size=4)


def test_guard_skips_when_the_revision_is_not_in_the_cache(cached):
    cached["result"] = LocalEntryNotFoundError("no cached snapshot")
    assert "not in the local cache" in skipped(cpu_config())


@pytest.mark.parametrize("missing", models.REQUIRED_MODEL_FILES)
def test_guard_skips_when_a_required_file_is_missing(cached, tmp_path, missing):
    files = [f for f in models.REQUIRED_MODEL_FILES if f != missing]
    cached["result"] = make_snapshot(tmp_path, files=files)
    assert missing in skipped(cpu_config())


def test_guard_passes_a_complete_snapshot(cached, tmp_path):
    cached["result"] = make_snapshot(tmp_path)
    require_cached_assets(cpu_config())  # no skip, no error


def test_guard_never_downloads_and_asks_for_the_pinned_revision(cached, tmp_path):
    cached["result"] = make_snapshot(tmp_path)
    config = cpu_config()
    require_cached_assets(config)
    (call,) = cached["calls"]
    assert call["local_files_only"] is True
    assert call["revision"] == config.model_revision == PINNED_MODEL_REVISION
    assert call["repo_id"] == config.model_id
    assert call["allow_patterns"] == list(models.REQUIRED_MODEL_FILES)


@pytest.mark.parametrize(
    "error",
    [
        OSError("disk error"),
        PermissionError("denied"),
        FileNotFoundError("not the cache-miss type"),
        ValueError("bad argument"),
        RuntimeError("unexpected"),
    ],
)
def test_guard_does_not_mask_unexpected_failures(cached, error):
    cached["result"] = error
    with pytest.raises(type(error)) as raised:
        require_cached_assets(cpu_config())
    assert raised.value is error


def test_guard_does_not_mask_a_checksum_mismatch(cached, tmp_path):
    cached["result"] = make_snapshot(tmp_path)  # complete, but the weights are fake
    require_cached_assets(cpu_config())  # the guard lets it through ...
    with pytest.raises(InferenceLabError) as err:  # ... so the loader reports it
        models.locate_snapshot(cpu_config())
    assert err.value.code is ErrorCode.MODEL_LOAD_FAILED
    assert "checksum" in str(err.value)


def test_guard_does_not_mask_a_wrong_snapshot_name(cached, tmp_path):
    cached["result"] = make_snapshot(tmp_path, name="not-the-pinned-revision")
    require_cached_assets(cpu_config())
    with pytest.raises(InferenceLabError) as err:
        models.locate_snapshot(cpu_config())
    assert err.value.code is ErrorCode.MODEL_LOAD_FAILED
    assert "does not match" in str(err.value)


def test_both_real_tests_guard_before_loading_anything(cached, monkeypatch):
    """Called directly (bypassing the opt-in mark): a cache miss skips, never loads."""

    def forbidden(*args, **kwargs):
        raise AssertionError("the model must not be loaded after a cache miss")

    monkeypatch.setattr(models, "load_model", forbidden)
    monkeypatch.setattr(models, "load_tokenizer", forbidden)
    monkeypatch.setattr(models, "cuda_available", lambda: True)  # reach the guard
    cached["result"] = LocalEntryNotFoundError("no cached snapshot")
    with pytest.raises(pytest.skip.Exception):
        test_real_cpu_memory_profile_batch_4()
    with pytest.raises(pytest.skip.Exception):
        test_real_cuda_memory_profile_batch_4()
