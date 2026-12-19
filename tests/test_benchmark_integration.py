"""OPT-IN real full-protocol benchmark runs (cached model; the CUDA test needs a GPU).

Skipped in the ordinary ``pytest`` run. To run them (cache-only and offline, per
``conftest.py``)::

    $env:INFERENCE_LAB_RUN_MODEL_INTEGRATION = "1"
    .\\.venv\\Scripts\\python.exe -m pytest tests/test_benchmark_integration.py -v -s

Each test calls ``run_benchmark`` once, at batch size 1 only, with the full protocol
parameters (10 warm-ups, 3 x 50 timed forwards, 10 memory-profile forwards). These are
integration checks of the pipeline, NOT official benchmark results: they run inside
the pytest process (``shared_process``) and say nothing about speed. Assertions check
structure and documented invariants, never magnitudes.

The cache guard below never downloads: it skips only when the pinned model files are
genuinely absent from the local cache; every other error is reported by the loader.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

from inference_lab import benchmark, memory, metrics, models
from inference_lab.benchmark import ExperimentResult, run_benchmark
from inference_lab.config import PINNED_MODEL_REVISION, BenchmarkConfig
from inference_lab.manifest import load_manifest

# Applied to the two real runs only (not module-wide), so the offline tests of the
# missing-asset guard at the bottom always run.
integration = pytest.mark.integration
opt_in = pytest.mark.skipif(
    os.environ.get("INFERENCE_LAB_RUN_MODEL_INTEGRATION") != "1",
    reason="opt-in: set INFERENCE_LAB_RUN_MODEL_INTEGRATION=1 (cache-only, needs the "
    "cached model; the CUDA test also needs a CUDA GPU)",
)


def require_cached_assets(config):
    """Skip only if the pinned model's required files are genuinely not cached.

    Cache-only: it never downloads. Skipped: the pinned revision is absent from the
    local Hugging Face cache, or its snapshot lacks a required file. NOT skipped, so
    the loader reports them: a wrong snapshot name, a checksum mismatch, a bad
    configuration and any other error, including other ``FileNotFoundError`` or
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


def check_result(result, config):
    """The protocol invariants of one completed full-protocol run (device-neutral)."""
    assert isinstance(result, ExperimentResult)
    assert result.status == "completed"
    assert result.methodology_id == "inferencelab-protocol-v0.2"
    assert result.config == config.to_dict()

    # Exactly 3 x 50 finite, strictly positive samples.
    samples = [t["latency_samples_ms"] for t in result.trials]
    assert [t["trial_index"] for t in result.trials] == [0, 1, 2]
    assert [len(s) for s in samples] == [50, 50, 50]
    assert all(
        type(v) is float and np.isfinite(v) and v > 0 for s in samples for v in s
    )
    assert result.execution["warmup_forwards"] == 10
    assert result.execution["measured_positions"] == list(range(10, 60))
    assert result.execution["memory_profile_positions"] == list(range(10, 20))

    # Metrics agree with the raw samples, recomputed independently of the engine.
    flat = np.array([v for s in samples for v in s])
    aggregate = result.aggregate
    assert aggregate["p50_batch_latency_ms"] == pytest.approx(np.percentile(flat, 50))
    assert aggregate["p95_batch_latency_ms"] == pytest.approx(np.percentile(flat, 95))
    assert aggregate["min_batch_latency_ms"] == flat.min()
    assert aggregate["max_batch_latency_ms"] == flat.max()
    assert aggregate["total_processed_inputs"] == 150 * config.batch_size
    assert aggregate["sum_batch_execution_seconds"] == pytest.approx(flat.sum() / 1000)
    assert aggregate["aggregate_throughput_inputs_per_sec"] == pytest.approx(
        150 * config.batch_size / (flat.sum() / 1000)
    )
    for trial, values in zip(result.trials, samples, strict=True):
        assert trial["trial_median_ms"] == pytest.approx(np.median(values))
        assert trial["sum_batch_execution_seconds"] == pytest.approx(sum(values) / 1000)
        assert trial["total_processed_inputs"] == 50 * config.batch_size
    assert aggregate["stability_flag"] in ("stable", "unstable")
    assert (
        aggregate
        == metrics.compute_metrics(samples, config.batch_size).to_dict()["aggregate"]
    )

    # Strict JSON (no NaN / Infinity) and a lossless round-trip.
    text = result.to_json()
    assert json.loads(text) == result.to_dict()
    assert ExperimentResult.from_dict(json.loads(text)) == result

    # Reproducibility metadata.
    assert result.memory["process_isolation"] == "shared_process"
    assert result.model["resolved_revision"] == PINNED_MODEL_REVISION
    assert result.model["requested_attn_implementation"] == "sdpa"
    assert result.model["resolved_attn_implementation"] == "sdpa"
    hashes = load_manifest()["hashes"]
    assert result.fixture["text_sha256"] == hashes["text_sha256"]
    assert result.fixture["token_ids_sha256"] == hashes["token_ids_sha256"]
    assert result.fixture["attention_mask_sha256"] == hashes["attention_mask_sha256"]
    assert result.fixture["distinct_inputs_per_trial"] == min(
        512, 50 * config.batch_size
    )
    threads = result.execution["thread_settings"]
    assert threads == {"requested": config.cpu_threads, "effective": config.cpu_threads}
    precision = result.execution["precision_settings"]
    assert precision["float32_matmul_precision"] == "highest"
    assert precision["cuda_matmul_allow_tf32"] is False
    assert precision["cudnn_allow_tf32"] is False
    assert type(result.memory["host_rss_baseline_bytes"]) is int
    assert type(result.memory["host_rss_after_profile_bytes"]) is int


def show(result):
    aggregate = result.aggregate
    print(
        "INTEGRATION RUN (shared pytest process, not an official benchmark): "
        f"device={result.config['device']} batch_size={result.config['batch_size']} "
        f"samples={sum(len(t['latency_samples_ms']) for t in result.trials)} "
        f"p50={aggregate['p50_batch_latency_ms']:.3f} ms "
        f"p95={aggregate['p95_batch_latency_ms']:.3f} ms "
        f"spread={aggregate['trial_median_spread_pct']:.2f}% "
        f"({aggregate['stability_flag']}); parity={result.parity['status']}"
    )


@integration
@opt_in
@pytest.mark.slow
def test_real_cpu_benchmark_batch_1():
    config = BenchmarkConfig(device="cpu", batch_size=1)
    require_cached_assets(config)
    result = run_benchmark(config)
    show(result)
    check_result(result, config)

    assert result.execution["timing_mechanism"] == "perf_counter_ns"
    assert result.parity["status"] == "not_applicable"
    assert all(result.memory[name] is None for name in memory._CUDA_INT_FIELDS)
    assert result.memory["cuda_allocator_backend"] is None
    assert (
        result.environment["cuda_runtime"]["cudnn_version"] is None
    )  # CPU: not queried


@integration
@opt_in
@pytest.mark.gpu
@pytest.mark.slow
def test_real_cuda_benchmark_batch_1():
    # Checked here, after the opt-in gate, so ordinary collection never queries CUDA.
    if not models.cuda_available():
        pytest.skip("no CUDA device available on this machine")
    config = BenchmarkConfig(device="cuda:0", batch_size=1)
    require_cached_assets(config)
    result = run_benchmark(config)
    show(result)
    check_result(result, config)

    assert result.execution["timing_mechanism"] == "cuda_synchronized_perf_counter_ns"
    parity = result.parity
    assert parity["status"] == "passed"
    assert parity["labels_match"] is True
    assert parity["num_violations"] == 0
    assert parity["batch_position"] == 10
    print(
        f"parity passed on {parity['compared_device_name']}: "
        f"max_abs_diff={parity['max_abs_diff']:.3e} max_rel_diff={parity['max_rel_diff']:.3e}"
    )

    profile = result.memory  # a completed CUDA run has no null CUDA field
    assert profile["cuda_allocator_backend"] == "native"
    assert all(type(profile[name]) is int for name in memory._CUDA_INT_FIELDS)
    assert profile["cuda_allocated_baseline_bytes"] > 0
    assert (
        profile["cuda_allocated_baseline_bytes"]
        <= profile["cuda_reserved_baseline_bytes"]
    )
    assert (
        profile["cuda_peak_allocated_bytes"] >= profile["cuda_allocated_baseline_bytes"]
    )
    gpu = result.environment["gpu"]
    assert gpu["source"] == "torch" and gpu["name"]
    assert type(result.environment["cuda_runtime"]["cudnn_version"]) is int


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

    monkeypatch.setitem(globals(), "snapshot_download", fake)
    monkeypatch.setattr(models, "snapshot_download", fake)
    return state


def skipped(config):
    with pytest.raises(pytest.skip.Exception) as skip:
        require_cached_assets(config)
    return str(skip.value)


def cpu_config():
    return BenchmarkConfig(device="cpu", batch_size=1)


def test_guard_skips_when_the_revision_is_not_in_the_cache(cached):
    cached["result"] = LocalEntryNotFoundError("no cached snapshot")
    assert "not in the local cache" in skipped(cpu_config())


@pytest.mark.parametrize("missing", models.REQUIRED_MODEL_FILES)
def test_guard_skips_when_a_required_file_is_missing(cached, tmp_path, missing):
    files = [f for f in models.REQUIRED_MODEL_FILES if f != missing]
    cached["result"] = make_snapshot(tmp_path, files=files)
    assert missing in skipped(cpu_config())


def test_guard_passes_a_complete_snapshot_and_never_downloads(cached, tmp_path):
    cached["result"] = make_snapshot(tmp_path)
    config = cpu_config()
    require_cached_assets(config)  # no skip, no error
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


def test_both_real_runs_guard_before_running_anything(cached, monkeypatch):
    """Called directly (bypassing the opt-in mark): a cache miss skips, never runs."""

    def forbidden(*args, **kwargs):
        raise AssertionError("the benchmark must not run after a cache miss")

    monkeypatch.setattr(benchmark, "run_benchmark", forbidden)
    monkeypatch.setitem(globals(), "run_benchmark", forbidden)
    monkeypatch.setattr(models, "cuda_available", lambda: True)  # reach the guard
    cached["result"] = LocalEntryNotFoundError("no cached snapshot")
    with pytest.raises(pytest.skip.Exception):
        test_real_cpu_benchmark_batch_1()
    with pytest.raises(pytest.skip.Exception):
        test_real_cuda_benchmark_batch_1()
