"""Offline orchestration tests for ``run_benchmark`` and ``ExperimentResult``.

Every component seam is replaced, so no model, tokenizer, network or CUDA is used and
nothing here is a measurement. The latency samples, memory readings and hardware
snapshot are SYNTHETIC UNIT-TEST FIXTURES with fixed values, never benchmark data. The
real-model runs live in ``tests/test_benchmark_integration.py``.

Protocol iteration counts are never reduced: ``BenchmarkConfig`` only accepts the
protocol values, and these tests use full-size (3 x 50) synthetic sample sets.
"""

import copy
import json
import math
import uuid
from types import SimpleNamespace

import pytest
import torch

from inference_lab import (
    benchmark,
    dataset,
    hardware,
    manifest,
    memory,
    metrics,
    models,
    parity,
    precision,
    timing,
)
from inference_lab import inputs as input_prep
from inference_lab.benchmark import ExperimentResult, run_benchmark
from inference_lab.config import PINNED_MODEL_REVISION, BenchmarkConfig
from inference_lab.errors import ErrorCode, InferenceLabError
from inference_lab.parity import ParityResult, ParityStatus
from inference_lab.precision import PrecisionSettings

EXPERIMENT_ID = "123e4567-e89b-42d3-a456-426614174000"
CPU_STAGES = [
    "now:created",
    "now:started",
    "apply_fp32_baseline",
    "apply_cpu_threads",
    "capture_hardware",
    "load_tokenizer",
    "verify_fixture",
    "load_model",
    "prepare_inputs",
    "run_parity_check",
    "capture_host_baseline",
    "run_timing",
    "profile_memory",
    "now:finished",
]
CUDA_STAGES = [
    "now:created",
    "now:started",
    "require_cuda_available",
    "apply_fp32_baseline",
    "apply_cpu_threads",
    "check_allocator",
    "capture_hardware",
    "load_tokenizer",
    "verify_fixture",
    "load_model",
    "prepare_inputs",
    "run_parity_check",
    "capture_host_baseline",
    "run_timing",
    "profile_memory",
    "now:finished",
]

BASELINE = PrecisionSettings(
    api="legacy",
    float32_matmul_precision="highest",
    cuda_matmul_allow_tf32=False,
    cudnn_allow_tf32=False,
    fp32_precision_readback={},
    torch_version="fake",
)
SNAPSHOT = {"cpu": {"model": "synthetic-cpu"}, "gpu": {"name": None}}


def synthetic_samples(unstable=False):
    """3 x 50 deterministic values (ms); the third trial is 2x slower if unstable."""
    trials = [[1.0 + 0.01 * i for i in range(50)] for _ in range(3)]
    if unstable:
        trials[2] = [2 * s for s in trials[2]]
    return trials


def make_timing_result(config, samples=None):
    return timing.TimingResult(
        device=config.device,
        batch_size=config.batch_size,
        timing_mechanism=(
            timing.TIMING_MECHANISM_CPU
            if config.device == "cpu"
            else timing.TIMING_MECHANISM_CUDA
        ),
        warmup_forwards=10,
        warmup_positions=list(range(10)),
        measured_positions=list(range(10, 60)),
        latency_samples_ms=samples if samples is not None else synthetic_samples(),
        thread_settings=timing.ThreadSettings(
            requested=config.cpu_threads, effective=config.cpu_threads
        ),
        precision_settings=BASELINE,
    )


def make_profile(config):
    cuda = config.device != "cpu"
    ints = (
        dict(zip(memory._CUDA_INT_FIELDS, (10, 12, 14, 16, 4, 4), strict=True))
        if cuda
        else dict.fromkeys(memory._CUDA_INT_FIELDS)
    )
    return memory.MemoryProfile(
        host_rss_baseline_bytes=1000,
        host_rss_after_profile_bytes=1500,
        host_rss_delta_bytes=500,
        host_peak_working_set_bytes=2000,
        process_isolation="shared_process",
        **ints,
        cuda_allocator_backend="native" if cuda else None,
        cuda_allocator_settings={"PYTORCH_CUDA_ALLOC_CONF": None} if cuda else None,
        method=memory.METHOD,
        scope=memory.SCOPE,
    )


def make_parity(config):
    if config.device == "cpu":
        return parity.not_applicable_result(config)
    return ParityResult(
        status=ParityStatus.PASSED,
        atol=parity.ATOL,
        rtol=parity.RTOL,
        max_abs_diff=1e-6,
        max_rel_diff=2e-6,
        labels_match=True,
        batch_position=dataset.PARITY_POSITION,
        batch_size=config.batch_size,
        reference_device="cpu",
        compared_device=config.device,
        compared_device_name="synthetic-gpu",
    )


def cfg(device="cpu", batch_size=1):
    return BenchmarkConfig(device=device, batch_size=batch_size, cpu_threads=4)


@pytest.fixture
def bench(monkeypatch):
    """Replace every component seam with a recording fake; return the shared state."""
    state = SimpleNamespace(
        calls=[],
        fail_at=None,
        clock=iter(range(10**6)),
        samples=None,
        snapshot=SNAPSHOT,
    )

    def stage(name, fn):
        def wrapper(*args, **kwargs):
            state.calls.append(name)
            if state.fail_at is not None and state.fail_at[0] == name:
                raise state.fail_at[1]
            return fn(*args, **kwargs)

        return wrapper

    def fake_now():
        n = next(state.clock)
        # run_benchmark reads the clock three times per run: created, started, finished
        state.calls.append(f"now:{('created', 'started', 'finished')[n % 3]}")
        return benchmark.datetime(2026, 12, 18, 12, 0, n, tzinfo=benchmark.UTC)

    tokenizer_meta = models.TokenizerMetadata(
        model_id="m",
        requested_revision=PINNED_MODEL_REVISION,
        resolved_revision=PINNED_MODEL_REVISION,
        tokenizer_class="BertTokenizer",
        is_fast=True,
        vocab_size=30522,
        vocab_sha256="v" * 8,
        transformers_version="t",
        tokenizers_version="k",
    )
    model_meta = models.ModelMetadata(
        model_id="m",
        requested_revision=PINNED_MODEL_REVISION,
        resolved_revision=PINNED_MODEL_REVISION,
        dtype="float32",
        requested_attn_implementation="sdpa",
        resolved_attn_implementation="sdpa",
        parameter_count=1,
        safetensors_sha256_verified=True,
        transformers_version="t",
        torch_version="fake",
    )
    fixture = SimpleNamespace(
        token_ids_sha256="a" * 64,
        attention_mask_sha256="b" * 64,
        sequence_length=128,
        real_length_min=5,
        real_length_median=20.0,
        real_length_max=60,
        truncated_count=0,
    )
    model = object()
    prepared = object()
    seams = {
        (models, "require_cuda_available"): lambda device="cuda:0": None,
        (precision, "apply_fp32_baseline"): lambda: BASELINE,
        (timing, "apply_cpu_threads"): lambda c: None,
        (memory, "check_allocator"): lambda: ("native", {}),
        (hardware, "capture_hardware"): lambda c: state.snapshot,
        (models, "load_tokenizer"): lambda c: (object(), tokenizer_meta),
        (manifest, "verify_fixture"): lambda tok, meta, texts=None: fixture,
        (models, "load_model"): lambda c: (model, model_meta),
        (input_prep, "prepare_inputs"): lambda c, f: prepared,
        (parity, "run_parity_check"): lambda c, m, f: (make_parity(c), None),
        (memory, "capture_host_baseline"): lambda: 1000,
        (timing, "run_timing"): lambda c, m, i: make_timing_result(c, state.samples),
        (memory, "profile_memory"): lambda c, m, i, b: make_profile(c),
    }
    for (owner, name), fn in seams.items():
        monkeypatch.setattr(owner, name, stage(name, fn))
    monkeypatch.setattr(benchmark, "_utc_now", fake_now)
    monkeypatch.setattr(benchmark, "_new_experiment_id", lambda: EXPERIMENT_ID)
    state.model = model
    state.prepared = prepared
    state.fixture = fixture
    return state


def failure(code=ErrorCode.INVALID_MEASUREMENT):
    return InferenceLabError(code, "synthetic failure", {"detail": 1})


# --- order ---------------------------------------------------------------------------------


def test_cpu_run_executes_the_protocol_order_and_never_touches_cuda(bench):
    run_benchmark(cfg("cpu"))
    assert bench.calls == CPU_STAGES
    assert "require_cuda_available" not in bench.calls
    assert "check_allocator" not in bench.calls


def test_cuda_run_checks_the_device_first_then_settings_then_allocator(bench):
    run_benchmark(cfg("cuda:0"))
    assert bench.calls == CUDA_STAGES


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_settings_are_applied_before_tokenization_fixture_and_model(bench, device):
    run_benchmark(cfg(device))
    settings = max(
        bench.calls.index("apply_fp32_baseline"), bench.calls.index("apply_cpu_threads")
    )
    for later in ("load_tokenizer", "verify_fixture", "load_model", "run_parity_check"):
        assert settings < bench.calls.index(later)


def test_unavailable_cuda_fails_before_any_setting_is_changed(bench):
    bench.fail_at = ("require_cuda_available", failure(ErrorCode.CUDA_UNAVAILABLE))
    with pytest.raises(InferenceLabError) as raised:
        run_benchmark(cfg("cuda:0"))
    assert raised.value.code is ErrorCode.CUDA_UNAVAILABLE
    assert bench.calls == ["now:created", "now:started", "require_cuda_available"]


def test_the_fixture_is_verified_against_the_generated_texts(bench, monkeypatch):
    seen = {}

    def verify(tokenizer, meta, texts=None):
        seen["texts"] = texts
        return bench.fixture

    monkeypatch.setattr(manifest, "verify_fixture", verify)
    run_benchmark(cfg())
    assert seen["texts"] == dataset.generate_texts()


def test_the_same_model_and_prepared_inputs_flow_through_every_stage(
    bench, monkeypatch
):
    got = {}
    config = cfg()
    monkeypatch.setattr(
        parity,
        "run_parity_check",
        lambda c, m, f: (got.update(parity=(c, m, f)), (make_parity(c), None))[1],
    )
    monkeypatch.setattr(
        timing,
        "run_timing",
        lambda c, m, i: (got.update(timing=(c, m, i)), make_timing_result(c))[1],
    )
    monkeypatch.setattr(
        memory,
        "profile_memory",
        lambda c, m, i, b: (got.update(memory=(c, m, i, b)), make_profile(c))[1],
    )
    run_benchmark(config)
    assert got["parity"] == (config, bench.model, bench.fixture)
    assert got["timing"] == (config, bench.model, bench.prepared)
    assert got["memory"] == (config, bench.model, bench.prepared, 1000)  # baseline


# --- failures --------------------------------------------------------------------------------

FAILURES = [
    ("require_cuda_available", ErrorCode.CUDA_UNAVAILABLE),
    ("apply_fp32_baseline", ErrorCode.CONFIG_INVALID),
    ("apply_cpu_threads", ErrorCode.CONFIG_INVALID),
    ("check_allocator", ErrorCode.CONFIG_INVALID),
    ("check_allocator", ErrorCode.CUDA_RUNTIME_ERROR),
    ("load_tokenizer", ErrorCode.MODEL_LOAD_FAILED),
    ("verify_fixture", ErrorCode.FIXTURE_INTEGRITY_FAILED),
    ("load_model", ErrorCode.MODEL_LOAD_FAILED),
    ("load_model", ErrorCode.ATTENTION_BACKEND_MISMATCH),
    ("prepare_inputs", ErrorCode.CUDA_OOM),
    ("prepare_inputs", ErrorCode.CUDA_RUNTIME_ERROR),
    ("run_parity_check", ErrorCode.PARITY_FAILED),
    ("run_parity_check", ErrorCode.CUDA_OOM),
    ("capture_host_baseline", ErrorCode.INVALID_MEASUREMENT),
    ("run_timing", ErrorCode.INVALID_MEASUREMENT),
    ("run_timing", ErrorCode.CUDA_OOM),
    ("run_timing", ErrorCode.CUDA_RUNTIME_ERROR),
    ("profile_memory", ErrorCode.INVALID_MEASUREMENT),
    ("profile_memory", ErrorCode.CUDA_OOM),
    ("profile_memory", ErrorCode.CUDA_RUNTIME_ERROR),
]


@pytest.mark.parametrize(("stage", "code"), FAILURES)
def test_a_component_failure_propagates_unchanged_and_stops_the_run(bench, stage, code):
    error = failure(code)
    bench.fail_at = (stage, error)
    with pytest.raises(InferenceLabError) as raised:
        run_benchmark(cfg("cuda:0"))
    assert raised.value is error  # the component's own error, not rewrapped
    assert raised.value.code is code
    assert bench.calls[-1] == stage  # nothing ran after the failing stage
    assert bench.calls == CUDA_STAGES[: CUDA_STAGES.index(stage) + 1]


def test_a_parity_failure_means_nothing_is_timed_or_profiled(bench):
    bench.fail_at = ("run_parity_check", failure(ErrorCode.PARITY_FAILED))
    with pytest.raises(InferenceLabError):
        run_benchmark(cfg("cuda:0"))
    assert "run_timing" not in bench.calls
    assert "profile_memory" not in bench.calls
    assert "capture_host_baseline" not in bench.calls


def test_an_unexpected_exception_is_not_swallowed_or_relabelled(bench):
    error = RuntimeError("unexpected")
    bench.fail_at = ("run_timing", error)
    with pytest.raises(RuntimeError) as raised:
        run_benchmark(cfg())
    assert raised.value is error


@pytest.mark.parametrize("bad", [None, {"device": "cpu", "batch_size": 1}, "cpu"])
def test_a_non_config_argument_is_refused_before_any_work(bench, bad):
    with pytest.raises(InferenceLabError) as raised:
        run_benchmark(bad)
    assert raised.value.code is ErrorCode.CONFIG_INVALID
    assert bench.calls == []


def test_a_timing_result_with_invalid_samples_never_becomes_a_result(bench):
    samples = synthetic_samples()
    samples[1][3] = math.nan
    bench.samples = samples
    with pytest.raises(InferenceLabError) as raised:
        run_benchmark(cfg())
    assert raised.value.code is ErrorCode.INVALID_MEASUREMENT


def test_non_strict_json_in_the_result_is_refused(bench):
    bench.snapshot = {"cpu": {"clock_ghz": math.nan}}
    with pytest.raises(InferenceLabError) as raised:
        run_benchmark(cfg())
    assert raised.value.code is ErrorCode.INVALID_MEASUREMENT
    assert "strict JSON" in str(raised.value)


# --- the result ---------------------------------------------------------------------------------


@pytest.fixture
def result(bench):
    return run_benchmark(cfg("cpu"))


def test_result_identity_status_and_methodology(result):
    assert isinstance(result, ExperimentResult)
    assert result.experiment_id == EXPERIMENT_ID
    assert result.status == "completed"
    assert result.methodology_id == "inferencelab-protocol-v0.2"


def test_timestamps_are_utc_and_follow_the_run(result):
    assert result.created_at_utc == "2026-12-18T12:00:00.000000+00:00"
    assert result.started_at_utc == "2026-12-18T12:00:01.000000+00:00"
    assert result.finished_at_utc == "2026-12-18T12:00:02.000000+00:00"


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_started_is_stamped_before_any_setup_and_finished_after_the_memory_pass(
    bench, device
):
    run_benchmark(cfg(device))
    calls = bench.calls
    setup = [c for c in calls if not c.startswith("now:")]
    assert calls.index("now:created") < calls.index("now:started")
    # Nothing but the creation stamp precedes it: no device check, settings or model work.
    assert calls.index("now:started") == 1
    assert calls.index("now:started") < calls.index(setup[0])
    assert calls.index("now:finished") == len(calls) - 1
    assert calls[calls.index("now:finished") - 1] == "profile_memory"


def test_lifecycle_timestamps_do_not_enter_the_measured_durations(bench):
    first = run_benchmark(cfg("cpu"))
    second = run_benchmark(cfg("cpu"))  # the fake wall clock has moved on
    assert first.started_at_utc != second.started_at_utc
    assert first.trials == second.trials
    assert first.aggregate == second.aggregate


def test_config_and_environment_are_recorded_as_given(result, bench):
    assert result.config == cfg("cpu").to_dict()
    assert result.environment == SNAPSHOT
    assert result.execution["thread_settings"] == {"requested": 4, "effective": 4}
    assert result.execution["precision_settings"] == BASELINE.to_dict()
    assert result.execution["timing_mechanism"] == "perf_counter_ns"
    assert result.execution["warmup_positions"] == list(range(10))
    assert result.execution["measured_positions"] == list(range(10, 60))
    assert result.execution["memory_profile_positions"] == list(range(10, 20))
    assert result.execution["parity_position"] == 10


def test_three_trials_of_fifty_raw_samples_with_consistent_metrics(result):
    assert [t["trial_index"] for t in result.trials] == [0, 1, 2]
    assert all(len(t["latency_samples_ms"]) == 50 for t in result.trials)
    expected = metrics.compute_metrics(synthetic_samples(), 1)
    for trial, mine in zip(result.trials, expected.trials, strict=True):
        assert trial["trial_median_ms"] == mine.trial_median_ms
        assert trial["sum_batch_execution_seconds"] == pytest.approx(
            sum(trial["latency_samples_ms"]) / 1000
        )
        assert trial["total_processed_inputs"] == 50
        assert trial["throughput_inputs_per_sec"] == pytest.approx(
            50 / trial["sum_batch_execution_seconds"]
        )
    assert result.aggregate == expected.to_dict()["aggregate"]
    assert result.aggregate["total_processed_inputs"] == 150
    assert result.aggregate["stability_flag"] == "stable"


def test_an_unstable_run_is_returned_and_flagged_not_rejected(bench):
    bench.samples = synthetic_samples(unstable=True)
    unstable = run_benchmark(cfg())
    assert unstable.status == "completed"
    assert unstable.aggregate["stability_flag"] == "unstable"
    assert unstable.aggregate["trial_median_spread_pct"] > 10.0
    assert [len(t["latency_samples_ms"]) for t in unstable.trials] == [50] * 3


def test_cpu_parity_is_not_applicable_and_cuda_parity_is_recorded(bench):
    assert run_benchmark(cfg("cpu")).parity["status"] == "not_applicable"
    cuda = run_benchmark(cfg("cuda:0"))
    assert cuda.parity["status"] == "passed"
    assert cuda.parity["compared_device"] == "cuda:0"
    assert cuda.execution["timing_mechanism"] == "cuda_synchronized_perf_counter_ns"


def test_memory_section_has_one_field_set_for_cpu_and_cuda(bench):
    cpu = run_benchmark(cfg("cpu")).memory
    cuda = run_benchmark(cfg("cuda:0")).memory
    assert cpu.keys() == cuda.keys()
    assert cpu["process_isolation"] == "shared_process"
    assert all(cpu[name] is None for name in memory._CUDA_INT_FIELDS)
    assert all(type(cuda[name]) is int for name in memory._CUDA_INT_FIELDS)


@pytest.mark.parametrize(("batch_size", "distinct"), [(1, 50), (8, 400), (32, 512)])
def test_fixture_section_records_hashes_and_the_cycling_disclosure(
    bench, batch_size, distinct
):
    section = run_benchmark(cfg(batch_size=batch_size)).fixture
    assert section["distinct_inputs_per_trial"] == distinct
    assert section["text_sha256"] == dataset.text_sha256(dataset.generate_texts())
    assert section["token_ids_sha256"] == "a" * 64
    assert section["attention_mask_sha256"] == "b" * 64
    assert section["fixture_id"] == "synthetic-sentiment-v1"
    assert section["seed"] == 42
    assert section["generator_version"] == dataset.GENERATOR_VERSION
    assert section["model_revision"] == PINNED_MODEL_REVISION
    assert section["truncated_count"] == 0


def test_model_and_tokenizer_metadata_are_recorded(result):
    assert result.model["resolved_attn_implementation"] == "sdpa"
    assert result.model["requested_attn_implementation"] == "sdpa"
    assert result.model["dtype"] == "float32"
    assert result.tokenizer["tokenizer_class"] == "BertTokenizer"


# --- serialization ---------------------------------------------------------------------------------


def test_strict_json_round_trip_gives_an_equal_result(result):
    text = result.to_json()
    json.loads(text, parse_constant=_refuse_constant)  # no NaN / Infinity tokens
    assert ExperimentResult.from_dict(json.loads(text)) == result
    assert ExperimentResult.from_dict(result.to_dict()).to_dict() == result.to_dict()


def _refuse_constant(name):
    raise AssertionError(f"non-strict JSON constant {name}")


def test_to_dict_is_a_copy_so_callers_cannot_alter_the_result(result):
    data = result.to_dict()
    data["trials"][0]["latency_samples_ms"][0] = -1.0
    data["config"]["batch_size"] = 99
    assert result.trials[0]["latency_samples_ms"][0] > 0
    assert result.config["batch_size"] == 1


def test_from_dict_does_not_share_state_with_its_input(result):
    data = result.to_dict()
    rebuilt = ExperimentResult.from_dict(data)
    data["trials"][0]["latency_samples_ms"][0] = -1.0
    assert rebuilt.trials[0]["latency_samples_ms"][0] > 0


def mutate(result, edit):
    data = copy.deepcopy(result.to_dict())
    edit(data)
    return data


REJECTED = {
    "missing-field": lambda d: d.pop("aggregate"),
    "unknown-field": lambda d: d.update(extra=1),
    "status-failed": lambda d: d.update(status="failed"),
    "status-running": lambda d: d.update(status="running"),
    "wrong-methodology": lambda d: d.update(
        methodology_id="inferencelab-protocol-v0.1"
    ),
    "bad-uuid": lambda d: d.update(experiment_id="not-a-uuid"),
    "uppercase-uuid": lambda d: d.update(experiment_id=EXPERIMENT_ID.upper()),
    "timestamp-not-iso": lambda d: d.update(created_at_utc="yesterday"),
    "timestamp-not-utc": lambda d: d.update(
        created_at_utc="2026-12-18T12:00:00.000000+01:00"
    ),
    "timestamp-naive": lambda d: d.update(created_at_utc="2026-12-18T12:00:00"),
    "finished-before-started": lambda d: d.update(
        finished_at_utc="2026-12-18T11:00:00.000000+00:00"
    ),
    "text-field-not-a-string": lambda d: d.update(status=1),
    "section-not-an-object": lambda d: d.update(memory=[]),
    "trials-not-a-list": lambda d: d.update(trials={}),
    "trial-not-an-object": lambda d: d.update(trials=[1, 2, 3]),
    "two-trials": lambda d: d["trials"].pop(),
    "short-trial": lambda d: d["trials"][1]["latency_samples_ms"].pop(),
    "samples-not-a-list": lambda d: d["trials"][0].update(latency_samples_ms=None),
    "failed-parity": lambda d: d["parity"].update(status="failed"),
    "malformed-parity": lambda d: d["parity"].update(surprise=1),
    "invalid-config": lambda d: d["config"].update(batch_size=3),
}


@pytest.mark.parametrize("name", REJECTED)
def test_from_dict_rejects_malformed_results(result, name):
    with pytest.raises(InferenceLabError) as raised:
        ExperimentResult.from_dict(mutate(result, REJECTED[name]))
    assert raised.value.code is ErrorCode.CONFIG_INVALID


@pytest.mark.parametrize("bad", [None, [], "result", 5])
def test_from_dict_rejects_a_non_object(bad):
    with pytest.raises(InferenceLabError) as raised:
        ExperimentResult.from_dict(bad)
    assert raised.value.code is ErrorCode.CONFIG_INVALID


@pytest.mark.parametrize("bad", [0.0, 0, -1.5, True, False, "1.0", None, [1.0]])
def test_from_dict_rejects_invalid_latency_sample_values(result, bad):
    data = mutate(
        result, lambda d: d["trials"][1]["latency_samples_ms"].__setitem__(7, bad)
    )
    with pytest.raises(InferenceLabError) as raised:
        ExperimentResult.from_dict(data)
    assert raised.value.code is ErrorCode.INVALID_MEASUREMENT


@pytest.fixture
def both_results(bench):
    return (
        run_benchmark(cfg("cpu")).to_dict(),
        run_benchmark(cfg("cuda:0")).to_dict(),
    )


def test_from_dict_accepts_matching_cpu_and_cuda_parity(both_results):
    cpu, cuda = both_results
    assert cpu["parity"]["status"] == "not_applicable"
    assert cuda["parity"]["status"] == "passed"
    for data in both_results:
        assert ExperimentResult.from_dict(data).to_dict() == data


@pytest.mark.parametrize(
    ("result_device", "section_from"),
    [("cuda", "cpu"), ("cpu", "cuda")],
    ids=["cuda-result-with-cpu-parity", "cpu-result-with-cuda-parity"],
)
def test_from_dict_rejects_parity_that_does_not_match_the_device(
    both_results, result_device, section_from
):
    sections = dict(zip(("cpu", "cuda"), both_results, strict=True))
    data = copy.deepcopy(sections[result_device])
    data["parity"] = copy.deepcopy(sections[section_from]["parity"])
    with pytest.raises(InferenceLabError) as raised:
        ExperimentResult.from_dict(data)
    assert raised.value.code is ErrorCode.CONFIG_INVALID
    assert "parity status" in str(raised.value)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_from_dict_rejects_non_finite_numbers(result, bad):
    data = mutate(
        result, lambda d: d["trials"][0]["latency_samples_ms"].__setitem__(0, bad)
    )
    with pytest.raises(InferenceLabError) as raised:
        ExperimentResult.from_dict(data)
    assert raised.value.code is ErrorCode.INVALID_MEASUREMENT


def test_to_json_refuses_non_finite_numbers(result):
    broken = ExperimentResult.from_dict(result.to_dict())
    broken.trials[0]["latency_samples_ms"][0] = math.inf
    with pytest.raises(ValueError):
        broken.to_json()


def test_the_default_experiment_id_is_a_fresh_uuid4():
    first, second = benchmark._new_experiment_id(), benchmark._new_experiment_id()
    assert uuid.UUID(first).version == 4
    assert first != second
    assert benchmark._utc_now().utcoffset().total_seconds() == 0


# --- repeated settings application (runtime check of a source-level expectation) -----------------


@pytest.fixture
def restore_global_settings():
    saved = (
        torch.get_float32_matmul_precision(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.get_num_threads(),
    )
    yield saved
    torch.set_float32_matmul_precision(saved[0])
    torch.backends.cuda.matmul.allow_tf32 = saved[1]
    torch.backends.cudnn.allow_tf32 = saved[2]
    torch.set_num_threads(saved[3])


def test_applying_the_execution_settings_twice_is_stable(restore_global_settings):
    """``run_benchmark`` applies the settings up front and ``run_timing`` (and the CUDA
    parity check) applies them again. This runs the real functions twice."""
    config = BenchmarkConfig(
        device="cpu", batch_size=1, cpu_threads=restore_global_settings[3]
    )
    first = (precision.apply_fp32_baseline(), timing.apply_cpu_threads(config))
    second = (precision.apply_fp32_baseline(), timing.apply_cpu_threads(config))
    assert first == second
    assert precision.read_precision_settings() == first[0]
    assert torch.get_num_threads() == config.cpu_threads
