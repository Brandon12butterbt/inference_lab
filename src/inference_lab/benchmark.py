"""Integrated headless benchmark: ``docs/BENCHMARK_PROTOCOL.md`` section 3, steps 1-11.

``run_benchmark(config)`` runs one configuration in-process (no subprocess, database
or UI) and returns a complete ``ExperimentResult``, or raises ``InferenceLabError``.
There is no partial result: a failure at any step propagates unchanged, nothing is
retried, trimmed or repaired, and no aggregate is built for a failed run.

Order (each step uses the component that owns it; none is re-implemented here):

1. Verify the device (``CUDA_UNAVAILABLE`` before any state change), then apply and
   read back the FP32 baseline and the CPU thread count. This happens before the
   tokenizer, the fixture or any model computation.
2. CUDA only: check the allocator backend (read-only); capture the hardware snapshot.
3. Load the tokenizer and verify the fixture against the manifest, then load the model.
4. Assemble and place batch positions 0-59, then run the untimed parity check (CUDA
   moves the model to the device; CPU records ``not_applicable``).
5. Capture the host RSS baseline, warm up and time 3 x 50 forwards, compute metrics,
   then run the separate memory pass.

``ExperimentResult`` is the typed outer record; its sections are JSON-compatible
dicts built from the components' own ``to_dict`` output. ``process_isolation`` is
``shared_process``: the subprocess worker arrives in M3.

Timestamps (UTC): ``created_at_utc`` when the call starts, ``started_at_utc`` at the
beginning of benchmark execution (before environment and model setup), and
``finished_at_utc`` after the memory pass. These are lifecycle metadata, distinct from
the measured inference durations, which come only from the timing module. Failures
raise, so the lifecycle ``status`` of a returned result is always ``completed``;
``error_code`` and ``error_message`` of Architecture section 4 apply to the failed rows
M3 stores and are not part of this success-only record.
"""

import copy
import json
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from inference_lab import (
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
from inference_lab.config import BenchmarkConfig
from inference_lab.errors import ErrorCode, InferenceLabError
from inference_lab.parity import ParityResult, ParityStatus

METHODOLOGY_ID = "inferencelab-protocol-v0.2"
STATUS_COMPLETED = "completed"

_TEXT_FIELDS = (
    "experiment_id",
    "status",
    "created_at_utc",
    "started_at_utc",
    "finished_at_utc",
    "methodology_id",
)
_DICT_SECTIONS = (
    "config",
    "model",
    "tokenizer",
    "fixture",
    "environment",
    "execution",
    "parity",
    "memory",
    "aggregate",
)
_LIST_SECTIONS = ("trials",)


@dataclass(frozen=True)
class ExperimentResult:
    """One completed benchmark run: configuration, metadata and measurements."""

    experiment_id: str
    status: str
    created_at_utc: str
    started_at_utc: str
    finished_at_utc: str
    methodology_id: str
    config: dict[str, Any]
    model: dict[str, Any]
    tokenizer: dict[str, Any]
    fixture: dict[str, Any]
    environment: dict[str, Any]
    execution: dict[str, Any]
    parity: dict[str, Any]
    trials: list[dict[str, Any]]
    memory: dict[str, Any]
    aggregate: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        """Strict JSON text: a NaN or infinity raises instead of being written."""
        return json.dumps(self.to_dict(), allow_nan=False, sort_keys=True)

    @classmethod
    def from_dict(cls, data: Any) -> "ExperimentResult":
        """Rebuild a result from ``to_dict`` output. Strict: every field must be
        present, none may be unknown, and nothing is completed or reinterpreted."""
        if not isinstance(data, dict):
            raise _invalid_result("must be a JSON object")
        expected = set(_TEXT_FIELDS + _DICT_SECTIONS + _LIST_SECTIONS)
        missing = sorted(expected - data.keys())
        unknown = sorted(data.keys() - expected)
        if missing or unknown:
            raise _invalid_result(
                f"missing fields {missing}, unknown fields {unknown}",
                {"missing": missing, "unknown": unknown},
            )
        for name in _TEXT_FIELDS:
            if type(data[name]) is not str:
                raise _invalid_result(f"{name} must be a string")
        for name in _DICT_SECTIONS:
            if not isinstance(data[name], dict):
                raise _invalid_result(f"{name} must be an object")
        if not isinstance(data["trials"], list) or not all(
            isinstance(t, dict) for t in data["trials"]
        ):
            raise _invalid_result("trials must be a list of objects")
        try:
            json.dumps(data, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise InferenceLabError(
                ErrorCode.INVALID_MEASUREMENT,
                f"Experiment result is not strict JSON: {exc}",
            ) from None

        if data["status"] != STATUS_COMPLETED:
            raise _invalid_result(f"status must be {STATUS_COMPLETED!r}")
        if data["methodology_id"] != METHODOLOGY_ID:
            raise _invalid_result(f"methodology_id must be {METHODOLOGY_ID!r}")
        try:
            if str(uuid.UUID(data["experiment_id"])) != data["experiment_id"]:
                raise ValueError("not in canonical form")
        except ValueError:
            raise _invalid_result("experiment_id must be a canonical UUID") from None
        created, started, finished = (
            _parse_utc(data[name])
            for name in ("created_at_utc", "started_at_utc", "finished_at_utc")
        )
        if not created <= started <= finished:
            raise _invalid_result(
                "timestamps must satisfy created <= started <= finished"
            )

        config = BenchmarkConfig.from_dict(data["config"])  # raises CONFIG_INVALID
        status = parity_status(data["parity"])
        if status is ParityStatus.FAILED:
            raise _invalid_result(
                "a completed result cannot hold a failed parity check"
            )
        # Protocol step 5: CUDA runs need a passed CPU/CUDA parity check; CPU runs have
        # no counterpart device, so theirs is not applicable.
        required = (
            ParityStatus.NOT_APPLICABLE
            if config.device == "cpu"
            else ParityStatus.PASSED
        )
        if status is not required:
            raise _invalid_result(
                f"a {config.device} result needs parity status {required.value!r}, "
                f"not {status.value!r}",
                {"device": config.device, "parity_status": status.value},
            )
        samples = [t.get("latency_samples_ms") for t in data["trials"]]
        if len(samples) != config.trials or any(
            not isinstance(s, list) or len(s) != config.measured_iterations_per_trial
            for s in samples
        ):
            raise _invalid_result(
                f"expected {config.trials} trials of "
                f"{config.measured_iterations_per_trial} samples"
            )
        # Same invariants as the live benchmark (finite, strictly positive numbers);
        # raises INVALID_MEASUREMENT, as for the non-finite check above.
        timing.validate_samples(
            samples, config.trials, config.measured_iterations_per_trial
        )
        return cls(**copy.deepcopy(data))


def parity_status(section: dict[str, Any]) -> ParityStatus:
    """Validate a parity section through ``ParityResult`` and return its status."""
    try:
        return ParityResult.from_dict(section).status
    except (TypeError, ValueError, KeyError) as exc:
        raise _invalid_result(f"parity section is not a ParityResult: {exc}") from None


def _invalid_result(
    message: str, details: dict[str, Any] | None = None
) -> InferenceLabError:
    return InferenceLabError(
        ErrorCode.CONFIG_INVALID, f"Invalid experiment result: {message}.", details
    )


def _parse_utc(text: str) -> datetime:
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        raise _invalid_result(f"{text!r} is not an ISO-8601 timestamp") from None
    if moment.utcoffset() != timedelta(0):
        raise _invalid_result(f"{text!r} is not a UTC timestamp")
    return moment


# --- thin seams (separate so tests can fix the clock and the id) ----------------------


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _new_experiment_id() -> str:
    return str(uuid.uuid4())


def _stamp(moment: datetime) -> str:
    return moment.isoformat(timespec="microseconds")


# --- result assembly -------------------------------------------------------------------


def _fixture_section(
    config: BenchmarkConfig,
    texts: list[str],
    fixture: Any,
    model_meta: models.ModelMetadata,
    tokenizer_meta: models.TokenizerMetadata,
) -> dict[str, Any]:
    return {
        "fixture_id": config.fixture_id,
        "seed": config.fixture_seed,
        "generator_version": dataset.GENERATOR_VERSION,
        "text_count": len(texts),
        "text_sha256": dataset.text_sha256(texts),
        "token_ids_sha256": fixture.token_ids_sha256,
        "attention_mask_sha256": fixture.attention_mask_sha256,
        "sequence_length": fixture.sequence_length,
        "model_revision": model_meta.resolved_revision,
        "tokenizer_revision": tokenizer_meta.resolved_revision,
        "real_token_length_min": fixture.real_length_min,
        "real_token_length_median": fixture.real_length_median,
        "real_token_length_max": fixture.real_length_max,
        "truncated_count": fixture.truncated_count,
        "distinct_inputs_per_trial": dataset.distinct_inputs_per_trial(
            config.batch_size
        ),
    }


def _trial_sections(measured: metrics.MetricsResult) -> list[dict[str, Any]]:
    return [
        {**asdict(trial), "latency_samples_ms": list(samples)}
        for trial, samples in zip(
            measured.trials, measured.latency_samples_ms, strict=True
        )
    ]


def _execution_section(timed: timing.TimingResult) -> dict[str, Any]:
    return {
        "timing_mechanism": timed.timing_mechanism,
        "warmup_forwards": timed.warmup_forwards,
        "warmup_positions": list(timed.warmup_positions),
        "measured_positions": list(timed.measured_positions),
        "memory_profile_positions": list(dataset.MEMORY_PROFILE_POSITIONS),
        "parity_position": dataset.PARITY_POSITION,
        "thread_settings": timed.thread_settings.to_dict(),
        "precision_settings": timed.precision_settings.to_dict(),
    }


# --- the benchmark ---------------------------------------------------------------------


def run_benchmark(config: BenchmarkConfig) -> ExperimentResult:
    """Run one configuration under the full protocol and return the complete result.

    Raises ``InferenceLabError`` (the failing component's own code) and returns no
    partial result. Iteration counts are not parameters: ``BenchmarkConfig`` accepts
    only the protocol values.
    """
    if not isinstance(config, BenchmarkConfig):
        raise InferenceLabError(
            ErrorCode.CONFIG_INVALID,
            f"run_benchmark needs a BenchmarkConfig (got {type(config).__name__}).",
        )
    created = _utc_now()
    experiment_id = _new_experiment_id()
    # Lifecycle timestamp: the start of benchmark execution, before any environment or
    # model setup. It is wall-clock metadata and is never used for inference timing.
    started = _utc_now()
    cuda = config.device != "cpu"

    # Step 1: the device first (no state is changed for an unavailable GPU), then the
    # execution settings, before the tokenizer, the fixture or any model computation.
    if cuda:
        models.require_cuda_available(config.device)
    precision.apply_fp32_baseline()
    timing.apply_cpu_threads(config)
    if cuda:
        memory.check_allocator()
    environment = hardware.capture_hardware(config)

    # Steps 2-3: fixture verified against the manifest, then the pinned model.
    tokenizer, tokenizer_meta = models.load_tokenizer(config)
    texts = dataset.generate_texts(config.fixture_seed)
    fixture = manifest.verify_fixture(tokenizer, tokenizer_meta, texts=texts)
    model, model_meta = models.load_model(config)

    # Step 4 and the untimed parity check (step 5).
    inputs = input_prep.prepare_inputs(config, fixture)
    parity_result, _ = parity.run_parity_check(config, model, fixture)

    # Steps 6-10: host baseline before warm-up, timing, metrics, then the memory pass.
    host_baseline = memory.capture_host_baseline()
    timed = timing.run_timing(config, model, inputs)
    measured = metrics.compute_metrics_from_timing(timed)
    profile = memory.profile_memory(config, model, inputs, host_baseline)
    finished = _utc_now()

    result = ExperimentResult(
        experiment_id=experiment_id,
        status=STATUS_COMPLETED,
        created_at_utc=_stamp(created),
        started_at_utc=_stamp(started),
        finished_at_utc=_stamp(finished),
        methodology_id=METHODOLOGY_ID,
        config=config.to_dict(),
        model=model_meta.to_dict(),
        tokenizer=tokenizer_meta.to_dict(),
        fixture=_fixture_section(config, texts, fixture, model_meta, tokenizer_meta),
        environment=environment,
        execution=_execution_section(timed),
        parity=parity_result.to_dict(),
        trials=_trial_sections(measured),
        memory=profile.to_dict(),
        aggregate=measured.to_dict()["aggregate"],
    )
    # Last guard: the result must be strict JSON (no NaN, no infinity, no foreign type).
    try:
        result.to_json()
    except (TypeError, ValueError) as exc:
        raise InferenceLabError(
            ErrorCode.INVALID_MEASUREMENT,
            f"The benchmark result is not strict JSON: {exc}",
        ) from None
    return result
