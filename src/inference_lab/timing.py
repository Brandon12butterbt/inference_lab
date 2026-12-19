"""Forward-pass timing component.

Implements ``docs/BENCHMARK_PROTOCOL.md`` section 3, steps 6 and 7 (warm-up,
timed trials) and the sample validation of step 8. Input preparation (step 4) lives
in ``inputs.py``. Metrics,
the memory profile, environment metadata and orchestration live elsewhere (M2.2+).

Timing mechanism (methodology: synchronized host wall clock, not CUDA events):

* CPU:  ``t0 = perf_counter_ns(); forward; t1 = perf_counter_ns()``
* CUDA: ``synchronize(device); t0 = perf_counter_ns(); forward;
  synchronize(device); t1 = perf_counter_ns()``

Elapsed milliseconds are ``(t1 - t0) / 1_000_000``. Because CUDA launches are
asynchronous, the synchronize before ``t0`` drains earlier work and the one before
``t1`` waits for this forward to finish; without them the host would time only
kernel *dispatch*. Nothing else (tokenizing, slicing, device transfers, reading
logits, ``.item()``, printing, statistics) happens between the two timestamps;
all inputs are assembled and placed on the device beforehand by ``prepare_inputs``.
"""

import gc
import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch

from inference_lab import inputs as input_prep
from inference_lab.config import BenchmarkConfig
from inference_lab.dataset import MEASURED_POSITIONS, WARMUP_POSITIONS
from inference_lab.errors import ErrorCode, InferenceLabError
from inference_lab.inputs import PreparedBatch, PreparedInputs
from inference_lab.parity import NUM_LABELS
from inference_lab.precision import PrecisionSettings, apply_fp32_baseline

NS_PER_MS = 1_000_000
TIMING_MECHANISM_CPU = "perf_counter_ns"
TIMING_MECHANISM_CUDA = "cuda_synchronized_perf_counter_ns"


@dataclass(frozen=True)
class ThreadSettings:
    """CPU intra-op thread count requested by the config and the effective one."""

    requested: int
    effective: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TimingResult:
    """Raw timing output of one configuration (not the final M2 result contract)."""

    device: str
    batch_size: int
    timing_mechanism: str
    warmup_forwards: int
    warmup_positions: list[int]
    measured_positions: list[int]
    latency_samples_ms: list[list[float]]
    thread_settings: ThreadSettings
    precision_settings: PrecisionSettings

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --- thin seam (separate so tests can use a fake clock; the device seams live in
# ``inputs.py``) ---------------------------------------------------------------------


def _clock() -> int:
    return time.perf_counter_ns()


# --- execution controls ------------------------------------------------------------


def apply_cpu_threads(config: BenchmarkConfig) -> ThreadSettings:
    """Set ``torch.set_num_threads(config.cpu_threads)`` and read it back.

    The count is never capped or altered. A mismatch between requested and
    effective values fails the run (``CONFIG_INVALID``); inter-op threads, CPU
    affinity and power settings are not touched.
    """
    requested = config.cpu_threads
    try:
        torch.set_num_threads(requested)
        effective = int(torch.get_num_threads())
    except (RuntimeError, ValueError) as exc:
        raise InferenceLabError(
            ErrorCode.CONFIG_INVALID,
            f"Cannot set the CPU intra-op thread count to {requested}: {exc}",
        ) from None
    if effective != requested:
        raise InferenceLabError(
            ErrorCode.CONFIG_INVALID,
            f"CPU intra-op threads: requested {requested} but PyTorch reports "
            f"{effective}.",
            {"requested": requested, "effective": effective},
        )
    return ThreadSettings(requested=requested, effective=effective)


# --- sample validation ------------------------------------------------------------------


def _int_exceeds_float64(value: int) -> bool:
    """True if ``value`` is an ``int`` that cannot be converted to a finite float64.

    Python ints are unbounded; ``math.isfinite`` and ``float`` raise
    ``OverflowError`` for them, so this is decided before any such call.
    """
    try:
        float(value)
    except OverflowError:
        return True
    return False


def validate_samples(samples: list[list[float]], trials: int, per_trial: int) -> None:
    """Raise ``INVALID_MEASUREMENT`` unless there are ``trials`` x ``per_trial``
    finite, strictly positive samples.

    An ``int`` too large for a float64 is reported as an invalid sample. It is
    described by its bit length, never by ``repr``: ``repr`` of an int with more
    than 4300 digits raises ``ValueError``.
    """
    problems = []
    if len(samples) != trials:
        problems.append(f"expected {trials} trials, got {len(samples)}")
    for t, trial in enumerate(samples):
        if len(trial) != per_trial:
            problems.append(f"trial {t} has {len(trial)} samples, expected {per_trial}")
        for i, value in enumerate(trial):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                problems.append(f"trial {t} sample {i} is not a number: {value!r}")
            elif isinstance(value, int) and _int_exceeds_float64(value):
                problems.append(
                    f"trial {t} sample {i} is an integer of {value.bit_length()} bits, "
                    "too large to be a finite float64"
                )
            elif not math.isfinite(value) or value <= 0:
                problems.append(
                    f"trial {t} sample {i} is not finite and strictly positive: {value!r}"
                )
    if problems:
        shown = problems[:10]
        raise InferenceLabError(
            ErrorCode.INVALID_MEASUREMENT,
            "Invalid latency samples: "
            + "; ".join(shown)
            + (
                f"; ... ({len(problems)} problems in total)"
                if len(problems) > 10
                else ""
            ),
            {"problems": problems},
        )


# --- timed loops ---------------------------------------------------------------------------


def _invalid_output(
    message: str, details: dict[str, Any] | None = None
) -> InferenceLabError:
    return InferenceLabError(
        ErrorCode.INVALID_MEASUREMENT,
        f"Invalid output from the first warm-up forward: {message}",
        details,
    )


def check_cpu_output(output: Any, batch_size: int) -> None:
    """Raise ``INVALID_MEASUREMENT`` unless a CPU forward's output is usable logits.

    Untimed. Called on the first warm-up forward only, so it adds no forward and
    nothing inside the timed region. Requires a ``logits`` tensor of shape
    ``(batch_size, NUM_LABELS)``, dtype float32, with every value finite. Diagnostics
    are bounded and JSON-compatible: the output's type name, never its contents.
    """
    logits = getattr(output, "logits", None)
    if not isinstance(logits, torch.Tensor):
        raise _invalid_output(
            f"no logits tensor (output type {type(output).__name__}, logits type "
            f"{type(logits).__name__}).",
            {
                "output_type": type(output).__name__,
                "logits_type": type(logits).__name__,
            },
        )
    expected = (batch_size, NUM_LABELS)
    if tuple(logits.shape) != expected:
        raise _invalid_output(
            f"logits shape {tuple(logits.shape)}, expected {expected}.",
            {"shape": list(logits.shape), "expected_shape": list(expected)},
        )
    if logits.dtype != torch.float32:
        raise _invalid_output(
            f"logits dtype {logits.dtype}, expected torch.float32.",
            {"dtype": str(logits.dtype), "expected_dtype": "torch.float32"},
        )
    if not bool(torch.isfinite(logits).all()):
        raise _invalid_output("logits contain NaN or infinite values.")


def _warmup(model: Any, inputs: PreparedInputs, cuda: bool) -> None:
    for position in WARMUP_POSITIONS:
        batch = inputs.batches[position]
        output = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask)
        # CPU only: on CUDA a finiteness check would need a host synchronization the
        # warm-up does not otherwise perform; the parity check covers CUDA outputs.
        if position == WARMUP_POSITIONS.start and not cuda:
            check_cpu_output(output, inputs.batch_size)
    if cuda:
        input_prep.synchronize(inputs.device)


def _trial_cpu(model: Any, batches: tuple[PreparedBatch, ...]) -> list[float]:
    clock = _clock
    elapsed = []
    for batch in batches:
        input_ids, attention_mask = batch.input_ids, batch.attention_mask
        start = clock()
        model(input_ids=input_ids, attention_mask=attention_mask)
        end = clock()
        elapsed.append((end - start) / NS_PER_MS)
    return elapsed


def _trial_cuda(
    model: Any, batches: tuple[PreparedBatch, ...], device: str
) -> list[float]:
    clock = _clock
    synchronize = input_prep.synchronize
    elapsed = []
    for batch in batches:
        input_ids, attention_mask = batch.input_ids, batch.attention_mask
        synchronize(device)
        start = clock()
        model(input_ids=input_ids, attention_mask=attention_mask)
        synchronize(device)
        end = clock()
        elapsed.append((end - start) / NS_PER_MS)
    return elapsed


def _run_trial(model: Any, inputs: PreparedInputs, cuda: bool) -> list[float]:
    """One trial: GC collected outside timing, cyclic GC off for the trial."""
    batches = inputs.batches[MEASURED_POSITIONS.start : MEASURED_POSITIONS.stop]
    gc.collect()
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        if cuda:
            return _trial_cuda(model, batches, inputs.device)
        return _trial_cpu(model, batches)
    finally:
        if gc_was_enabled:
            gc.enable()


# --- public entry point ---------------------------------------------------------------------


def run_timing(
    config: BenchmarkConfig, model: Any, inputs: PreparedInputs
) -> TimingResult:
    """Warm up, then time 3 x 50 forwards of ``model`` over the prepared batches.

    ``model`` must already be loaded, in eval mode and on ``config.device``;
    ``inputs`` come from ``prepare_inputs``. Applies and verifies the FP32 baseline
    and the CPU thread count first. Any failure raises and no partial result is
    returned; samples are never retried or discarded.
    """
    input_prep.check_inputs(config, model, inputs)
    precision_settings = apply_fp32_baseline()
    thread_settings = apply_cpu_threads(config)
    cuda = config.device != "cpu"

    samples: list[list[float]] = []
    try:
        with torch.inference_mode():
            _warmup(model, inputs, cuda)
            for _ in range(config.trials):
                samples.append(_run_trial(model, inputs, cuda))
    except torch.cuda.OutOfMemoryError as exc:
        raise InferenceLabError(
            ErrorCode.CUDA_OOM, f"Out of GPU memory during timing: {exc}"
        ) from None
    except RuntimeError as exc:
        code = ErrorCode.CUDA_RUNTIME_ERROR if cuda else ErrorCode.INVALID_MEASUREMENT
        raise InferenceLabError(
            code, f"Forward pass failed during timing: {exc}"
        ) from None

    validate_samples(samples, config.trials, config.measured_iterations_per_trial)
    return TimingResult(
        device=config.device,
        batch_size=config.batch_size,
        timing_mechanism=TIMING_MECHANISM_CUDA if cuda else TIMING_MECHANISM_CPU,
        warmup_forwards=len(WARMUP_POSITIONS),
        warmup_positions=list(WARMUP_POSITIONS),
        measured_positions=list(MEASURED_POSITIONS),
        latency_samples_ms=samples,
        thread_settings=thread_settings,
        precision_settings=precision_settings,
    )
