"""Configuration-level memory profile (one per experiment, not per trial).

Implements ``docs/BENCHMARK_PROTOCOL.md`` section 5. It is a separate, untimed pass
that runs after all timed trials: 10 forwards over batch positions 10-19 under
``torch.inference_mode()``, with no background sampling.

* Host (every run): ``psutil`` RSS before warm-up (``capture_host_baseline``, called
  by the caller *before* warm-up), RSS after the pass and the Windows ``peak_wset``
  high-water mark. The after-pass RSS and ``peak_wset`` come from one
  ``memory_info()`` snapshot. Host reads are best-effort: an unobtainable value is
  ``None``.
* CUDA (CUDA runs only): PyTorch allocator statistics for this process, native
  allocator only. They are not total VRAM use and exclude the CUDA context.

Unavailable values are ``None`` (JSON ``null``); "N/A" is a UI label. Readings are
validated with exact integer comparisons in ``0 .. 2**63 - 1``; nothing is converted
to float64, clamped, repaired or estimated. A CPU run never calls a CUDA API.
Diagnostics in errors are JSON-compatible: a safe integer is kept as is, anything
else is described by type (and bit length for an integer), never by ``repr``.
"""

import os
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any

import psutil
import torch

from inference_lab import inputs as input_prep
from inference_lab.config import BenchmarkConfig
from inference_lab.dataset import MEMORY_PROFILE_POSITIONS
from inference_lab.errors import ErrorCode, InferenceLabError
from inference_lab.inputs import PreparedInputs

INT64_MAX = 2**63 - 1
PROCESS_ISOLATION_VALUES = ("shared_process", "subprocess")
DEFAULT_PROCESS_ISOLATION = "shared_process"
ALLOCATOR_CONF_VARS = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
NO_CACHING_VAR = "PYTORCH_NO_CUDA_MEMORY_CACHING"
# Assumed to match PyTorch's boolean environment parsing; see the test notes.
_TRUE_VALUES = frozenset({"1", "true", "yes", "y", "on"})
NATIVE_BACKEND = "native"

METHOD = (
    "Separate untimed pass after all timed trials: "
    f"{len(MEMORY_PROFILE_POSITIONS)} forwards over batch positions "
    f"{MEMORY_PROFILE_POSITIONS.start}-{MEMORY_PROFILE_POSITIONS.stop - 1} under "
    "torch.inference_mode(); no background sampling."
)
SCOPE = (
    "Host process: psutil RSS and Windows peak working set of the benchmark process "
    "(Python, PyTorch libraries, weights, allocator caches); not model RAM and not "
    "system-wide memory. CUDA: PyTorch native-allocator statistics for this process; "
    "not total VRAM use, excluding the CUDA context and other processes."
)

_CUDA_INT_FIELDS = (
    "cuda_allocated_baseline_bytes",
    "cuda_reserved_baseline_bytes",
    "cuda_peak_allocated_bytes",
    "cuda_peak_reserved_bytes",
    "cuda_peak_allocated_above_baseline_bytes",
    "cuda_peak_reserved_above_baseline_bytes",
)


@dataclass(frozen=True)
class MemoryProfile:
    """The configuration-level memory profile. The field set is the same for every
    run; ``None`` means unavailable (host) or not applicable (CUDA fields on a CPU
    run). A completed CUDA profile has all six CUDA byte counts."""

    host_rss_baseline_bytes: int | None
    host_rss_after_profile_bytes: int | None
    host_rss_delta_bytes: int | None
    host_peak_working_set_bytes: int | None
    process_isolation: str
    cuda_allocated_baseline_bytes: int | None
    cuda_reserved_baseline_bytes: int | None
    cuda_peak_allocated_bytes: int | None
    cuda_peak_reserved_bytes: int | None
    cuda_peak_allocated_above_baseline_bytes: int | None
    cuda_peak_reserved_above_baseline_bytes: int | None
    cuda_allocator_backend: str | None
    cuda_allocator_settings: dict[str, str | None] | None
    method: str
    scope: str

    def __post_init__(self) -> None:
        present = [getattr(self, name) is not None for name in _CUDA_INT_FIELDS]
        backend = self.cuda_allocator_backend is not None
        settings = self.cuda_allocator_settings is not None
        if not (all(present) == any(present) == backend == settings):
            raise InferenceLabError(
                ErrorCode.INVALID_MEASUREMENT,
                "A memory profile must have either all CUDA fields (six byte counts, "
                "allocator backend and settings) or none of them.",
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --- safe diagnostics ---------------------------------------------------------------


def describe_reading(value: Any) -> Any:
    """A JSON-compatible, bounded description of a reading for error details.

    A true ``int`` within the signed 64-bit range is preserved. Any other value is
    described by type, plus the bit length for an oversized integer; ``repr`` and
    ``str`` of an arbitrary value are never used.
    """
    if type(value) is int:
        if -(2**63) <= value <= INT64_MAX:
            return value
        return {"type": "int", "bits": value.bit_length()}
    return {"type": type(value).__name__}


def _is_byte_count(value: Any) -> bool:
    return type(value) is int and 0 <= value <= INT64_MAX


def _invalid(message: str, readings: dict[str, Any], violations: list[str]):
    return InferenceLabError(
        ErrorCode.INVALID_MEASUREMENT,
        f"{message}: {'; '.join(violations)}",
        {
            "readings": {k: describe_reading(v) for k, v in readings.items()},
            "violations": list(violations),
        },
    )


# --- seams (separate so tests run without CUDA and without a real process) -----------


def _process_memory() -> Any:
    return psutil.Process().memory_info()


def _allocator_backend() -> str:
    return torch.cuda.memory.get_allocator_backend()


def _env(name: str) -> str | None:
    return os.environ.get(name)


def _empty_cache() -> None:
    torch.cuda.empty_cache()


def _reset_peak(device: str) -> None:
    torch.cuda.reset_peak_memory_stats(device)


def _memory_allocated(device: str) -> int:
    return torch.cuda.memory_allocated(device)


def _memory_reserved(device: str) -> int:
    return torch.cuda.memory_reserved(device)


def _max_memory_allocated(device: str) -> int:
    return torch.cuda.max_memory_allocated(device)


def _max_memory_reserved(device: str) -> int:
    return torch.cuda.max_memory_reserved(device)


# --- host memory -----------------------------------------------------------------------


def _host_snapshot() -> tuple[Any, Any]:
    """``(rss, peak_wset)`` from ONE ``memory_info()`` call; ``None`` if unobtainable.

    A reading that is obtained but not a valid byte count is returned as is so the
    caller can reject it; only failure to obtain a value gives ``None``.
    """
    try:
        info = _process_memory()
    except (psutil.Error, OSError):
        return None, None
    return getattr(info, "rss", None), getattr(info, "peak_wset", None)


def _validate_host(rss: Any, peak: Any, what: str) -> None:
    readings = {"rss": rss, "peak_working_set": peak}
    violations = [
        f"{name} is not an integer in 0..2**63-1"
        for name, value in readings.items()
        if value is not None and not _is_byte_count(value)
    ]
    if (
        not violations
        and rss is not None
        and peak is not None
        and peak < rss  # same snapshot: the high-water mark cannot be below RSS
    ):
        violations.append("peak working set is below RSS in the same snapshot")
    if violations:
        raise _invalid(
            f"Inconsistent host memory reading ({what})", readings, violations
        )


def capture_host_baseline() -> int | None:
    """RSS of this process, to be captured after model placement and batch
    assembly and *before* warm-up. ``None`` if it cannot be obtained."""
    rss, _ = _host_snapshot()
    if rss is not None and not _is_byte_count(rss):
        raise _invalid(
            "Inconsistent host memory reading (baseline)",
            {"rss": rss},
            ["rss is not an integer in 0..2**63-1"],
        )
    return rss


# --- allocator support and CUDA readings ---------------------------------------------------


def check_allocator() -> tuple[str, dict[str, str | None]]:
    """Return ``(backend, settings)`` or raise ``CONFIG_INVALID``.

    Only the native caching allocator is supported. Native tuning options such as
    ``expandable_segments`` are accepted and recorded. Any other or unrecognized
    backend, or caching explicitly disabled, is refused. Settings are read, never
    changed, and this runs before any allocator state is modified.
    """
    try:
        backend = _allocator_backend()
    except RuntimeError as exc:
        raise InferenceLabError(
            ErrorCode.CUDA_RUNTIME_ERROR,
            f"Cannot determine the CUDA allocator backend: {exc}",
        ) from None
    settings = {name: _env(name) for name in (*ALLOCATOR_CONF_VARS, NO_CACHING_VAR)}
    if backend != NATIVE_BACKEND:
        shown = backend[:64] if type(backend) is str else describe_reading(backend)
        raise InferenceLabError(
            ErrorCode.CONFIG_INVALID,
            "Memory profiling is validated for the native CUDA allocator only; the "
            "allocator backend is not 'native'. Allocator settings are not changed.",
            {"allocator_backend": shown, "allocator_settings": settings},
        )
    disabled = settings[NO_CACHING_VAR]
    if disabled is not None and disabled.strip().lower() in _TRUE_VALUES:
        raise InferenceLabError(
            ErrorCode.CONFIG_INVALID,
            f"Memory profiling requires the CUDA caching allocator; {NO_CACHING_VAR} "
            "disables caching. Allocator settings are not changed.",
            {"allocator_backend": backend, "allocator_settings": settings},
        )
    return backend, settings


def validate_cuda_readings(
    allocated_baseline: Any,
    reserved_baseline: Any,
    peak_allocated: Any,
    peak_reserved: Any,
) -> tuple[int, int]:
    """Exact-integer consistency checks; returns the two above-baseline values.

    Raises ``INVALID_MEASUREMENT`` (details keep the readings in safe form) if a
    reading is not an integer in ``0..2**63-1``, allocated exceeds reserved at the
    baseline or at the peak, a peak is below its baseline, or the allocated baseline
    is zero (the model weights and prepared device batches are resident).
    """
    readings = {
        "cuda_allocated_baseline_bytes": allocated_baseline,
        "cuda_reserved_baseline_bytes": reserved_baseline,
        "cuda_peak_allocated_bytes": peak_allocated,
        "cuda_peak_reserved_bytes": peak_reserved,
    }
    violations = [
        f"{name} is not an integer in 0..2**63-1"
        for name, value in readings.items()
        if not _is_byte_count(value)
    ]
    if not violations:
        if allocated_baseline > reserved_baseline:
            violations.append("allocated baseline exceeds reserved baseline")
        if peak_allocated > peak_reserved:
            violations.append("peak allocated exceeds peak reserved")
        if peak_allocated < allocated_baseline:
            violations.append("peak allocated is below the allocated baseline")
        if peak_reserved < reserved_baseline:
            violations.append("peak reserved is below the reserved baseline")
        if allocated_baseline == 0:
            violations.append("allocated baseline is zero")
    if violations:
        raise _invalid("Inconsistent CUDA allocator readings", readings, violations)
    return peak_allocated - allocated_baseline, peak_reserved - reserved_baseline


@contextmanager
def _cuda_errors(stage: str):
    try:
        yield
    except torch.cuda.OutOfMemoryError as exc:
        raise InferenceLabError(
            ErrorCode.CUDA_OOM, f"Out of GPU memory {stage}: {exc}"
        ) from None
    except RuntimeError as exc:
        raise InferenceLabError(
            ErrorCode.CUDA_RUNTIME_ERROR, f"CUDA error {stage}: {exc}"
        ) from None


# --- the pass ------------------------------------------------------------------------------


def _check_arguments(host_rss_baseline_bytes: Any, process_isolation: Any) -> None:
    if (
        type(process_isolation) is not str
        or process_isolation not in PROCESS_ISOLATION_VALUES
    ):
        raise InferenceLabError(
            ErrorCode.CONFIG_INVALID,
            f"process_isolation must be one of {list(PROCESS_ISOLATION_VALUES)}.",
            {"process_isolation": describe_reading(process_isolation)},
        )
    if host_rss_baseline_bytes is not None and not _is_byte_count(
        host_rss_baseline_bytes
    ):
        raise _invalid(
            "Invalid supplied host RSS baseline",
            {"host_rss_baseline_bytes": host_rss_baseline_bytes},
            ["host_rss_baseline_bytes is not None or an integer in 0..2**63-1"],
        )


def _run_forwards(model: Any, inputs: PreparedInputs, cuda: bool) -> None:
    try:
        with torch.inference_mode():
            for position in MEMORY_PROFILE_POSITIONS:
                batch = inputs.batches[position]
                model(input_ids=batch.input_ids, attention_mask=batch.attention_mask)
    except torch.cuda.OutOfMemoryError as exc:
        raise InferenceLabError(
            ErrorCode.CUDA_OOM, f"Out of GPU memory during the memory profile: {exc}"
        ) from None
    except RuntimeError as exc:
        code = ErrorCode.CUDA_RUNTIME_ERROR if cuda else ErrorCode.INVALID_MEASUREMENT
        raise InferenceLabError(
            code, f"Forward pass failed during the memory profile: {exc}"
        ) from None


def profile_memory(
    config: BenchmarkConfig,
    model: Any,
    inputs: PreparedInputs,
    host_rss_baseline_bytes: int | None,
    process_isolation: str = DEFAULT_PROCESS_ISOLATION,
) -> MemoryProfile:
    """Run the memory-profile pass and return the profile, or raise.

    ``host_rss_baseline_bytes`` comes from ``capture_host_baseline`` called before
    warm-up. The supplied baseline and ``process_isolation`` are validated before any
    profiling work. ``model`` must be in eval mode on ``config.device``. Any failure
    raises and no partial profile is returned.
    """
    _check_arguments(host_rss_baseline_bytes, process_isolation)
    input_prep.check_inputs(config, model, inputs)
    cuda = config.device != "cpu"
    device = config.device

    backend = settings = None
    cuda_baseline = None
    if cuda:
        backend, settings = check_allocator()  # before any allocator state changes
        with _cuda_errors("preparing the CUDA memory baseline"):
            input_prep.synchronize(device)
            _empty_cache()
            _reset_peak(device)
            cuda_baseline = (_memory_allocated(device), _memory_reserved(device))

    _run_forwards(model, inputs, cuda)

    cuda_values = None
    if cuda:
        with _cuda_errors("reading the CUDA memory peaks"):
            input_prep.synchronize(device)
            peaks = (_max_memory_allocated(device), _max_memory_reserved(device))
        above = validate_cuda_readings(*cuda_baseline, *peaks)
        cuda_values = (*cuda_baseline, *peaks, *above)

    rss_after, peak_wset = _host_snapshot()
    _validate_host(rss_after, peak_wset, "after the profile")
    delta = (
        None
        if rss_after is None or host_rss_baseline_bytes is None
        else rss_after - host_rss_baseline_bytes
    )
    return MemoryProfile(
        host_rss_baseline_bytes=host_rss_baseline_bytes,
        host_rss_after_profile_bytes=rss_after,
        host_rss_delta_bytes=delta,
        host_peak_working_set_bytes=peak_wset,
        process_isolation=process_isolation,
        **dict(zip(_CUDA_INT_FIELDS, cuda_values or (None,) * 6, strict=True)),
        cuda_allocator_backend=backend,
        cuda_allocator_settings=settings,
        method=METHOD,
        scope=SCOPE,
    )
