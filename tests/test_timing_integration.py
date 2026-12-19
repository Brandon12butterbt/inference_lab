"""OPT-IN real-model timing smoke test (needs the cached model; CUDA test needs a GPU).

Skipped in the ordinary ``pytest`` run. To run it (cache-only and offline, per
``conftest.py``)::

    $env:INFERENCE_LAB_RUN_MODEL_INTEGRATION = "1"
    .\\.venv\\Scripts\\python.exe -m pytest tests/test_timing_integration.py -v -s

These are exploratory M2.1 runs of the timing component only. They are NOT
finalized protocol results: metrics, the memory profile and the full environment
metadata are not integrated yet, and nothing is stored. Assertions check structure
only, never speed.
"""

import math
import os
import statistics

import pytest
import torch

from inference_lab import inputs as input_prep
from inference_lab import models, timing
from inference_lab.config import BenchmarkConfig
from inference_lab.manifest import verify_fixture
from inference_lab.parity import ParityStatus, run_parity_check

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("INFERENCE_LAB_RUN_MODEL_INTEGRATION") != "1",
        reason="opt-in: set INFERENCE_LAB_RUN_MODEL_INTEGRATION=1 (cache-only, needs "
        "the cached model; the CUDA test also needs a CUDA GPU)",
    ),
]


def summarize(result):
    print(
        f"EXPLORATORY M2.1 timing (not a protocol result): device={result.device} "
        f"batch_size={result.batch_size} mechanism={result.timing_mechanism} "
        f"warmups={result.warmup_forwards} "
        f"trials={len(result.latency_samples_ms)} "
        f"samples/trial={[len(t) for t in result.latency_samples_ms]}"
    )
    print("threads:", result.thread_settings.to_dict())
    print(
        "precision:",
        result.precision_settings.float32_matmul_precision,
        "cuda_matmul_tf32=",
        result.precision_settings.cuda_matmul_allow_tf32,
        "cudnn_tf32=",
        result.precision_settings.cudnn_allow_tf32,
    )
    for i, trial in enumerate(result.latency_samples_ms):
        print(
            f"trial {i}: min={min(trial):.3f} median={statistics.median(trial):.3f} "
            f"max={max(trial):.3f} ms; first 5 raw = "
            f"{[round(s, 3) for s in trial[:5]]}"
        )


def check_structure(result, device):
    assert result.device == device
    assert result.warmup_forwards == 10
    assert len(result.latency_samples_ms) == 3
    assert all(len(t) == 50 for t in result.latency_samples_ms)
    assert all(s > 0 for t in result.latency_samples_ms for s in t)
    assert result.thread_settings.requested == result.thread_settings.effective


@pytest.mark.slow
def test_real_cpu_timing_smoke_batch_4():
    config = BenchmarkConfig(device="cpu", batch_size=4)
    model, _ = models.load_model(config)
    tokenizer, tokenizer_meta = models.load_tokenizer(config)
    fixture = verify_fixture(tokenizer, tokenizer_meta)  # before any execution

    inputs = input_prep.prepare_inputs(config, fixture)
    result = timing.run_timing(config, model, inputs)
    summarize(result)
    check_structure(result, "cpu")
    assert result.timing_mechanism == "perf_counter_ns"


@pytest.mark.gpu
@pytest.mark.slow
def test_real_cuda_timing_smoke_batch_4():
    # Checked here, after the opt-in gate, so ordinary collection never queries CUDA.
    if not models.cuda_available():
        pytest.skip("no CUDA device available on this machine")
    config = BenchmarkConfig(device="cuda:0", batch_size=4)
    model, _ = models.load_model(config)
    tokenizer, tokenizer_meta = models.load_tokenizer(config)
    fixture = verify_fixture(tokenizer, tokenizer_meta)  # before any execution

    parity, _ = run_parity_check(config, model, fixture)  # moves the model to CUDA
    assert parity.status is ParityStatus.PASSED
    print(
        f"parity passed on {parity.compared_device_name}: "
        f"max_abs_diff={parity.max_abs_diff:.3e}"
    )

    inputs = input_prep.prepare_inputs(config, fixture)
    result = timing.run_timing(config, model, inputs)
    summarize(result)
    check_structure(result, "cuda:0")
    assert result.timing_mechanism == "cuda_synchronized_perf_counter_ns"


# --- synchronized timing is not dispatch-only (Protocol section 9) -----------------------
#
# Needs a CUDA GPU but no model. The workload is fixed (no calibration, no resizing, no
# retry) and the acceptance criteria are specific to this test and not yet validated on
# real hardware; a failure is reported, never worked around. Each observation runs the
# same workload on the same inputs. The production observation drives the real
# ``timing._trial_cuda`` (synchronize, clock, forward, synchronize, clock); the control
# is the same sequence without the synchronize after the forward. A CUDA event recorded
# after the last matmul is queried (non-blocking) straight after each measurement: a
# pending event proves the GPU was still working when the clock was read.

MATRIX_SIZE = 2048
MATMULS_PER_OBSERVATION = 16
MATCHED_PAIRS = 7
MIN_PENDING_CONTROLS = 4
MIN_MEDIAN_RATIO = 2.0
WARMUP_OBSERVATIONS = 3


class MatmulWorkload:
    """16 FP32 2048 x 2048 matmuls into preallocated buffers, then one CUDA event."""

    def __init__(self, device):
        generator = torch.Generator(device=device).manual_seed(0)
        scale = 1.0 / math.sqrt(MATRIX_SIZE)
        shape = (MATRIX_SIZE, MATRIX_SIZE)
        self.weight = torch.randn(shape, device=device, generator=generator) * scale
        self.first = torch.randn(shape, device=device, generator=generator)
        self.second = torch.empty(shape, device=device)
        self.event = torch.cuda.Event()

    def __call__(self, input_ids, attention_mask):
        source, target = self.first, self.second
        for _ in range(MATMULS_PER_OBSERVATION):
            torch.mm(source, self.weight, out=target)
            source, target = target, source
        self.event.record()


def synchronized_observation(workload, batches, device):
    """Production path: ``(elapsed_ms, completed_after_measurement)``."""
    (elapsed,) = timing._trial_cuda(workload, batches, device)
    return elapsed, workload.event.query()


def dispatch_only_observation(workload, batch, device):
    """Control, same sequence minus the closing synchronize: ``(elapsed_ms, pending)``."""
    torch.cuda.synchronize(device)  # drain earlier work, outside the measured region
    start = timing._clock()
    workload(input_ids=batch.input_ids, attention_mask=batch.attention_mask)
    end = timing._clock()
    pending = not workload.event.query()  # straight after the measurement
    torch.cuda.synchronize(device)  # let the GPU finish before the next observation
    return (end - start) / timing.NS_PER_MS, pending


@pytest.mark.gpu
def test_cuda_synchronized_timing_is_not_dispatch_only():
    # Checked here, after the opt-in gate, so ordinary collection never queries CUDA.
    if not models.cuda_available():
        pytest.skip("no CUDA device available on this machine")
    if os.environ.get("CUDA_LAUNCH_BLOCKING") == "1":
        pytest.skip(
            "CUDA_LAUNCH_BLOCKING=1 makes every launch synchronous, so a dispatch-only "
            "control cannot be observed; the environment was not modified"
        )
    device = "cuda:0"
    workload = MatmulWorkload(device)
    ids = torch.zeros(1, 128, dtype=torch.int64, device=device)
    batch = input_prep.PreparedBatch(
        position=0, fixture_indices=[0], input_ids=ids, attention_mask=ids.clone()
    )

    # Warm-up outside every measurement: the workload (cuBLAS handle and kernels), the
    # event instrumentation, and both observation paths.
    for _ in range(WARMUP_OBSERVATIONS):
        synchronized_observation(workload, (batch,), device)
        dispatch_only_observation(workload, batch, device)
    torch.cuda.synchronize(device)

    synchronized, completed, dispatch, pending = [], [], [], []
    for pair in range(MATCHED_PAIRS):
        order = ("sync", "dispatch") if pair % 2 == 0 else ("dispatch", "sync")
        for kind in order:
            if kind == "sync":
                elapsed, done = synchronized_observation(workload, (batch,), device)
                synchronized.append(elapsed)
                completed.append(done)
            else:
                elapsed, was_pending = dispatch_only_observation(
                    workload, batch, device
                )
                dispatch.append(elapsed)
                pending.append(was_pending)

    median_sync = statistics.median(synchronized)
    median_dispatch = statistics.median(dispatch)
    print(
        "synchronization experiment (test-specific, unvalidated criteria): "
        f"synchronized median {median_sync:.3f} ms, dispatch-only median "
        f"{median_dispatch:.3f} ms, ratio {median_sync / median_dispatch:.1f}; "
        f"control pending {sum(pending)}/{MATCHED_PAIRS}; "
        f"synchronized completed {sum(completed)}/{MATCHED_PAIRS}"
    )
    assert all(completed), "a synchronized observation ended before the GPU finished"
    assert sum(pending) >= MIN_PENDING_CONTROLS, (
        f"the dispatch-only control was pending in only {sum(pending)} of "
        f"{MATCHED_PAIRS} observations: the workload does not outrun the launch"
    )
    assert median_sync >= MIN_MEDIAN_RATIO * median_dispatch, (
        f"synchronized median {median_sync:.3f} ms is not at least "
        f"{MIN_MEDIAN_RATIO}x the dispatch-only median {median_dispatch:.3f} ms"
    )
