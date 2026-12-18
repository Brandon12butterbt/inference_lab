"""Untimed input preparation and the checks shared by timing and memory profiling.

Implements ``docs/BENCHMARK_PROTOCOL.md`` section 3, step 4: batch positions 0-59
are assembled and placed on the target device before any warm-up, timed forward or
memory-profile forward, so nothing is sliced, tokenized or transferred afterwards.

The three small functions ``to_device``, ``synchronize`` and ``model_device`` are the
only places that touch the device. They are public seams: ``timing.py`` and
``memory.py`` call them as ``inputs.<name>`` so a test patches one location.
"""

from dataclasses import dataclass
from typing import Any

import torch

from inference_lab import models
from inference_lab.config import BenchmarkConfig
from inference_lab.dataset import (
    MEASURED_POSITIONS,
    WARMUP_POSITIONS,
    batch_indices,
)
from inference_lab.errors import ErrorCode, InferenceLabError
from inference_lab.tokenization import TokenizedFixture

# Positions 0-9 (warm-up) and 10-59 (measured) are all assembled up front.
PREPARED_POSITIONS = range(WARMUP_POSITIONS.start, MEASURED_POSITIONS.stop)


@dataclass(frozen=True, eq=False)
class PreparedBatch:
    """One batch, already sliced and placed on the target device."""

    position: int
    fixture_indices: list[int]
    input_ids: torch.Tensor
    attention_mask: torch.Tensor


@dataclass(frozen=True, eq=False)
class PreparedInputs:
    """All 60 batches (positions 0-59) for one device and batch size."""

    device: str
    batch_size: int
    batches: tuple[PreparedBatch, ...]


# --- thin seams (separate so tests can run without CUDA) ---------------------------


def to_device(tensor: torch.Tensor, device: str) -> torch.Tensor:
    return tensor.to(device)


def synchronize(device: str) -> None:
    torch.cuda.synchronize(device)


def model_device(model: Any) -> str:
    return str(next(model.parameters()).device)


# --- input preparation (untimed) -----------------------------------------------------


def prepare_inputs(
    config: BenchmarkConfig, fixture: TokenizedFixture
) -> PreparedInputs:
    """Assemble batch positions 0-59 and place them on ``config.device``.

    Uses ``batch_indices`` so CPU and CUDA configurations see identical fixture
    indices in identical order. For CUDA the copies are synchronized before
    returning so no transfer is still in flight when warm-up starts. Never
    switches device: CUDA that is not available raises ``CUDA_UNAVAILABLE``.
    """
    if config.device != "cpu":
        models.require_cuda_available(config.device)
    expected = (len(fixture.input_ids), config.sequence_length)
    if (
        tuple(fixture.input_ids.shape) != expected
        or tuple(fixture.attention_mask.shape) != expected
    ):
        raise InferenceLabError(
            ErrorCode.CONFIG_INVALID,
            f"Fixture tensors must have shape {expected}; got "
            f"{tuple(fixture.input_ids.shape)} and {tuple(fixture.attention_mask.shape)}.",
        )
    batches = []
    position = None
    try:
        for position in PREPARED_POSITIONS:
            indices = batch_indices(config.batch_size, position)
            batches.append(
                PreparedBatch(
                    position=position,
                    fixture_indices=indices,
                    input_ids=to_device(fixture.input_ids[indices], config.device),
                    attention_mask=to_device(
                        fixture.attention_mask[indices], config.device
                    ),
                )
            )
        position = None  # all transfers done; only the final synchronize remains
        if config.device != "cpu":
            synchronize(config.device)
    except RuntimeError as exc:
        if config.device == "cpu":
            raise
        stage = (
            f"transferring batch position {position}"
            if position is not None
            else "the final synchronization"
        )
        details = {
            "device": config.device,
            "batch_size": config.batch_size,
            "stage": stage,
            "batches_prepared": len(batches),
        }
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            raise InferenceLabError(
                ErrorCode.CUDA_OOM,
                f"Out of GPU memory while preparing inputs ({stage}): {exc}",
                details,
            ) from None
        raise InferenceLabError(
            ErrorCode.CUDA_RUNTIME_ERROR,
            f"CUDA error while preparing inputs ({stage}): {exc}",
            details,
        ) from None
    return PreparedInputs(config.device, config.batch_size, tuple(batches))


# --- shared validation ---------------------------------------------------------------


def check_inputs(config: BenchmarkConfig, model: Any, inputs: PreparedInputs) -> None:
    """Raise ``CONFIG_INVALID`` (or ``CUDA_UNAVAILABLE``) unless ``model`` and
    ``inputs`` match ``config`` and each other.

    Shared by ``timing.run_timing`` and ``memory.profile_memory``. Never switches
    device and never changes the model.
    """

    def invalid(message: str) -> InferenceLabError:
        return InferenceLabError(ErrorCode.CONFIG_INVALID, message)

    if config.device != "cpu":
        models.require_cuda_available(config.device)
    if inputs.device != config.device:
        raise invalid(
            f"Inputs were prepared for {inputs.device!r} but the config requests "
            f"{config.device!r}."
        )
    if inputs.batch_size != config.batch_size:
        raise invalid(
            f"Inputs were prepared for batch size {inputs.batch_size} but the config "
            f"requests {config.batch_size}."
        )
    if [b.position for b in inputs.batches] != list(PREPARED_POSITIONS):
        raise invalid(
            f"Inputs must hold exactly batch positions 0-{PREPARED_POSITIONS.stop - 1}."
        )
    if model.training:
        raise invalid("The model must be in evaluation mode.")
    actual = model_device(model)
    if actual != config.device:
        raise invalid(
            f"The model is on {actual!r} but the config requests {config.device!r}."
        )
