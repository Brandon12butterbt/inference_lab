"""Hardware, software and environment snapshot (best effort, read-only).

Implements the "hardware and power context" of ``docs/BENCHMARK_PROTOCOL.md``
section 2.3 and the package list of section 8. Everything that cannot be obtained or
is ambiguous is ``None`` (JSON ``null``); "N/A" is a UI label. Nothing is guessed and
nothing on the system is changed. No hostname, user name, home path or interpreter
path is recorded.

CPU isolation: for a CPU configuration this module never calls a CUDA availability,
device-enumeration, device-property, allocator or ``torch.backends.cudnn.version``
API (the last one initializes CUDA discovery on first use). GPU identity on a CPU
run comes from ``nvidia-smi`` and only when exactly one row is returned; the driver
version is recorded when all rows agree. On a CUDA run the selected device's name,
compute capability and total memory come from PyTorch device properties, never from
an ``nvidia-smi`` row. Thread and precision settings are not captured here: they are
reused from the ``TimingResult``.
"""

import importlib.metadata
import os
import platform
import re
import subprocess
from typing import Any

import psutil
import torch

from inference_lab.config import BenchmarkConfig

COMMAND_TIMEOUT_SECONDS = 5.0
NVIDIA_SMI_COMMAND = (
    "nvidia-smi",
    "--query-gpu=driver_version,name,memory.total,compute_cap",
    "--format=csv,noheader,nounits",
)
POWERCFG_COMMAND = ("powercfg", "/getactivescheme")
PACKAGES = ("torch", "transformers", "numpy", "pandas", "psutil", "tokenizers")
_SDPA_FLAGS = {
    "flash": "flash_sdp_enabled",
    "memory_efficient": "mem_efficient_sdp_enabled",
    "math": "math_sdp_enabled",
    "cudnn": "cudnn_sdp_enabled",
}
_GUID = r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
_MIB = 1 << 20
# Failures that mean "this value cannot be obtained here" for best-effort metadata.
_UNAVAILABLE = (
    OSError,
    RuntimeError,
    AttributeError,
    TypeError,
    ValueError,
    psutil.Error,
)


# --- seams (tests replace these; none of them changes the system) ----------------------


def _run_bytes(argv: tuple[str, ...]) -> bytes | None:
    """Run a fixed, read-only command and return its raw stdout; ``None`` on failure."""
    try:
        done = subprocess.run(
            list(argv),
            capture_output=True,
            timeout=COMMAND_TIMEOUT_SECONDS,
            shell=False,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0 or not done.stdout.strip():
        return None
    return done.stdout


def _run_command(argv: tuple[str, ...]) -> str | None:
    """Run a command whose output is decoded as UTF-8 (``nvidia-smi``)."""
    raw = _run_bytes(argv)
    return None if raw is None else raw.decode("utf-8", errors="replace")


def _oem_encoding() -> str | None:
    """The Windows OEM code page, as a Python codec name, or ``None``.

    Console programs such as ``powercfg`` write their output in this code page
    (``GetOEMCP``), which is generally not UTF-8.
    """
    try:
        import ctypes

        page = ctypes.windll.kernel32.GetOEMCP()
    except (AttributeError, OSError, ImportError):
        return None
    return f"cp{page}" if type(page) is int and page > 0 else None


def _decode_console(raw: bytes) -> str | None:
    """Decode console output only if that can be done reliably, else ``None``.

    Pure ASCII is the same in every code page. Anything else is decoded strictly
    with the OEM code page; an unknown or unusable code page, or a replacement
    character in the result, means the text is not trusted and nothing is returned.
    """
    if raw.isascii():
        return raw.decode("ascii")
    encoding = _oem_encoding()
    if encoding is None:
        return None
    try:
        text = raw.decode(encoding)
    except (UnicodeDecodeError, LookupError):
        return None
    return None if "\ufffd" in text else text


def _cpu_model() -> str | None:
    """Read ``ProcessorNameString`` from the registry (read-only), else ``None``."""
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            0,
            winreg.KEY_READ,
        ) as key:
            value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
    except (ImportError, OSError):
        return None
    return (value.strip() or None) if isinstance(value, str) else None


def _cuda_device_properties(device: str) -> Any:
    return torch.cuda.get_device_properties(device)


def _cudnn_version() -> int | None:
    return torch.backends.cudnn.version()


def _battery() -> Any:
    return psutil.sensors_battery()


# --- small helpers ---------------------------------------------------------------------


def _safe(call, *args) -> Any:
    try:
        return call(*args)
    except _UNAVAILABLE:  # best-effort metadata: a failed read means "unavailable"
        return None


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _env_value(name: str) -> str | None:
    return os.environ.get(name)


# --- nvidia-smi ------------------------------------------------------------------------


def _smi_field(text: str) -> str | None:
    text = text.strip()
    if not text or (text.startswith("[") and text.endswith("]")):
        return None  # "[N/A]", "[Not Supported]", ...
    return text


def _smi_int_mib(text: str) -> int | None:
    field = _smi_field(text)
    if field is None or not field.isascii() or not field.isdigit():
        return None
    return int(field) * _MIB


def _parse_nvidia_smi(output: str | None) -> list[dict[str, Any]] | None:
    """One dict per GPU row, or ``None`` if the output is absent or malformed."""
    if output is None:
        return None
    rows = []
    for line in output.splitlines():
        if not line.strip():
            continue
        parts = line.split(",")
        if len(parts) != 4:
            return None  # a name containing a comma would make the row ambiguous
        driver, name, memory, capability = parts
        rows.append(
            {
                "driver_version": _smi_field(driver),
                "name": _smi_field(name),
                "total_memory_bytes": _smi_int_mib(memory),
                "compute_capability": _smi_field(capability),
            }
        )
    return rows or None


def _nvidia_section(config: BenchmarkConfig) -> dict[str, Any]:
    rows = _parse_nvidia_smi(_run_command(NVIDIA_SMI_COMMAND))
    drivers = {row["driver_version"] for row in rows or []}
    driver = drivers.pop() if len(drivers) == 1 else None  # None if rows disagree
    gpu: dict[str, Any] = {
        "name": None,
        "compute_capability": None,
        "total_memory_bytes": None,
        "source": None,
    }
    if config.device == "cpu":
        if rows is not None and len(rows) == 1:
            gpu.update(
                name=rows[0]["name"],
                compute_capability=rows[0]["compute_capability"],
                total_memory_bytes=rows[0]["total_memory_bytes"],
                source="nvidia-smi",
            )
    else:
        props = _safe(_cuda_device_properties, config.device)
        if props is not None:
            name = _safe(getattr, props, "name")
            major = _safe(getattr, props, "major")
            minor = _safe(getattr, props, "minor")
            total = _safe(getattr, props, "total_memory")
            gpu.update(
                name=name if isinstance(name, str) else None,
                compute_capability=(
                    f"{major}.{minor}"
                    if isinstance(major, int) and isinstance(minor, int)
                    else None
                ),
                total_memory_bytes=total if type(total) is int else None,
                source="torch",
            )
    return {
        "selected_device": config.device,
        "gpu": gpu,
        "nvidia_driver_version": driver,
        "nvidia_smi_gpu_count": None if rows is None else len(rows),
    }


# --- power -------------------------------------------------------------------------------


def _power_section() -> dict[str, Any]:
    raw = _run_bytes(POWERCFG_COMMAND)
    guid = name = None
    if raw is not None:
        # The GUID is ASCII in every code page, so it is read from an ASCII-safe
        # view; the plan name is recorded only if the output decodes reliably.
        match = re.search(_GUID, raw.decode("ascii", errors="replace"))
        if match:
            guid = match.group(0)
            text = _decode_console(raw)
            named = re.search(rf"{_GUID}\s*\(([^)]*)\)", text) if text else None
            name = (named.group(1).strip() or None) if named else None
    battery = _safe(_battery)
    plugged = getattr(battery, "power_plugged", None) if battery is not None else None
    return {
        "active_plan_guid": guid,
        "active_plan_name": name,
        "power_source": (
            "ac" if plugged is True else "battery" if plugged is False else None
        ),
    }


# --- the snapshot ------------------------------------------------------------------------


def capture_hardware(config: BenchmarkConfig) -> dict[str, Any]:
    """Return the JSON-compatible snapshot for ``config``. Never raises for a missing
    tool, command failure or unavailable value."""
    cuda = config.device != "cpu"
    # Pure flag getters (no CUDA call); a getter this PyTorch lacks gives None.
    sdpa = {
        key: _safe(getter)
        if (getter := getattr(torch.backends.cuda, attr, None))
        else None
        for key, attr in _SDPA_FLAGS.items()
    }
    affinity = _safe(lambda: psutil.Process().cpu_affinity())
    return {
        "cpu": {
            "model": _safe(_cpu_model),
            "physical_cores": _safe(psutil.cpu_count, False),
            "logical_cores": _safe(psutil.cpu_count, True),
            "affinity": list(affinity) if affinity is not None else None,
        },
        "ram_total_bytes": _safe(lambda: psutil.virtual_memory().total),
        **_nvidia_section(config),
        "cuda_runtime": {
            "torch_version_cuda": torch.version.cuda,
            # On a CPU run this API would initialize CUDA discovery: not called.
            "cudnn_version": _safe(_cudnn_version) if cuda else None,
        },
        "sdpa_flags": sdpa,
        "power": _power_section(),
        "execution": {
            "torch_interop_threads": _safe(torch.get_num_interop_threads),
            "omp_num_threads": _env_value("OMP_NUM_THREADS"),
            "mkl_num_threads": _env_value("MKL_NUM_THREADS"),
        },
        "software": {
            "python": platform.python_version(),
            "os": {
                "system": platform.system(),
                "release": platform.release(),
                "version": platform.version(),
            },
            "packages": {name: _package_version(name) for name in PACKAGES},
        },
    }
