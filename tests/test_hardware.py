"""Unit tests for ``hardware.py``.

External commands, the registry and CUDA properties are replaced by fakes, so this
is *mocked* evidence: it checks parsing, ambiguity rules, failure handling and CPU
isolation, not what ``nvidia-smi``, ``powercfg`` or a real GPU print on this
machine. Real hardware behavior is checked only by the opt-in ``gpu`` test in
``test_memory_integration.py``. A few tests call the real ``psutil``, ``platform``
and ``importlib.metadata`` (host-only, no CUDA) and so are evidence about those.
"""

import getpass
import json
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest
import torch

from inference_lab import hardware, models
from inference_lab.config import BenchmarkConfig

SMI_ONE_ROW = "576.02, NVIDIA GeForce RTX 5070 Ti, 16303, 12.0\n"
POWER_OUT = "Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)\n"


def cfg(device="cpu"):
    return BenchmarkConfig(device=device, batch_size=4, cpu_threads=3)


def props(name="Fake GPU 1", major=12, minor=0, total=17_000_000_000):
    return SimpleNamespace(name=name, major=major, minor=minor, total_memory=total)


@pytest.fixture
def commands(monkeypatch):
    """Fake ``_run_bytes``: outputs by tool name; records every argv run.

    Text outputs are encoded as UTF-8 and the OEM code page is faked as UTF-8, so
    the real decoding code runs; ``test_powercfg_*`` below use other code pages.
    """
    state = {"smi": SMI_ONE_ROW, "power": POWER_OUT, "argv": []}

    def run(argv):
        state["argv"].append(tuple(argv))
        text = state["smi"] if argv[0] == "nvidia-smi" else state["power"]
        return None if text is None else text.encode("utf-8")

    monkeypatch.setattr(hardware, "_run_bytes", run)
    monkeypatch.setattr(hardware, "_oem_encoding", lambda: "utf-8")
    monkeypatch.setattr(hardware, "_cpu_model", lambda: "Fake CPU 9000")
    monkeypatch.setattr(
        hardware, "_battery", lambda: SimpleNamespace(power_plugged=True)
    )
    return state


# --- nvidia-smi: ambiguity rules ------------------------------------------------------


def test_cpu_run_with_one_smi_row_records_gpu_identity(commands):
    snap = hardware.capture_hardware(cfg())
    assert snap["gpu"] == {
        "name": "NVIDIA GeForce RTX 5070 Ti",
        "compute_capability": "12.0",
        "total_memory_bytes": 16303 * 2**20,
        "source": "nvidia-smi",
    }
    assert snap["nvidia_driver_version"] == "576.02"
    assert snap["nvidia_smi_gpu_count"] == 1


def test_cpu_run_with_several_rows_never_guesses_identity(commands):
    commands["smi"] = "576.02, GPU A, 8000, 8.9\n576.02, GPU B, 16000, 12.0\n"
    snap = hardware.capture_hardware(cfg())
    assert snap["gpu"] == {
        "name": None,
        "compute_capability": None,
        "total_memory_bytes": None,
        "source": None,
    }
    assert snap["nvidia_driver_version"] == "576.02"  # unambiguous, still recorded
    assert snap["nvidia_smi_gpu_count"] == 2


def test_rows_with_different_drivers_give_no_driver(commands):
    commands["smi"] = "576.02, GPU A, 8000, 8.9\n551.00, GPU B, 16000, 12.0\n"
    assert hardware.capture_hardware(cfg())["nvidia_driver_version"] is None


def test_cuda_run_uses_torch_properties_never_an_smi_row(commands, monkeypatch):
    monkeypatch.setattr(hardware, "_cuda_device_properties", lambda d: props())
    commands["smi"] = "576.02, Row A, 8000, 8.9\n576.02, Row B, 16000, 12.0\n"
    snap = hardware.capture_hardware(cfg("cuda:0"))
    assert snap["gpu"] == {
        "name": "Fake GPU 1",
        "compute_capability": "12.0",
        "total_memory_bytes": 17_000_000_000,
        "source": "torch",
    }
    assert snap["nvidia_driver_version"] == "576.02"


def test_cuda_run_with_unreadable_properties_is_none_not_an_smi_row(
    commands, monkeypatch
):
    def broken(device):
        raise RuntimeError("no device")

    monkeypatch.setattr(hardware, "_cuda_device_properties", broken)
    gpu = hardware.capture_hardware(cfg("cuda:0"))["gpu"]
    assert gpu["name"] is None and gpu["source"] is None


@pytest.mark.parametrize(
    "output",
    [
        None,  # command missing or failed
        "",
        "only one column\n",
        "576.02, GPU, 16303\n",  # too few columns
        "576.02, GPU, with, comma, 16303, 12.0\n",  # ambiguous split
    ],
)
def test_missing_or_malformed_smi_output_is_all_none(commands, output):
    commands["smi"] = output
    snap = hardware.capture_hardware(cfg())
    assert snap["gpu"]["name"] is None and snap["gpu"]["source"] is None
    assert snap["nvidia_driver_version"] is None
    assert snap["nvidia_smi_gpu_count"] is None


def test_smi_not_available_tokens_and_bad_numbers_become_none(commands):
    commands["smi"] = "576.02, GPU, [N/A], [Not Supported]\n"
    gpu = hardware.capture_hardware(cfg())["gpu"]
    assert gpu["name"] == "GPU"
    assert gpu["total_memory_bytes"] is None and gpu["compute_capability"] is None
    commands["smi"] = "576.02, GPU, 16 GB, 12.0\n"
    assert hardware.capture_hardware(cfg())["gpu"]["total_memory_bytes"] is None


# --- commands: hygiene and failure handling --------------------------------------------


def test_only_the_two_fixed_read_only_commands_are_run(commands):
    hardware.capture_hardware(cfg())
    assert set(commands["argv"]) == {
        hardware.NVIDIA_SMI_COMMAND,
        hardware.POWERCFG_COMMAND,
    }
    assert all(
        "uuid" not in a and "serial" not in a for c in commands["argv"] for a in c
    )


def test_run_command_is_shell_free_bounded_and_returns_stdout(monkeypatch):
    seen = {}

    def fake_run(argv, **kwargs):
        seen.update(argv=argv, **kwargs)
        return SimpleNamespace(returncode=0, stdout=b"out\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert hardware._run_bytes(("tool", "--flag")) == b"out\n"
    assert hardware._run_command(("tool", "--flag")) == "out\n"
    assert seen["argv"] == ["tool", "--flag"]
    assert seen["shell"] is False
    assert seen["timeout"] == hardware.COMMAND_TIMEOUT_SECONDS
    assert not seen.get("text") and "encoding" not in seen  # raw bytes are captured


@pytest.mark.parametrize(
    "outcome",
    [
        FileNotFoundError("missing"),
        PermissionError("denied"),
        OSError("os"),
        subprocess.TimeoutExpired("tool", 5),
        SimpleNamespace(returncode=1, stdout=b"partial"),
        SimpleNamespace(returncode=0, stdout=b"  \n"),
    ],
)
def test_command_failures_give_none(monkeypatch, outcome):
    def fake_run(argv, **kwargs):
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert hardware._run_bytes(("tool",)) is None
    assert hardware._run_command(("tool",)) is None


def test_nvidia_smi_text_is_still_decoded_as_utf8_with_replacement(monkeypatch):
    # The fix is specific to powercfg; the nvidia-smi path keeps its behavior.
    monkeypatch.setattr(hardware, "_run_bytes", lambda argv: b"GPU \xff\n")
    assert hardware._run_command(("nvidia-smi",)) == "GPU \ufffd\n"


def test_every_command_failing_still_yields_a_snapshot(monkeypatch):
    monkeypatch.setattr(hardware, "_run_bytes", lambda argv: None)
    monkeypatch.setattr(hardware, "_cpu_model", lambda: None)
    snap = hardware.capture_hardware(cfg())
    assert snap["nvidia_driver_version"] is None
    assert snap["power"]["active_plan_guid"] is None
    assert snap["cpu"]["model"] is None
    json.dumps(snap)


# --- power ------------------------------------------------------------------------------


def test_power_plan_is_parsed_from_the_guid_not_the_label(commands):
    assert hardware.capture_hardware(cfg())["power"] == {
        "active_plan_guid": "381b4222-f694-41f0-9685-ff5bb260df2e",
        "active_plan_name": "Balanced",
        "power_source": "ac",
    }
    commands["power"] = (
        "Schéma GUID : 381b4222-f694-41f0-9685-ff5bb260df2e  (Équilibré)\n"
    )
    assert hardware.capture_hardware(cfg())["power"]["active_plan_name"] == "Équilibré"


@pytest.mark.parametrize("output", [None, "no scheme here\n", "GUID: not-a-guid\n"])
def test_unparseable_power_output_is_none(commands, output):
    commands["power"] = output
    power = hardware.capture_hardware(cfg())["power"]
    assert power["active_plan_guid"] is None and power["active_plan_name"] is None


@pytest.mark.parametrize(
    ("battery", "expected"),
    [
        (None, None),
        (SimpleNamespace(power_plugged=None), None),
        (SimpleNamespace(power_plugged=True), "ac"),
        (SimpleNamespace(power_plugged=False), "battery"),
    ],
)
def test_power_source_is_not_inferred_when_unknown(
    commands, monkeypatch, battery, expected
):
    monkeypatch.setattr(hardware, "_battery", lambda: battery)
    assert hardware.capture_hardware(cfg())["power"]["power_source"] == expected


# --- powercfg: decoding real bytes ---------------------------------------------------------
#
# A console tool writes in the OEM code page, not necessarily UTF-8. These tests send
# real encoded bytes through a real child process, so decoding is exercised for real
# (a pre-decoded string would bypass it). Code pages are chosen by the test; what the
# real powercfg prints on a localized Windows is not verified here.

GUID_VALUE = "381b4222-f694-41f0-9685-ff5bb260df2e"


def scheme_bytes(name, encoding):
    return f"Power Scheme GUID: {GUID_VALUE}  ({name})\r\n".encode(encoding)


def powercfg_child(payload):
    """A real subprocess that writes exactly ``payload`` to stdout."""
    code = f"import sys; sys.stdout.buffer.write(bytes.fromhex({payload.hex()!r}))"
    return (sys.executable, "-c", code)


def power_with(monkeypatch, payload, oem_encoding):
    monkeypatch.setattr(hardware, "POWERCFG_COMMAND", powercfg_child(payload))
    monkeypatch.setattr(hardware, "_oem_encoding", lambda: oem_encoding, raising=False)
    monkeypatch.setattr(hardware, "_battery", lambda: None)
    return hardware._power_section()


@pytest.mark.parametrize(
    ("encoding", "name"),
    [
        ("cp850", "Équilibré"),
        ("cp437", "Équilibré"),
        ("cp866", "Сбалансированная"),
        ("utf-8", "Équilibré"),
    ],
)
def test_powercfg_name_is_decoded_with_the_oem_code_page(monkeypatch, encoding, name):
    power = power_with(monkeypatch, scheme_bytes(name, encoding), encoding)
    assert power["active_plan_guid"] == GUID_VALUE
    assert power["active_plan_name"] == name


@pytest.mark.parametrize(
    ("payload_encoding", "reported_encoding"),
    [
        ("cp850", "utf-8"),  # bytes that are not valid in the reported code page
        ("cp850", None),  # code page unknown
        ("cp850", "not-a-codec"),  # code page name Python does not know
    ],
)
def test_an_undecodable_plan_name_is_none_never_corrupted(
    monkeypatch, payload_encoding, reported_encoding
):
    payload = scheme_bytes("Équilibré", payload_encoding)
    power = power_with(monkeypatch, payload, reported_encoding)
    assert power["active_plan_guid"] == GUID_VALUE  # the ASCII GUID is still reliable
    assert power["active_plan_name"] is None
    assert "\ufffd" not in json.dumps(power, ensure_ascii=False)


def test_an_ascii_plan_name_survives_an_unknown_code_page(monkeypatch):
    power = power_with(monkeypatch, scheme_bytes("Balanced", "ascii"), None)
    assert power["active_plan_name"] == "Balanced"
    assert power["active_plan_guid"] == GUID_VALUE


def test_the_real_oem_code_page_is_a_known_codec_name_or_none():
    import codecs

    name = hardware._oem_encoding()
    assert name is None or codecs.lookup(name)  # host-only, no CUDA


# --- CPU model from the registry ----------------------------------------------------------


class FakeKey:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def fake_winreg(value="  Fake CPU  ", log=None, fail=None):
    def open_key(hive, path, reserved, access):
        (log if log is not None else []).append((hive, path, reserved, access))
        if fail:
            raise fail
        return FakeKey()

    return SimpleNamespace(
        HKEY_LOCAL_MACHINE="HKLM",
        KEY_READ="READ",
        OpenKey=open_key,
        QueryValueEx=lambda key, name: (value, 1),
    )


def test_cpu_model_is_read_with_read_only_access(monkeypatch):
    log = []
    monkeypatch.setitem(sys.modules, "winreg", fake_winreg(log=log))
    assert hardware._cpu_model() == "Fake CPU"
    assert log == [
        ("HKLM", r"HARDWARE\DESCRIPTION\System\CentralProcessor\0", 0, "READ")
    ]


@pytest.mark.parametrize("case", ["no-winreg", "oserror", "not-a-string", "blank"])
def test_cpu_model_failures_are_none(monkeypatch, case):
    if case == "no-winreg":
        monkeypatch.setitem(sys.modules, "winreg", None)  # import raises ImportError
    elif case == "oserror":
        monkeypatch.setitem(sys.modules, "winreg", fake_winreg(fail=OSError("denied")))
    else:
        value = 5 if case == "not-a-string" else "   "
        monkeypatch.setitem(sys.modules, "winreg", fake_winreg(value=value))
    assert hardware._cpu_model() is None


# --- CUDA stack, SDPA flags, execution, software ---------------------------------------------


def test_cudnn_version_is_read_on_cuda_runs_only(commands, monkeypatch):
    calls = []
    monkeypatch.setattr(hardware, "_cudnn_version", lambda: calls.append(1) or 91002)
    monkeypatch.setattr(hardware, "_cuda_device_properties", lambda d: props())
    assert (
        hardware.capture_hardware(cfg("cuda:0"))["cuda_runtime"]["cudnn_version"]
        == 91002
    )
    assert len(calls) == 1
    assert hardware.capture_hardware(cfg())["cuda_runtime"]["cudnn_version"] is None
    assert len(calls) == 1  # the CPU run did not call it


def test_a_failing_cudnn_query_is_none(commands, monkeypatch):
    def broken():
        raise RuntimeError("cudnn")

    monkeypatch.setattr(hardware, "_cudnn_version", broken)
    monkeypatch.setattr(hardware, "_cuda_device_properties", lambda d: props())
    snap = hardware.capture_hardware(cfg("cuda:0"))
    assert snap["cuda_runtime"]["cudnn_version"] is None


def test_torch_cuda_build_version_is_recorded_as_is(commands, monkeypatch):
    monkeypatch.setattr(torch.version, "cuda", None)  # a CPU-only build
    assert (
        hardware.capture_hardware(cfg())["cuda_runtime"]["torch_version_cuda"] is None
    )
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    assert (
        hardware.capture_hardware(cfg())["cuda_runtime"]["torch_version_cuda"] == "12.8"
    )


def test_sdpa_flags_are_the_four_enable_flags(commands):
    flags = hardware.capture_hardware(cfg())["sdpa_flags"]
    assert set(flags) == {"flash", "memory_efficient", "math", "cudnn"}
    assert all(isinstance(v, bool) for v in flags.values())  # installed torch getters


def test_a_missing_sdpa_getter_is_none(commands, monkeypatch):
    monkeypatch.delattr(torch.backends.cuda, "cudnn_sdp_enabled")
    flags = hardware.capture_hardware(cfg())["sdpa_flags"]
    assert flags["cudnn"] is None and isinstance(flags["flash"], bool)


def test_execution_environment_values(commands, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "6")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    execution = hardware.capture_hardware(cfg())["execution"]
    assert execution["omp_num_threads"] == "6"
    assert execution["mkl_num_threads"] is None
    assert execution["torch_interop_threads"] == torch.get_num_interop_threads()


def test_package_versions_use_the_required_set_and_none_when_absent(
    commands, monkeypatch
):
    packages = hardware.capture_hardware(cfg())["software"]["packages"]
    assert set(packages) == {
        "torch",
        "transformers",
        "numpy",
        "pandas",
        "psutil",
        "tokenizers",
    }
    assert all(isinstance(v, str) for v in packages.values())  # installed, real
    monkeypatch.setattr(
        hardware.importlib.metadata,
        "version",
        lambda name: (_ for _ in ()).throw(
            hardware.importlib.metadata.PackageNotFoundError(name)
        ),
    )
    absent = hardware.capture_hardware(cfg())["software"]["packages"]
    assert all(v is None for v in absent.values())


def test_snapshot_has_every_protocol_field_and_round_trips_as_json(commands):
    snap = hardware.capture_hardware(cfg())
    assert json.loads(json.dumps(snap)) == snap
    assert snap["cpu"].keys() == {
        "model",
        "physical_cores",
        "logical_cores",
        "affinity",
    }
    assert snap["cpu"]["model"] == "Fake CPU 9000"
    assert type(snap["cpu"]["logical_cores"]) is int
    assert type(snap["ram_total_bytes"]) is int and snap["ram_total_bytes"] > 0
    assert snap["software"]["python"] == sys.version.split()[0]
    assert snap["software"]["os"].keys() == {"system", "release", "version"}
    assert snap["cuda_runtime"].keys() == {"torch_version_cuda", "cudnn_version"}


def test_unavailable_host_facts_are_none(commands, monkeypatch):
    def broken(*a, **k):
        raise psutil.Error("no access")

    monkeypatch.setattr(psutil, "cpu_count", broken)
    monkeypatch.setattr(psutil, "virtual_memory", broken)
    snap = hardware.capture_hardware(cfg())
    assert snap["cpu"]["physical_cores"] is None and snap["ram_total_bytes"] is None


# --- privacy -------------------------------------------------------------------------------------


def test_no_user_or_machine_identifier_is_recorded(commands, monkeypatch):
    sentinel = "SENTINEL-IDENTITY-7731"
    monkeypatch.setenv("USERNAME", sentinel)
    monkeypatch.setenv("USER", sentinel)
    monkeypatch.setenv("COMPUTERNAME", sentinel)
    monkeypatch.setattr(socket, "gethostname", lambda: sentinel)
    monkeypatch.setattr(getpass, "getuser", lambda: sentinel)
    text = json.dumps(hardware.capture_hardware(cfg()))
    assert sentinel not in text
    assert str(Path.home()) not in text
    assert sys.executable not in text


# --- CPU isolation ---------------------------------------------------------------------------------


def forbid_cuda(monkeypatch):
    """Replace every CUDA discovery/allocator API with a counting stub."""
    calls = []

    def stub(label):
        def forbidden(*args, **kwargs):
            calls.append(label)
            raise AssertionError(f"CUDA API called on a CPU run: {label}")

        return forbidden

    for name in [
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
    ]:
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


def test_a_cpu_snapshot_invokes_no_cuda_discovery_device_or_allocator_api(
    commands, monkeypatch
):
    calls = forbid_cuda(monkeypatch)
    snap = hardware.capture_hardware(cfg())
    assert calls == []  # zero invocations; the snapshot is complete without them
    assert snap["gpu"]["source"] == "nvidia-smi"
    assert snap["cuda_runtime"]["cudnn_version"] is None
    assert all(isinstance(v, bool) for v in snap["sdpa_flags"].values())


def test_a_real_cpu_snapshot_without_external_commands(monkeypatch):
    """Real psutil/platform/metadata/torch flags, no subprocess and no CUDA API."""
    calls = forbid_cuda(monkeypatch)
    monkeypatch.setattr(hardware, "_run_bytes", lambda argv: None)
    snap = hardware.capture_hardware(cfg())
    assert calls == []
    assert json.loads(json.dumps(snap)) == snap
