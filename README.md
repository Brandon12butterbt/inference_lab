# InferenceLab

**A local, reproducible laboratory for measuring AI inference performance on CPU and CUDA.**

![Status: active development](https://img.shields.io/badge/status-active%20development-orange)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch 2.11 + CUDA 12.8](https://img.shields.io/badge/PyTorch-2.11%20%2B%20cu128-EE4C2C?logo=pytorch&logoColor=white)
![Transformers 5.22.1](https://img.shields.io/badge/Transformers-5.22.1-FFD21E)
![Platform: Windows 11](https://img.shields.io/badge/platform-Windows%2011-0078D4)

> [!IMPORTANT]
> **InferenceLab is under active development.** The in-process measurement engine (milestone M2) is complete: model loading, parity validation, forward-pass timing, metrics, memory and hardware profiling, and an integrated headless benchmark, `run_benchmark(config)`. Persistence, a subprocess worker, a CLI and the dashboard are not built yet (M3 onward), and **no benchmark results are published**. See the [roadmap](#roadmap) and [current status](docs/STATUS.md).

InferenceLab investigates how device choice (CPU or CUDA) and batch size affect the latency, throughput and memory behavior of a pretrained transformer under controlled conditions.

It is an ML systems engineering project. Calling a model in a loop with a timer around it is easy; producing a number that means what its label says is harder. That takes synchronization with an asynchronous device, verified numerical settings, pinned inputs and weights, and an explicit definition of what is inside the measurement. Those are the problems this project is built around, and the same ones that underlie performance work in AI infrastructure.

## Contents

- [Engineering objectives](#engineering-objectives)
- [Current capabilities](#current-capabilities)
- [Architecture](#architecture)
- [Benchmark methodology](#benchmark-methodology)
- [Technology stack](#technology-stack)
- [Getting started](#getting-started)
- [Testing and validation](#testing-and-validation)
- [Repository structure](#repository-structure)
- [Roadmap](#roadmap)
- [Limitations](#limitations)
- [Documentation](#documentation)

## Engineering objectives

| Problem | Why it matters | Approach |
|---|---|---|
| **Reproducible benchmarking** | A timing without its conditions cannot be checked or compared. | A versioned measurement protocol with fixed iteration counts, explicit execution settings and recorded configuration. |
| **Asynchronous CUDA execution** | CUDA calls can return before the GPU finishes, so a naive timer measures kernel dispatch. | Device synchronization before the start timestamp and again before the end timestamp of every timed forward pass. |
| **Controlled comparisons** | Differences in inputs or numerics can masquerade as hardware effects. | Identical batches in identical order on both devices, FP32 with TF32 disabled, a requested and verified attention backend. |
| **Numerical correctness** | A fast wrong answer is not a speedup. | An untimed CPU/CUDA logit parity check with elementwise tolerances and label agreement. |
| **Stable inputs and weights** | "The same model on the same data" must be verifiable. | A checkpoint pinned by commit hash and weight checksum; a deterministic fixture verified by SHA-256 manifest. |
| **Separation of concerns** | Orchestration, storage or UI code can distort measurements and is harder to test when entangled with them. | Distinct boundaries for execution, statistical analysis, persistence and visualization. |

## Current capabilities

### Implemented

| Component | What it does | Source |
|---|---|---|
| Configuration | Immutable, validated benchmark configuration with strict JSON round-tripping | [`config.py`](src/inference_lab/config.py) |
| Error taxonomy | Stable error codes for configuration, model, fixture, parity, measurement and CUDA failures | [`errors.py`](src/inference_lab/errors.py) |
| Input fixture | Deterministic generation of 512 synthetic texts, batch sequencing, fixed-length tokenization | [`dataset.py`](src/inference_lab/dataset.py), [`tokenization.py`](src/inference_lab/tokenization.py) |
| Fixture integrity | Verification of text, token-ID and attention-mask hashes against a committed manifest | [`manifest.py`](src/inference_lab/manifest.py) |
| Model loading | Cache-only loading of the pinned checkpoint with checksum, dtype and attention-backend verification; explicit device placement with no silent CPU fallback | [`models.py`](src/inference_lab/models.py) |
| Precision control | Sets and reads back the FP32 baseline, including TF32 disablement for CUDA matmul and cuDNN | [`precision.py`](src/inference_lab/precision.py) |
| Parity validation | Untimed comparison of CPU and CUDA logits with a structured pass/fail result | [`parity.py`](src/inference_lab/parity.py) |
| Input preparation | Device-resident batch assembly for batch positions 0–59, shared by timing, memory profiling and parity | [`inputs.py`](src/inference_lab/inputs.py) |
| Timing | Warm-up (with an output sanity check on the first CPU forward) and CPU or synchronized-CUDA timing over three trials | [`timing.py`](src/inference_lab/timing.py) |
| Metrics and stability | Per-trial and aggregate latency and throughput, percentiles, trial-median spread and a stability flag | [`metrics.py`](src/inference_lab/metrics.py) |
| Memory profiling | A separate, untimed pass recording host RSS and peak working set and, on CUDA, native-allocator allocated and reserved bytes, with strict validation | [`memory.py`](src/inference_lab/memory.py) |
| Hardware capture | CPU, RAM, GPU, driver, power plan and package-version snapshot; unavailable values are `null`, never guessed | [`hardware.py`](src/inference_lab/hardware.py) |
| Integrated benchmark | `run_benchmark(config)` runs protocol steps 1–11 in-process and returns a strict, JSON-round-trippable `ExperimentResult`; any failure raises the failing component's own error and no partial result is returned | [`benchmark.py`](src/inference_lab/benchmark.py) |

These correspond to milestones M1 and M2 (M2.1–M2.4). The two independent-review findings on the metrics component (M2.2) and the findings on M2.3 and M2.4 were reproduced, remediated and accepted; see [docs/STATUS.md](docs/STATUS.md).

### Planned, not implemented

- SQLite persistence, subprocess-per-configuration execution and cross-run comparison (M3)
- Local Streamlit dashboard (M4)
- End-to-end validation and published measurements with their conditions (M5)

## Architecture

Solid boxes exist in the repository today. Dashed boxes are designed but not implemented.

```mermaid
flowchart TB
    subgraph M4["M4: presentation (planned)"]
        UI["Streamlit dashboard"]
    end

    subgraph M3["M3: orchestration and persistence (planned)"]
        SVC["Application service<br/>lifecycle and comparison"]
        DB[("SQLite<br/>experiment history")]
        WORKER["Worker subprocess<br/>one per configuration, sequential"]
    end

    subgraph ENGINE["M1-M2: in-process benchmark engine (implemented)"]
        RUN["Headless runner<br/>run_benchmark"]

        subgraph DONE["Components"]
            CFG["Validated config"]
            FIX["Fixture, tokenization<br/>and manifest verification"]
            MODEL["Pinned model loader"]
            PREC["FP32 precision controls"]
            INP["Input preparation"]
            PAR["CPU/CUDA parity check"]
            TIME["Forward-pass timing"]
            MET["Metrics and stability"]
            MEM["Memory profiling"]
            HW["Hardware capture"]

            CFG --> MODEL
            FIX --> INP
            INP --> PAR
            INP --> TIME
            INP --> MEM
            MODEL --> PAR
            MODEL --> TIME
            PREC --> PAR
            PREC --> TIME
            TIME --> MET
        end

        RUN --> CFG
        RUN --> HW
        RUN --> MEM
    end

    UI -.-> SVC
    SVC -.-> DB
    SVC -.-> WORKER
    WORKER -.-> RUN

    classDef implemented fill:#dcfce7,stroke:#15803d,color:#14532d
    classDef planned fill:#f3f4f6,stroke:#6b7280,color:#374151,stroke-dasharray:5 5
    class CFG,FIX,MODEL,PREC,INP,PAR,TIME,MET,MEM,HW,RUN implemented
    class UI,SVC,DB,WORKER planned
```

Execution is staged deliberately:

- **M1–M2** build and test the engine in-process, with no subprocess, database or UI. All components and the runner that composes them (`run_benchmark`) are implemented; memory figures from a shared pytest process are not official results.
- **M3** wraps the same engine in one short-lived subprocess per configuration, run sequentially, and adds an application service and SQLite persistence.
- **M4** adds a local Streamlit dashboard on top of the service.

The main boundaries, and the reason for each:

- **The engine knows nothing about Streamlit or SQLite.** Measurement logic stays testable headlessly, and UI or storage work stays out of the measured process path.
- **Timing and analysis are separate.** `timing.py` produces raw samples; `metrics.py` only analyzes samples already collected. Statistical code cannot add work to a timed region and can be tested with known inputs.
- **Each configuration will get a fresh process.** This gives clean host-memory and CUDA-allocator state and contains CUDA crashes or out-of-memory failures. It is introduced only after the in-process engine is proven.
- **The service will be the only database writer and the only owner of comparisons.** Lifecycle handling and comparability rules live in one place instead of being reimplemented in UI code.

Full design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Benchmark methodology

This is a summary. [**docs/BENCHMARK_PROTOCOL.md**](docs/BENCHMARK_PROTOCOL.md) is the authoritative specification. It describes the full approved procedure. `run_benchmark` implements it in-process; one-subprocess-per-configuration isolation is part of M3.

### Workload

| Parameter | Value |
|---|---|
| Model | [`distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english), pinned at `714eb0fa89d2f80546fda750413ed43d93601a13` |
| Task | English sentiment classification, `eval()` mode, `torch.inference_mode()` |
| Precision | FP32 on both devices, float32 matmul precision `highest`, TF32 disabled |
| Attention | `sdpa` requested; a different resolved backend is a failure |
| Devices | `cpu`, `cuda:0` |
| Input fixture | `synthetic-sentiment-v1`: 512 distinct texts, seed `42`, tokenized once |
| Sequence length | 128 tokens, padded or truncated, with attention masks |
| Batch sizes | 1, 4, 8, 16, 32 |
| Warm-up | 10 forward passes (batch positions 0–9) |
| Measurement | 3 trials × 50 forward passes = 150 samples per configuration; every trial replays positions 10–59 in the same order |
| Memory pass | A separate, untimed pass of 10 forward passes (positions 10–19) after all timed trials |

### Timing boundary

For CUDA, each sample is taken as:

```text
synchronize(device)      # drain earlier work
t0 = perf_counter_ns()
forward(batch)
synchronize(device)      # wait for this forward to finish
t1 = perf_counter_ns()
```

CPU samples use the same clock without the synchronization calls. Garbage is collected before each trial and Python's cyclic garbage collector is disabled while the trial runs.

| Inside the timed region | Outside the timed region |
|---|---|
| The model forward pass | Model download, loading and device placement |
| On CUDA, waiting for that forward to complete | Tokenization and batch assembly |
| | Host-to-device transfer of inputs |
| | Reading outputs or copying them to the host |
| | Parity check, warm-up, memory profiling |
| | Metric computation, queueing, network |

### Metrics

| Metric | Definition |
|---|---|
| P50 / P95 batch latency | Percentiles over all 150 samples (NumPy linear interpolation), in ms per batch |
| Per-trial throughput | `batch_size × 50` inputs ÷ the sum of that trial's batch durations in seconds |
| Aggregate throughput | Total inputs over all trials ÷ the sum of all batch durations; not an average of per-trial rates |
| Trial-median spread | `(max − min) / median × 100`, computed over the three per-trial medians |
| Stability flag | `unstable` if the spread is strictly above 10%, otherwise `stable`. The threshold is an initial value, to be reviewed against real data |

### Parity gate

Before a CUDA configuration is timed, the protocol requires CPU and CUDA logits for the same batch to be finite, to satisfy `|cuda − cpu| ≤ 1e-3 + 1e-3·|cpu|` elementwise, and to produce the same predicted label for every row. A parity failure means no timed measurements are collected.

## Technology stack

Versions are those resolved in [`uv.lock`](uv.lock).

| Technology | Version | Role | Used by application code today? |
|---|---|---|---|
| Python | 3.12 | Implementation language (official Windows interpreter) | Yes |
| uv | — | Locked environment management | Yes, for setup |
| PyTorch | 2.11.0+cu128 | Inference, device management, CUDA synchronization | Yes |
| CUDA | 12.8 (PyTorch build) | GPU execution backend | Yes, in parity, timing and memory code paths |
| Hugging Face Transformers | 5.22.1 | Pinned model and tokenizer loading | Yes |
| NumPy | 2.5.4 | Medians and percentiles | Yes |
| psutil | 7.2.2 | CPU core detection and host memory measurement | Yes |
| pandas | 2.2.3 | Intended for tabular results in the dashboard | No: installed, covered only by a compatibility smoke test |
| SQLite | Python standard library | Local experiment persistence | No: planned for M3 |
| Streamlit | 1.66.1 | Local dashboard | No: installed, planned for M4 |
| pytest | 9.2.0 | Unit and opt-in integration tests | Yes, for development |
| Ruff | 0.17.3 | Linting and formatting | Yes, for development |

## Getting started

InferenceLab is developed on native Windows 11. All commands below are PowerShell, run from the repository root.

### Prerequisites

- The official [Python 3.12 for Windows](https://www.python.org/downloads/windows/)
- [uv](https://docs.astral.sh/uv/) (the build backend is constrained to `uv_build` 0.13.x)
- Git
- For CUDA work only: an NVIDIA GPU and a driver compatible with the CUDA 12.8 PyTorch build

### First-time setup

**1. Clone and install the locked dependencies.** Both steps require network access. The sync creates `.venv` and downloads the dependencies, including the large CUDA build of PyTorch.

```powershell
git clone https://github.com/Brandon12butterbt/inference_lab.git
cd inference_lab
uv sync --locked --python 3.12 --no-managed-python --no-python-downloads
```

`--locked` refuses to proceed if `uv.lock` is out of date. The two Python flags make uv use an installed system interpreter instead of downloading or selecting a uv-managed one.

**2. Verify the installation.** This runs offline and does not need the model.

```powershell
powershell -NoProfile -ExecutionPolicy RemoteSigned -File scripts\validate.ps1 -Mode standard
```

**3. Populate the model cache (optional).** Unit tests do not need model assets. The real-model integration tests need the pinned checkpoint (about 268 MB) in the local Hugging Face cache.

> [!WARNING]
> This step downloads model files from the Hugging Face Hub. Loading is cache-only by default, so it never happens implicitly. Run it only when you intend to authorize the download. Contributors and coding agents working in this repository need the project owner's approval first.

There is no dedicated download command in this project. The existing loader accepts an explicit opt-in, which fetches the pinned revision and verifies the weight checksum:

```powershell
.\.venv\Scripts\python.exe -c "from inference_lab.config import BenchmarkConfig; from inference_lab.models import load_model; load_model(BenchmarkConfig(device='cpu', batch_size=1), local_files_only=False)"
```

### Routine development

Once the environment exists, day-to-day commands use it directly. They install nothing and need no network access.

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
```

There is no CLI or application entry point yet. The engine is a Python API, `inference_lab.benchmark.run_benchmark(config)`, exercised through the test suite. Calling it on a real configuration loads the cached model and, for `cuda:0`, uses the GPU, so treat it like the hardware validation mode below.

## Testing and validation

[`scripts/validate.ps1`](scripts/validate.ps1) is the single entry point for local validation. It uses the project's `.venv`, preserves failing exit codes and checks pytest's results for missing or incomplete runs.

| Mode | What it runs | Model | GPU |
|---|---|---|---|
| `quick` | Ruff lint; tests not marked `integration` or `slow` | No | No |
| `standard` | Ruff lint and format check; full default suite, with real-model tests skipped | No | No |
| `hardware` | GPU marker check, then the real-model integration tests; any skip is a failure | Yes, from cache | Yes |

```powershell
# Fast feedback
powershell -NoProfile -ExecutionPolicy RemoteSigned -File scripts\validate.ps1 -Mode quick

# Full offline validation
powershell -NoProfile -ExecutionPolicy RemoteSigned -File scripts\validate.ps1 -Mode standard

# Real model and GPU: requires explicit authorization and a populated model cache
powershell -NoProfile -ExecutionPolicy RemoteSigned -File scripts\validate.ps1 -Mode hardware -AuthorizeHardware
```

`-ExecutionPolicy RemoteSigned` applies to that PowerShell process only and changes no saved setting.

**Offline safeguards**

- The test configuration enables Hugging Face offline mode before the library is imported, and refuses to run if that mode is not active.
- Python `socket.connect` calls are blocked during tests. This is a guard, not a general network sandbox.
- Real-model tests are opt-in and cache-only. `quick` and `standard` clear the opt-in variable, even if it is set in the calling shell.

**Recorded results**

At the M2.4 closeout (2026-12-18, development machine), `standard` validation reported **958 passed, 14 skipped**, with Ruff lint and format checks passing. The 14 skips are the opt-in real-model and GPU tests. A `hardware` run on the reference machine executed all **six** required GPU tests and passed (14 passed, 0 skipped). That run predates two small review remediations, which were validated offline only. These are recorded local runs, not live CI results.

**GPU acceptance**

> [!NOTE]
> A skipped GPU test never counts as a pass: `hardware` mode requires the required GPU tests to execute and pass. They include a test that demonstrates synchronized CUDA timing is not dispatch-only (protocol §9), which passed on the reference machine. The project owner accepted the M2 acceptance requirements on that evidence ([details and boundaries](docs/STATUS.md)). The hardware run was not repeated after the final remediations, and the test's thresholds have one passing run on one machine.

## Repository structure

```text
inference_lab/
├── src/inference_lab/
│   ├── config.py               # Validated benchmark configuration
│   ├── benchmark.py            # Integrated headless benchmark and ExperimentResult
│   ├── dataset.py              # Deterministic fixture and batch indexing
│   ├── errors.py               # Error-code taxonomy
│   ├── hardware.py             # Hardware and environment snapshot
│   ├── inputs.py               # Device-resident batch preparation
│   ├── manifest.py             # Fixture manifest verification
│   ├── memory.py               # Host and CUDA memory profiling
│   ├── metrics.py              # Latency, throughput and stability metrics
│   ├── models.py               # Pinned model loading and device placement
│   ├── parity.py               # CPU/CUDA output parity check
│   ├── precision.py            # FP32 / TF32 controls
│   ├── timing.py               # CPU and synchronized CUDA timing
│   ├── tokenization.py         # Fixed-length tokenization and tensor hashing
│   └── fixtures/               # Fixture source data and hash manifest
├── tests/                      # Unit, infrastructure and opt-in integration tests
├── scripts/
│   └── validate.ps1            # Quick / standard / hardware validation
├── docs/                       # Spec, architecture, protocol, roadmap, status
├── data/                       # Local data directory (contents git-ignored)
├── AGENTS.md                   # Operating rules for coding agents
├── CLAUDE.md                   # Claude Code specifics
├── pyproject.toml
└── uv.lock
```

## Roadmap

The in-process measurement engine (M0–M2) is complete. M3 is next and is not started.

| Milestone | Scope | Status |
|---|---|---|
| **M0** | Specifications and environment baseline | ✅ Implemented |
| **M1** | Configuration, fixture, pinned model loading, parity check | ✅ Implemented |
| **M2.1** | CPU and synchronized CUDA timing component | ✅ Implemented |
| **M2.2** | Metrics and stability assessment | ✅ Implemented; review findings remediated |
| **M2.3** | Memory and hardware profiling | ✅ Implemented; review findings remediated |
| **M2.4** | Integrated headless benchmark orchestration | ✅ Implemented; review findings remediated |
| **M3** | SQLite persistence, subprocess worker, service and comparisons | ⬜ Planned, not started |
| **M4** | Local Streamlit dashboard | ⬜ Planned |
| **M5** | End-to-end validation, real measurements, final portfolio validation | ⬜ Planned |

Outstanding validation work:

- [x] Resolve the two M2.2 review findings
- [x] Add the synchronized-versus-dispatch CUDA timing test (passed on the reference hardware)
- [x] Execute and pass the required GPU tests on the reference hardware (before the final remediations; not repeated)
- [ ] Run a full official-protocol benchmark across configurations (needs the M3 subprocess worker)
- [ ] Review the stability threshold against real measurements
- [ ] Plan deserialization consistency checks for stored results (M3): `ExperimentResult.from_dict` does not yet cross-check aggregates, device fields or environment sections against the raw samples and configuration

[docs/STATUS.md](docs/STATUS.md) is authoritative for current progress and [docs/TASKS.md](docs/TASKS.md) for milestone scope and acceptance criteria.

## Limitations

- **Batch execution time is not request latency.** The protocol measures controlled forward passes over prepared batches. It excludes queueing, tokenization, transfers and network time, and says nothing directly about production serving latency.
- **The workload is narrow.** One pretrained model and one fixed synthetic performance fixture. Inputs are padded to 128 tokens, so compute cost depends on shape rather than text content. The fixture is not an accuracy benchmark, and results should not be generalized to other models or workloads.
- **Not every source of variance is controlled.** GPU clocks, thermal state and CPU affinity are not controlled, and there is no power or energy measurement.
- **Validation is incomplete.** There has been no full official-protocol run across configurations, and the engine runs in-process (`shared_process`), so memory figures and timings from the test suite are smoke-test readings, not results. Process isolation arrives in M3.
- **Review coverage.** Independent reviews were run once per work package; several remediations were not independently re-reviewed, and the final M2.4 remediation was not re-run on hardware. Details and unverified items are recorded in [docs/STATUS.md](docs/STATUS.md).
- **No performance claims are made.** This repository does not currently claim any CPU/GPU speedup, performance ranking or production readiness.

## Documentation

| Document | Contents |
|---|---|
| [Product specification](docs/SPEC.md) | Scope, MVP features and acceptance criteria |
| [Architecture](docs/ARCHITECTURE.md) | Module responsibilities, data contracts, lifecycle and error codes |
| [Benchmark protocol](docs/BENCHMARK_PROTOCOL.md) | Authoritative measurement methodology |
| [Roadmap and tasks](docs/TASKS.md) | Milestones and acceptance tests |
| [Project status](docs/STATUS.md) | Current progress, open findings and verification record |
