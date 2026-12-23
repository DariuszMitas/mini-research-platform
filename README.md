# Mini Research Platform

[![CI](https://github.com/DariuszMitas/mini-research-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/DariuszMitas/mini-research-platform/actions/workflows/ci.yml)

A small platform to define, run, monitor and compare experiments with locally hosted large language models.

Researchers describe an experiment in a YAML file: models, prompts, inference parameters. The platform queues the runs, executes them through [Ollama](https://ollama.com), samples GPU, CPU and memory during each run, stores answers and metrics, and shows comparisons and failures on a dashboard. A deterministic demo mode runs the same platform without a GPU, models or network.

The platform runs on one machine with one GPU. Results measured on an RTX 4090 are in [Measured results](#measured-results-real-mode).

![Experiment list in real mode: model comparisons, their reruns and a temperature sweep on an RTX 4090, with status, run counts, configuration hashes and the worker list](docs/images/experiment-list.webp)

## Why this project

Researchers who run experiments on local models need, on a small scale, what a research cluster gives them on a large one: a record of exactly what ran and in which environment, a queue that neither loses nor repeats work, resource numbers they can trust, and failures they can investigate without rerunning everything. This project is a single-machine version of that: reproducible execution of local LLM experiments, a GPU-conscious job queue with failure recovery, checks of the environment before a run, and live resource monitoring.

"GPU-conscious" means the queue runs one job at a time per GPU so that measurements do not disturb each other, groups runs by model to avoid reloading weights, and flags runs that started while the GPU was busy. It does not place jobs by free GPU memory; [Limitations](#limitations) lists what is out of scope.

The project was built as a portfolio piece with an AI coding agent under specification-driven development. [AI_WORKFLOW.md](AI_WORKFLOW.md) records how the work was split and what was corrected along the way.

## What it does

- Define: an experiment file lists models, prompts, parameter sweeps, per-model overrides and optional expected-answer checks. It is validated as a whole; every error carries its field path and line.
- Execute: the experiment expands into runs in a queue. Workers claim runs atomically, enforce timeouts, retry transient errors, stop on cancellation and recover the runs of a worker that stopped sending heartbeats.
- Monitor: GPU utilisation and memory (NVML), CPU and host RAM (psutil) are sampled every 0.5 s, with a baseline before each run and a warning when the GPU was busy. Ollama's placement of each model in GPU memory is recorded. The dashboard follows running experiments live.
- Store and compare: answers, reasoning, check results, time to first token, duration, load time and tokens per second per run; per-model summaries; 2 to 4 experiments side by side; CSV and JSON export.
- Reproduce: each experiment keeps a snapshot of its configuration with a SHA-256 hash and a fingerprint of the environment. A rerun uses the snapshot and reports environment drift and the share of identical answers.
- Investigate failures: every failed run has an error type, a message, a hint and the events and samples up to the failure; the failures page groups them by type and model.
- Two modes: real mode with Ollama and NVML, and a deterministic demo mode that simulates the models, the GPU and the clock.

## Architecture

```text
   mrp CLI          REST API          dashboard (Jinja2 + htmx)
       \               |                    /
        service layer: validate, submit, rerun, cancel, compare, export
                       |
        SQLite in WAL mode: experiments, runs, resource_samples, events, workers
                       |  a worker claims one queued run per transaction
                    worker ── inference backend:  Ollama (real)   | simulator (demo)
                           ── resource monitor:   NVML + psutil   | simulated GPU and host
                           ── clock:              wall clock      | virtual clock
```

The database is both the store and the queue: a run is claimed with one `UPDATE ... RETURNING` inside `BEGIN IMMEDIATE`, so two workers never take the same run. Demo mode replaces only the three adapters of the worker; the queue, the lifecycle, retries, metrics, comparisons and pages are the same code in both modes. Real and demo data live in separate database files. The design, with the alternatives that were rejected, is in [design.md](openspec/changes/archive/2026-12-23-build-mini-research-platform/design.md).

## Install

Requirements:

- Git and Python 3.11 or newer, with [uv](https://docs.astral.sh/uv/) (recommended) or pip. Docker with Compose is an alternative for the demo.
- Nothing else for the demo: no GPU, models or network after installation.
- For real mode: [Ollama](https://ollama.com) with the models of your experiment, and an NVIDIA GPU with its driver for GPU metrics. See [Real mode](#real-mode).

Tested on Linux with Python 3.11, 3.12 and 3.14; CI runs on Ubuntu. macOS and Windows are untested.

Get the code:

```bash
git clone https://github.com/DariuszMitas/mini-research-platform.git
cd mini-research-platform
```

With uv, which installs the exact versions from the committed `uv.lock`:

```bash
uv sync
uv run mrp --help
```

If uv is missing, install it with `curl -LsSf https://astral.sh/uv/install.sh | sh` or `pip install uv`.

With pip:

```bash
python3 -m venv .venv && .venv/bin/pip install -e .
.venv/bin/mrp --help
```

With Docker, no Python needed: see [The demo in Docker](#the-demo-in-docker).

## Quick start: the demo

The demo needs no GPU, no models and no network. It recreates `data/demo.db` (real-mode data in `data/real.db` is never touched), submits four experiments and serves the dashboard with a worker:

```bash
uv run mrp demo
```

Open http://127.0.0.1:8000/ and watch the runs; everything finishes in about 90 seconds. Every page carries a `SIMULATED` label: the models (`sim/...`), timings and GPU numbers come from a deterministic simulator.

| | Experiment | Runs | What it shows |
|---|---|---|---|
| D1 | `model-comparison` | 72 | Four simulated models on six prompts: pass rate, tokens/s, cold loads, GPU memory; `sim/moe-35b-q4` does not fit the simulated 24 GB GPU and is partly offloaded to the CPU |
| D2 | `temperature-sweep` | 54 | One model at temperature 0, 0.7 and 1.2: identical answers at 0, more spread and fewer passes at 1.2 |
| D3 | `failure-investigation` | 8 | A retry that succeeds (`backend_unavailable`), a timeout retried once, out of memory and a missing model, each with a hint |
| D4 | rerun of D1 | 72 | Same configuration hash, 100% identical answers, no environment drift |

Without the dashboard, `mrp demo --no-serve` runs the demo to the end, prints the four experiments and checks the expected outcome; it exits with 1 if anything differs. `MRP_DEMO_SPEED=0` removes the waiting.

### The demo in Docker

```bash
docker compose up -d --build
```

The container runs `mrp demo` as a non-root user and serves the dashboard on http://127.0.0.1:8000/ (`MRP_BIND` and `MRP_PORT` change the host address and port). Docker reports the container healthy once `/healthz` answers. The image is built from `python:3.12-slim` with the locked dependencies and is about 234 MB. Stop it with `docker compose down`. Real mode runs natively, not in the container, because it needs the host's NVIDIA driver and Ollama.

## Experiment files

An experiment is a YAML file. Submit it with `mrp submit <file>`; the platform validates the whole file, reports every error with its field path and line, and stores nothing if the file is invalid.

```yaml
name: quick-check                    # required
description: Two models, two prompts, a temperature sweep.
models: [sim/small-8b, sim/medium-24b]   # required, at least one
system_prompt: Answer briefly.
prompts:                             # required, ids must be unique
  - id: arithmetic
    text: What is 17 * 23? Answer with the number only.
    expect: {contains: "391"}        # optional: contains | regex | exact
  - id: summary
    text: Summarise the idea of a run queue in one sentence.
parameters:                          # a list is a sweep axis
  temperature: [0, 0.7]
  seed: 42                           # default 0; repetition r uses seed + r
  max_tokens: 128
model_overrides:                     # single values for one listed model
  sim/medium-24b: {max_tokens: 256}
repetitions: 2                       # 1-20, default 1
timeout_s: 120                       # 1-3600, default 120
max_attempts: 2                      # 1-5, default 2; transient errors are retried
```

This file expands into 2 models × 2 temperatures × 2 prompts × 2 repetitions = 16 runs, ordered by model. An experiment may create at most 500 runs.

Supported parameters, sent to the model with each request only:

| Parameter | Values | Ollama option |
|---|---|---|
| `temperature` | 0–2 | `options.temperature` |
| `top_p` | 0–1 | `options.top_p` |
| `max_tokens` | 1–8192 | `options.num_predict` |
| `num_ctx` | 256–131072 | `options.num_ctx` |
| `seed` | integer ≥ 0 | `options.seed` |
| `think` | `true`, `false`, `low`, `medium`, `high` | `think` |
| `keep_alive` | seconds or a duration such as `1m`, `0` | `keep_alive` |

Checks of the answer text (`expect`), each giving `pass` or `fail`:

| Check | Passes when |
|---|---|
| `contains` | the answer contains the text (case-sensitive) |
| `regex` | the regular expression matches anywhere in the answer; use `(?i)` to ignore case |
| `exact` | the answer equals the text after stripping surrounding whitespace |

Checks test for an expected fact or format, not general answer quality. Prompts without `expect` have no check result and are left out of pass rates. A run counts as a cold start when the server reports a model load time of 1 s or more.

On submission the platform stores a normalized snapshot of the file (defaults filled in) and its SHA-256 hash. Formatting and key order do not change the hash; editing the file later does not change a submitted experiment.

## Command-line reference

Every command works on the database of the current mode (`MRP_MODE`) and needs no running server.

| Command | What it does |
|---|---|
| `mrp submit FILE` | Validate an experiment file and queue its runs; prints the id, run count and configuration hash |
| `mrp worker [--concurrency N] [--exit-when-idle]` | Execute queued runs, one at a time by default; Ctrl+C stops after the current run |
| `mrp ls [--status S] [--name TEXT]` | List experiments, newest first, with run counts per status |
| `mrp show ID` | Status, per-model summary, failed runs with error type and hint; for a rerun, drift and identical answers against the original |
| `mrp compare ID ID [ID [ID]]` | Compare 2 to 4 experiments: summaries side by side, configuration differences, identical-answer share |
| `mrp rerun ID` | Queue a new experiment from the stored snapshot of `ID` (not from the file) |
| `mrp cancel ID` | Cancel queued runs at once and stop the running one within 5 s |
| `mrp export ID [--format csv\|json] [--output FILE] [--stable]` | One record per run with mode, configuration hash, metrics and resource summary; `--stable` leaves out identifiers and timestamps |
| `mrp doctor [FILE]` | Check the database, the inference server, the GPU and the models of an experiment |
| `mrp serve [--worker]` | Serve the dashboard and the REST API on `MRP_BIND:MRP_PORT` |
| `mrp demo [--no-serve]` | Recreate the demo database, submit D1 to D4 and serve them with a worker; `--no-serve` runs them, prints a summary and checks the outcome (demo mode only) |

Exit codes: 0 success, 1 a failed check or a refused action (for example cancelling a finished experiment), 2 invalid input.

## Dashboard

`mrp serve --worker` starts the dashboard at `http://127.0.0.1:8000` (change it with `MRP_BIND` and `MRP_PORT`). Pages of a running experiment refresh every 2 s.

| Page | Path | What it shows |
|---|---|---|
| Experiments | `/` | List with status and name filters; tick 2 to 4 rows to compare them. Below it, each worker with its current run and the time since its last heartbeat |
| Experiment | `/experiments/{id}` | Progress, failed runs grouped by error type, summary per model, tokens/s and pass-rate bar charts, GPU memory, host RAM and utilisation over time (all models or one), prompt-by-model matrix, runs, configuration, environment fingerprint, timeline; rerun and cancel buttons. A rerun also shows answer agreement and environment drift against its original |
| Run | `/runs/{id}` | Error panel first for a failed run, metrics, the answer and reasoning, resource charts from the baseline sample on, events |
| Compare | `/compare?ids=1&ids=4` | Configuration differences, identical-answer share per model, environment drift, and per-model metrics side by side with changes |
| Failures | `/failures` | Failed runs grouped by error type and model, with the hint and the latest run |
| New experiment | `/experiments/new` | YAML editor prefilled from an example; errors are listed per field |

<p align="center"><img src="docs/images/experiment-page.webp" width="640" alt="Experiment page of a real-mode rerun: reproducibility against the original (no environment drift, 72 of 72 identical answers), summary per model, tokens per second and pass-rate charts, GPU memory, host RAM and utilisation over time, the prompt-by-model matrix, configuration, environment fingerprint and timeline"></p>

<p align="center"><em>Experiment page of a rerun of R1 on the RTX 4090. The Qwen4 Q4_K_M runs on the right of the memory chart reach 23.5 GB of GPU memory with 39% of the model outside it.</em></p>

The header shows the mode, the worker state, the queue and the GPU. GPU numbers are device-level: they include every process on the GPU. In demo mode every page carries a `SIMULATED` label.

## REST API

`mrp serve` serves the API next to the dashboard (`mrp serve --worker` also runs a worker in the same process). The OpenAPI page is at `/api/docs`. All endpoints work on the current mode's data.

| Method and path | Result |
|---|---|
| `POST /api/experiments` | Submit YAML (`Content-Type: application/yaml`) or JSON. 201 with `id`, `run_count`, `config_hash`; 422 with one `{path, message, line}` per error |
| `GET /api/experiments?status=&q=` | Experiments, newest first; `q` matches the name |
| `GET /api/experiments/{id}` | Experiment with configuration, fingerprint, per-model summary, reruns, reproducibility against the original, timeline |
| `GET /api/experiments/{id}/runs?format=json\|csv` | One record per run |
| `POST /api/experiments/{id}/rerun` | 201 with the new experiment |
| `POST /api/experiments/{id}/cancel` | 200, or 409 when the experiment has finished |
| `GET /api/runs/{id}` | Run with resource samples and events |
| `GET /api/compare?ids=1,2` | Comparison of 2 to 4 experiments; 422 otherwise |
| `GET /api/failures` | Failed runs grouped by error type and model |
| `GET /healthz` | Database, queue, workers with heartbeat age, backend availability |

```bash
curl -s -X POST -H 'Content-Type: application/yaml' --data-binary @examples/demo/temperature-sweep.yaml http://127.0.0.1:8000/api/experiments
curl -s http://127.0.0.1:8000/healthz
```

## Real mode

Real mode sends each run to an Ollama server and measures the GPU with NVML. It needs:

- Ollama running and reachable (tested with 0.40.22);
- the models of the experiment installed on that server. The platform never downloads, deletes or creates models; install them yourself, for example `ollama pull mistral-small3.2`;
- an NVIDIA driver for GPU metrics. Without NVML the runs still execute and record CPU and RAM only.

Check the setup first. Each line is one check; the command exits with code 1 when a check fails, for example a missing model:

```bash
MRP_MODE=real MRP_OLLAMA_URL=http://localhost:11434 uv run mrp doctor examples/real/model-comparison.yaml
```

Then submit the experiment and start a worker in the same mode:

```bash
MRP_MODE=real uv run mrp submit examples/real/model-comparison.yaml
MRP_MODE=real uv run mrp worker
```

Settings such as `num_ctx`, `think` and `keep_alive` travel with each request; no Ollama server setting is changed. Real and demo results are kept in separate databases (`data/real.db`, `data/demo.db`).

GPU values describe the whole device. If other processes use the GPU or other models are loaded in Ollama when a run starts, the run carries a warning that its measurements may include other workloads. NVML averages utilisation over up to one second, so a real-mode worker waits until a second has passed since its previous run before it takes the baseline sample; otherwise the warning would report the worker's own previous run. `mrp doctor` lists the models in memory before you start.

## Measured results (real mode)

Measured on 2026-12-21 on one NVIDIA GeForce RTX 4090 (24 GB, driver 595.112.07) with Ollama 0.40.22, 28 logical CPUs and 30.5 GB of host RAM. The Ollama server is shared with other agents. Before each experiment no other model was loaded and the GPU was idle; two other processes held about 1 GB of GPU memory, which is included in every GPU memory number below. GB means 1024 MB, as the platform prints it.

R1 is [examples/real/model-comparison.yaml](examples/real/model-comparison.yaml): four models, six prompts, three repetitions, temperature 0, seed 42, `num_ctx` 4096, `max_tokens` 256, `think: false` (`think: low` for `gpt-oss:20b`, which cannot switch reasoning off). R2 is `mrp rerun` of R1. Both have 72 runs and all 144 succeeded.

### Per model (R1)

| Model | Quantization (reported) | Runner | Checks passed | TTFT | Duration | Tokens/s | Cold load | In GPU / in memory | Outside GPU | GPU peak | CPU mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `mistral-small3.2` | Q4_K_M | ggml | 15/15 | 28 ms | 188 ms | 69.2 | 3.29 s | 14.1 / 14.1 GB | 0% | 16.8 GB | 4.1% |
| `gpt-oss:20b` | MXFP4 | ggml | 15/15 | 52 ms | 174 ms | 206.0 | 8.33 s | 11.9 / 11.9 GB | 0% | 13.9 GB | 4.4% |
| `hf.co/KarLexAI/Qwen4-35B-A3B-GGUF:IQ1_M` | IQ2_M | ggml | 15/15 | 50 ms | 124 ms | 167.5 | 6.76 s | 13.8 / 13.8 GB | 0% | 16.7 GB | 3.9% |
| `qwen4:35b-a3b-q4_K_M` | Q4_K_M | llamacpp | 15/15 | 61 ms | 129 ms | 146.1 | 9.71 s | 20.2 / 33.4 GB | 39% | 23.5 GB | 8.9% |

TTFT and duration are medians over warm runs; tokens/s is the median generation speed reported by Ollama; cold load is the load time of the first run of each model (one run per model). Five prompts have a check; `summary` has none, so 15 of 18 runs per model are checked.

### Compression or offload: the Qwen4 pair

The same model, Qwen4 35B-A3B, in two quantizations:

- IQ1_M fits in GPU memory (13.8 GB). Q4_K_M does not: Ollama keeps 20.2 GB on the GPU and 13.2 GB (39%) outside it, and the GPU peak reaches 23.5 of 24 GB.
- Both pass all 15 checks, so on these prompts neither the heavy compression nor the offload cost accuracy.
- The offloaded Q4_K_M generates 13% fewer tokens per second (146.1 against 167.5), loads 3 s slower from cold (9.7 against 6.8 s) and uses more CPU (mean 8.9% against 3.9%; 7.4% against 4.7% in R2).

Caveats:

- The two versions use different Ollama runners (`ggml` and `llamacpp`), so the speed difference is not only quantization and offload.
- The tag says IQ1_M; Ollama reports IQ2_M. Ollama reports 55.5B and 56.4B parameters, not 35B. The environment fingerprint stores the tag and the reported values side by side.
- Ollama reports 13.8 GB in memory for IQ1_M, whose file is 19.8 GB. The platform records what the server reports.
- Host RAM is measured as total minus available memory. Ollama maps model files into memory, so the offloaded weights sit in the page cache and are not in that number; the share outside GPU memory from `/api/ps` is the measure of offload.

### Reproducibility (R2 against R1)

- Same configuration hash (`8c91e20862a7`), same model digests, Ollama version, GPU and driver: no environment drift.
- 72 of 72 answers identical at temperature 0, and the same pass rates.
- Median tokens/s 0.8% to 3.5% lower in R2.
- R2 is the first experiment with the one-second pause before each baseline sample (see [Real mode](#real-mode)). Its median TTFT is 14 to 28 ms higher and its median duration 1 to 36 ms longer than R1's; the pause is the one known difference between the two executions.
- R1, measured before the pause existed, flagged 68 of 72 runs with "GPU busy" on an idle GPU; R2 flagged none.

### Temperature (R3)

R3 is [examples/real/temperature-sweep.yaml](examples/real/temperature-sweep.yaml): `mistral-small3.2` on the same six prompts at temperature 0, 0.7 and 1.2, three repetitions each with seeds 42, 43 and 44, 54 runs.

- All 15 checks passed at every temperature.
- Each checked prompt gave one answer at every temperature. Only `summary` varied: one answer across the three repetitions at 0, three different answers at 0.7 and three at 1.2.
- Median tokens/s: 68.9 at 0, 71.0 at 0.7, 71.4 at 1.2.

### What these numbers do not show

- Six short prompts, three repetitions and one machine are not a benchmark. Answers are short: the median run generates 8 to 9 tokens, or 29 for `gpt-oss:20b` including its reasoning. Tokens per second therefore come from short generations.
- The checks test whether a model gives the expected fact or format, not the quality of an answer. All four models pass every check here, so the checks do not separate them.
- GPU memory is device-level and includes the other processes on the GPU.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `MRP_MODE` | `demo` | `demo` (simulator) or `real` (Ollama) |
| `MRP_DATA_DIR` | `data` | Directory of the database files |
| `MRP_DB` | `data/<mode>.db` | Database file, overrides the per-mode default |
| `MRP_OLLAMA_URL` | `http://localhost:11434` | Ollama server (real mode) |
| `MRP_BIND` | `127.0.0.1` | Address of the dashboard and API |
| `MRP_PORT` | `8000` | Port of the dashboard and API |
| `MRP_DEMO_SPEED` | `0.5` | Wall-clock seconds per simulated second; the demo takes about 90 s at 0.5, `0` means no waiting |
| `MRP_SAMPLE_INTERVAL` | `0.5` | Seconds between resource samples |
| `MRP_GPU_INDEX` | `0` | NVIDIA GPU to monitor |

## Development and testing

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

The tests follow the scenarios of the [specs](openspec/specs/):

- Unit tests (`tests/unit/`): validation and expansion of experiment files, the configuration hash, lifecycle transitions, failure classification, answer checks, the simulator, comparisons, the environment fingerprint and the Ollama client.
- Integration tests (`tests/integration/`) run workers in demo mode on a temporary database: submission to result, retries, timeouts, cancellation, lease recovery, two workers on one queue, reruns, mode isolation, the API, the CLI, the dashboard pages and the demo.
- The Ollama backend is tested against responses recorded from a real server ([tests/fixtures/ollama/](tests/fixtures/ollama/)) through `httpx.MockTransport`, including a stream, a missing model, out of memory, an error inside the stream and a refused connection. No test needs Ollama.
- Two tests were checked by mutation: a non-atomic queue claim makes the two-worker test fail, and keeping timestamps in the stable export makes the demo reproducibility test fail.

Tests marked `ollama` need the real-mode machine (they read the NVIDIA GPU through NVML) and are skipped by default; run them there with `uv run pytest -m ollama`.

CI (`.github/workflows/ci.yml`) runs the lint, type and test commands on Python 3.12 and 3.14, the reproducibility check below, the tests inside the Docker image and a start of the demo container.

The demo reproducibility check runs the demo twice from empty databases and compares `mrp export --stable` of all four experiments byte by byte:

```bash
scripts/check-demo-reproducibility.sh
```

## Project layout

```text
src/mrp/
  spec.py             experiment file: validation, expansion into runs, configuration hash
  db.py               schema and connections (SQLite, WAL)
  repository.py       all SQL, including the queue claim and lease recovery
  lifecycle.py        allowed run transitions and experiment status
  worker.py           run loop: claim, heartbeat, sampling, timeout, cancel, retry
  failures.py         error types, transient or permanent, hints
  scoring.py          contains, regex and exact checks
  compare.py          summaries, comparisons, identical answers
  export.py           CSV and JSON export, also the stable form for the reproducibility check
  fingerprint.py      environment fingerprint and drift
  service.py          submit and rerun, shared by the CLI, API and dashboard
  runtime.py          builds the adapters and workers for the current mode
  backends/           Ollama client and simulator
  monitoring/         NVML and psutil monitor, simulated monitor
  api.py, cli.py      REST API and the mrp command
  demo.py, doctor.py  the demo scenario and its self-check; setup checks
  web/                dashboard routes, templates, SVG charts, static files
examples/demo/        D1 to D3
examples/real/        R1 and R3
tests/                unit and integration tests, recorded Ollama responses
scripts/              demo reproducibility check
openspec/             proposal, specs, design and tasks of the change
```

## Limitations

- One machine and one GPU. There is no scheduler across machines, no GPU reservation and no access control; the server binds to `127.0.0.1` by default.
- GPU numbers are device-level and include every process on the GPU. Per-process attribution is not possible on a shared Ollama server, so the platform warns instead.
- Expected-answer checks test facts and formats, not answer quality. There is no model-graded scoring.
- Ollama errors are classified by HTTP status and message text, which can change between Ollama versions.
- Host RAM does not include memory-mapped model weights held in the page cache.

The [design](openspec/changes/archive/2026-12-23-build-mini-research-platform/design.md) lists the alternatives that were rejected and the known risks.

## Documents

- [AI_WORKFLOW.md](AI_WORKFLOW.md): how the project was built with an AI coding agent and OpenSpec, who decided what, and what was corrected along the way.
- [openspec/specs/](openspec/specs/): the nine capability specs, with requirements and scenarios.
- [openspec/changes/archive/2026-12-23-build-mini-research-platform/](openspec/changes/archive/2026-12-23-build-mini-research-platform/): the archived change: proposal, design and tasks.
- [mini-research-project-OpenSpec.md](mini-research-project-OpenSpec.md): the brief.

## License

MIT, see [LICENSE](LICENSE).
