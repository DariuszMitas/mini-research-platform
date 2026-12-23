# Proposal

## Why

Researchers testing local language models often keep prompts, parameters and timings in notebooks and shell history. Runs are hard to repeat, failures hard to explain, and timings come without the GPU state behind them. This project is a small platform that makes such experiments structured, repeatable and observable, and that anyone can try without a GPU.

## What Changes

- New Python application `mrp`; no code exists yet.
- Experiments are YAML files: models, prompts with optional expected answers, parameter sweeps, per-model overrides, repetitions, timeout and retry limit. Each submission stores an immutable snapshot and a SHA-256 hash of the configuration.
- A SQLite-backed queue expands each experiment into runs (model × prompt × parameter combination × repetition). A worker executes one run at a time by default, with retries for transient errors, timeouts, cancellation and recovery after a worker crash.
- Two execution modes per platform instance: real mode calls Ollama on the host; demo mode uses a deterministic simulator with fictional `sim/` models. Each mode has its own database.
- During each run the platform samples GPU (NVML), CPU and RAM, and records Ollama timing data, tokens per second, time to first token, model load time and the share of the model outside VRAM.
- Comparison of models within an experiment and of 2–4 experiments side by side, including identical-output rate and environment drift for repeated configurations.
- Failure classification with hints, error details, event timeline and resource samples up to the failure.
- Interfaces: CLI (`mrp submit|ls|show|compare|rerun|cancel|export|worker|serve|demo|doctor`), REST API (FastAPI) and a server-rendered dashboard.
- `mrp demo` builds a deterministic demonstration from an empty database; `docker compose up` runs it without installing Python.
- Real-mode reference scenario on an RTX 4090: `mistral-small3.2`, `gpt-oss:20b` and Qwen4 35B-A3B in two quantizations (IQ1_M fits in VRAM, Q4_K_M does not).
- Tests (unit, demo-mode integration, Ollama backend on recorded responses, API, CLI), CI, Dockerfile.
- Documents: `README.md`, `AI_WORKFLOW.md`, `INTERVIEW.md`.

Out of scope: authentication and roles, multi-node or multi-GPU scheduling, Kubernetes, Prometheus and Grafana, LLM-as-judge scoring, prompt datasets loaded from files, downloading or deleting models, PostgreSQL, inference servers other than Ollama (for example vLLM), production hardening.

## Capabilities

### New Capabilities

- `experiment-definition`: YAML experiment format, validation, expansion into runs, configuration snapshot and hash.
- `experiment-execution`: submission, run queue, lifecycle states, worker, retries, timeouts, cancellation, recovery of runs from a lost worker.
- `execution-modes`: Ollama backend for real mode, deterministic simulator for demo mode, separation of their data, preflight check (`mrp doctor`).
- `resource-monitoring`: GPU, CPU and RAM sampling during runs, per-run summaries, baseline and busy-GPU warning, model offload share.
- `results-and-history`: stored outputs and metrics, expected-answer checks, experiment and run history with filters, CSV and JSON export.
- `experiment-comparison`: per-model and per-parameter summaries, prompt × model matrix, comparison of 2–4 experiments and their configuration differences.
- `reproducibility`: rerun from the stored snapshot, environment fingerprint, drift warning, identical-output rate.
- `failure-investigation`: error types, retryable versus permanent errors, hints, failure details and a failures view grouped by type and model.
- `demo-scenario`: the `mrp demo` command and the four demonstration experiments.

### Modified Capabilities

None.

## Impact

- Creates the whole code base: `pyproject.toml`, `uv.lock`, `src/mrp/`, `tests/`, `examples/`, `Dockerfile`, `compose.yaml`, `.github/workflows/ci.yml`, documents.
- Runtime dependencies: FastAPI, uvicorn, Jinja2, pydantic, PyYAML, httpx, Typer, psutil, nvidia-ml-py. Development: pytest, ruff, mypy. htmx is vendored as a static file.
- External systems: the host Ollama server in real mode only. It is shared with other agents, so the platform sends one request at a time and uses per-request options only.
- Network: binds to `127.0.0.1` by default; `MRP_BIND` changes it.
