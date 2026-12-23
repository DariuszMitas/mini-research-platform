# Design

## Context

Greenfield project; motivation in proposal.md (Why). Requirements are in the nine capability specs of this change.

Constraints that shape the design:

- 3–4 days of work, one engineer with an AI coding agent.
- One development machine: RTX 4090 (24 GB), 30 GB RAM, Ollama 0.40 shared with other agents, Python 3.14, uv 0.14, Docker 29.
- Visitors of the public repository usually have no GPU and no models, so every requirement must be demonstrable and testable in demo mode, including in CI.

## Goals / Non-Goals

**Goals:**

- One code path for both modes: demo mode replaces only the inference backend, the resource monitor and the clock.
- Every spec scenario that does not need a real GPU runs as an automated test in demo mode or against recorded Ollama responses.
- The demo starts with one command (`mrp demo` or `docker compose up`).
- Storage and queue logic stay small and readable: plain SQL in one module.

**Non-Goals:**

- Throughput beyond one machine, or several GPUs.
- Isolation between users.
- Schema migrations: the database carries a schema version and the platform refuses to open a database with another version.
- Backends other than Ollama and the simulator.

## Architecture

```
            ┌───────────── service layer (submit, rerun, cancel, queries, compare) ─────────────┐
 CLI (Typer)│                                                                                  │
 REST (FastAPI) ──────────────►  repository (SQL)  ──►  SQLite, WAL  (data/<mode>.db)            │
 Dashboard (Jinja2 + htmx)   │                                                                  │
            └──────────────────────────────────────────────────────────────────────────────────┘
                                              ▲
                              claim / heartbeat / results
                                              │
                                   worker ────┼──► InferenceBackend  ─ OllamaBackend | SimulatedBackend
                                              ├──► ResourceMonitor   ─ SystemMonitor (NVML + psutil) | SimulatedMonitor
                                              └──► Clock             ─ WallClock | VirtualClock
```

Package `src/mrp/`:

| Module | Responsibility |
|---|---|
| `config` | Settings from environment: `MRP_MODE`, `MRP_DATA_DIR`, `MRP_DB`, `MRP_OLLAMA_URL`, `MRP_BIND`, `MRP_PORT`, `MRP_DEMO_SPEED`, `MRP_SAMPLE_INTERVAL`, `MRP_GPU_INDEX` |
| `spec` | pydantic models of the experiment file, validation, sweep grid, expansion into runs, snapshot, hash |
| `db`, `repository` | Connection setup (WAL, busy timeout, schema version), all SQL |
| `lifecycle` | Allowed run transitions, derivation of experiment status |
| `worker` | Claim loop, heartbeat, lease recovery, retry, timeout, cancellation, sampling, result write |
| `backends/` | `base` (protocol and result types), `ollama`, `simulated` |
| `monitoring/` | `base`, `system`, `simulated` |
| `failures` | Error types, retryable set, classification, hints |
| `scoring` | `contains`, `regex`, `exact` checks |
| `fingerprint` | Environment capture and drift comparison |
| `compare` | Summaries, matrix, experiment comparison, configuration diff, identical-answer share |
| `service` | Use cases shared by CLI, API and dashboard |
| `api`, `web/`, `cli` | Interfaces |

Process model: `mrp serve` (uvicorn) and `mrp worker` are separate processes sharing the database file. `mrp serve --worker` and `mrp demo` run the worker in a background thread of the server process, so the demo is one command.

## Decisions

### 1. SQLite is both the store and the queue

A queued run is claimed in one short write transaction: `BEGIN IMMEDIATE`, then `UPDATE runs SET status='running', worker_id=?, attempt=attempt+1, heartbeat_at=? WHERE id = (SELECT id FROM runs WHERE status='queued' AND not_before <= ? AND <experiment in the worker's mode> ORDER BY experiment_id, run_index LIMIT 1) RETURNING *`. Experiment ids grow with submission order, so the queue is first in, first out per experiment. WAL mode lets the dashboard read while the worker writes; `busy_timeout` is 5 s.

Rejected: Celery or RQ with Redis (one more service to install for every visitor, and the queue state would live apart from the results); PostgreSQL (`SELECT … FOR UPDATE SKIP LOCKED` is the scalable form of the same idea, but needs a server). The cost is that workers must share one host, which matches the single-GPU scope.

### 2. Standard-library `sqlite3` with explicit SQL

Five tables, all queries in `repository.py`. Each thread opens its own connection. The schema version is stored in `PRAGMA user_version`.

Rejected: SQLAlchemy or SQLModel. An ORM adds session and threading rules and hides the claim query, which is the part worth reading.

Tables (main columns):

- `experiments`: id, name, description, mode, status, config_yaml, config_json, config_hash, parent_id, fingerprint_json, cancel_requested, run_total, created_at, started_at, finished_at.
- `runs`: id, experiment_id, run_index, model, prompt_id, prompt_text, system_prompt, params_json, seed, repetition, status, attempt, max_attempts, not_before, worker_id, heartbeat_at, started_at, finished_at, answer, reasoning, check_result, metric columns (duration_ms, ttft_ms, load_ms, prompt_tokens, gen_tokens, gen_tps, prompt_tps, cold_start), resource summary columns, offload_share, warning, error_type, error_message, error_hint, error_trace.
- `resource_samples`: run_id, attempt, t_ms, gpu_util, gpu_mem_mb, cpu_util, ram_mb, baseline flag.
- `events`: id, experiment_id, run_id, ts, kind, message, data_json.
- `workers`: id, hostname, pid, started_at, heartbeat_at, current_run_id.

The experiment status is stored and recomputed from run counts in the same transaction as every run transition, so the history list needs no aggregation.

### 3. Three injected adapters: backend, monitor, clock

`InferenceBackend.generate(request, on_token, should_stop) -> GenerationResult`, plus `server_info()`, `model_info(names)` and `loaded_models()`. `ResourceMonitor.sample()` and `info()`. `Clock.now()` and `Clock.sleep()`.

Demo mode uses `SimulatedBackend`, `SimulatedMonitor` and `VirtualClock`. The worker measures time, checks timeouts and takes samples through the clock, so demo metrics, timeouts and samples are independent of machine speed and of `MRP_DEMO_SPEED`; the virtual clock only sleeps `simulated duration × MRP_DEMO_SPEED` to make progress visible.

Each mode has its own database file by default. Lists also filter by the experiment's mode and a worker claims only runs of experiments in its own mode, so modes stay apart even when `MRP_DB` points both at one file. For the same reason `mrp demo` refuses to delete a database file that holds experiments of another mode. The default `MRP_DEMO_SPEED` of 0.5 makes the whole demo take about 90 s, long enough to watch the runs on the dashboard.

Rejected: simulating at the HTTP level (a fake Ollama server). It would also need a fake NVML and a fake clock, and would add a process to the demo.

### 4. Worker loop

One run at a time per worker (`--concurrency N` starts N loops). For each run: record a baseline sample and the loaded models; start the sampler (thread in real mode, clock ticks in demo), which also takes a last sample when the run ends so a run shorter than the interval still has a resource summary; call the backend with `should_stop` checking cancellation and the timeout; write the result, check result, metrics, the remaining samples, resource summary, model placement and events in one transaction. The baseline sample is stored before the request and new samples every 2 s while it runs, so the experiment page can show a running run's GPU use and a failed run keeps its samples up to the failure.

A worker renews its heartbeat once 2.5 s have passed, at the next call of `should_stop`; the backends call it at least once per second, so the gap stays below the 5 s the spec allows. Claiming a run writes the heartbeat of both the run and the worker, so a stream of runs shorter than 2.5 s keeps the worker's row fresh as well. At start and every 15 s a worker returns runs whose heartbeat is older than 30 s to the queue as `worker_lost`. In real mode retries set `not_before` to now + 5 s × attempt, so a restarting backend gets time to recover; later runs are claimed in the meantime. A retry, whether after a failed attempt or a lost worker, checks the experiment's cancel flag in the same transaction that would queue the run again: if the cancellation was requested, the run becomes `cancelled`. `request_cancel` runs in a `BEGIN IMMEDIATE` transaction too, so either it sees the queued retry and cancels it, or the retry sees the flag. In demo mode a retry can be claimed at once: a wall-clock wait would let the worker take another run first, and the run order (and with it the simulated loaded model) would then depend on `MRP_DEMO_SPEED`.

Rejected: running runs in parallel on the GPU by default. Two generations on one GPU change each other's tokens per second and memory, which would make the per-run measurements meaningless; Ollama would also serialise or swap models.

### 5. Ollama through streaming `/api/generate` over httpx

The request carries `model`, `system`, `prompt`, `stream: true`, `think`, `keep_alive` and `options` (`temperature`, `top_p`, `seed`, `num_predict` from `max_tokens`, `num_ctx`). The platform measures time to first token on the first chunk with `response` or `thinking` text, reads `load_duration`, `prompt_eval_count`, `prompt_eval_duration`, `eval_count` and `eval_duration` from the final chunk, and stores `thinking` apart from `response`.

The stream is read with a 1 s read timeout in a loop, so a stalled server still lets the worker check the run timeout and the cancel flag. Closing the response stops generation on the server.

Model metadata for the fingerprint comes from `/api/tags` (digest, size, parameter size, quantization) and `/api/version`; placement after each run from `/api/ps` (`size`, `size_vram`). With `keep_alive: 0` the model is already unloaded and placement is recorded as unknown.

Rejected: the `ollama` Python client (hides HTTP status codes needed for classification and adds a dependency); `/api/chat` (no benefit for single-turn prompts).

### 6. Failure classification

| Type | Retry | Detected from |
|---|---|---|
| `backend_unavailable` | yes | connection refused, reset or closed before the final chunk; HTTP 5xx or an error inside the stream without a memory message (the runner process failed) |
| `timeout` | yes | run time above `timeout_s` |
| `worker_lost` | yes | heartbeat older than 30 s |
| `model_not_found` | no | HTTP 404, or an error message saying the model was not found |
| `out_of_memory` | no | error text containing `out of memory`, `requires more system memory`, `CUDA error` or `insufficient memory` |
| `invalid_request` | no | other HTTP 4xx |
| `internal_error` | no | any other exception; stack trace stored |

Message patterns are kept in one table in `failures.py` and covered by tests on recorded responses.

### 7. Deterministic simulator

Every random draw uses `random.Random` seeded with SHA-256 of model, prompt id, prompt text, system prompt, parameters, seed and attempt. Each simulated model has a profile: size, tokens per second, skill, load time, quantization label. The simulator knows the correct answers of the six shared prompts and gives each checked prompt a fixed difficulty. At temperature 0 a model answers correctly when its skill reaches the prompt's difficulty, so repetitions agree, as greedy decoding does, and a more capable model passes every prompt a weaker one passes. Above 0 the chance of a correct answer is a logistic function of skill minus difficulty, lowered by temperature, drawn with the run's seed; a wrong answer is a plausible wrong variant.

The simulator keeps the last loaded model, as Ollama does: the first run of a model after another one pays the load time and is a cold start. Simulated hardware: 24 GB GPU with 1 GB baseline use, 32 GB host RAM. Share outside GPU = max(0, size − 23 GB) / size; tokens per second shrink and CPU use grows with that share. A model larger than GPU and RAM together fails with `out_of_memory`. `sim/flaky-8b` fails attempt 1 with `backend_unavailable`; `sim/stalled-8b` accepts the request and never produces a token.

The timeout case uses a stalled model rather than a slow one, so the demo outcome does not depend on tuning `timeout_s` against simulated load times.

### 8. Resource monitoring

`nvidia-ml-py` reads device `MRP_GPU_INDEX` (default 0); `psutil` reads host CPU and RAM. If NVML fails to initialise, GPU fields are empty and the run is marked. A run carries a busy-GPU warning when the baseline GPU utilisation is at least 10% or `/api/ps` lists a model the experiment does not use. NVML reports utilisation averaged over a window of up to 1 s, so in real mode the worker waits until 1 s has passed since its previous run ended before it takes the baseline; without the wait the first measurement (R1) flagged 68 of 72 runs on an otherwise idle GPU because the baseline saw the worker's own previous run. Rejected: per-process utilisation (`nvmlDeviceGetProcessUtilization`), because other agents' requests run in the same Ollama runner process. Demo mode skips the wait; the simulated monitor has no averaging window. Cost: up to 1 s per real run.

Rejected: polling `nvidia-smi` (process start per sample, text parsing).

### 9. Configuration hash and expansion order

The snapshot is the pydantic model dumped in JSON mode with all defaults filled; the hash is SHA-256 of `json.dumps(snapshot, sort_keys=True, separators=(",", ":"))`. The dashboard shows the first 12 hex characters.

Runs are expanded in the order model → parameter combination → prompt → repetition. Sweep axes are taken in parameter-name order, so two files with the same content in a different key order give the same runs in the same order. `model_overrides` take single values only: a per-model sweep would give models different grids and break the per-model comparison.

Parameters are validated by a small function per parameter rather than by pydantic union types, because a union reports one bad value as several errors with type names in the path, and the spec asks for one error at `parameters.<name>`.

### 10. Server-rendered dashboard

FastAPI routes render Jinja2 templates; htmx (vendored, no CDN) refreshes status fragments every 2 s while an experiment is running. Charts are inline SVG produced by small Python helpers: bar charts and line charts are enough.

Rejected: a React single-page app (build tooling, a second language); Streamlit (no REST API, hard to test); Chart.js from a CDN (external dependency at view time).

### 11. CLI uses the service layer directly

`mrp submit`, `ls`, `show`, `compare`, `rerun`, `cancel` and `export` open the database themselves, so they work without a running server; the worker picks up submitted runs.

### 12. Interfaces

REST: `POST /api/experiments` (YAML or JSON body), `GET /api/experiments?status=&q=`, `GET /api/experiments/{id}`, `GET /api/experiments/{id}/runs?format=json|csv`, `POST /api/experiments/{id}/rerun`, `POST /api/experiments/{id}/cancel`, `GET /api/runs/{id}`, `GET /api/compare?ids=`, `GET /api/failures`, `GET /healthz`. Validation errors return 422 with field paths.

Dashboard: experiment list (filters, compare selection), new experiment (YAML editor prefilled from an example), experiment page (summary, charts, matrix, runs, configuration, fingerprint, timeline, rerun and cancel buttons), run page, comparison page, failures page. The header shows mode, worker state, queue length and current GPU use; the experiment list page lists each worker with its id, current run and seconds since its last heartbeat. Comparisons match runs on model, prompt, parameters without the seed, and repetition: a rerun keeps its seeds anyway, and experiments with different base seeds can still be paired.

### 13. Packaging and delivery

src layout, `pyproject.toml` with hatchling, console script `mrp`, `uv.lock`. Dockerfile: two stages from `python:3.12-slim`, uv binary copied from `ghcr.io/astral-sh/uv`, `uv sync --frozen --no-dev` with a cache mount, non-root user, `HEALTHCHECK` on `/healthz`. `compose.yaml`: one service running `mrp demo`, port `${MRP_BIND:-127.0.0.1}:${MRP_PORT:-8000}:8000`. Real mode runs natively, where NVML and Ollama of the host are reachable without GPU container setup.

CI (GitHub Actions): `uv sync`, `ruff check`, `ruff format --check`, `mypy src`, `pytest` on Python 3.12 and 3.14, `docker build`.

### 14. Logging

Standard `logging` with a JSON formatter on stdout; lines about a run carry `experiment_id` and `run_id`. The `events` table is the record users see; logs are for operators.

### 15. Real-mode example layout

`examples/real/model-comparison.yaml` lists `qwen4:35b-a3b-q4_K_M` last, so the largest model loads once, after the others, and its `keep_alive: 1m` override frees GPU and host memory soon after its last run. `num_ctx: 4096` is set explicitly because the Qwen4 models advertise a context of about one million tokens and the server default could allocate a large KV cache.

## Risks / Trade-offs

- [Other agents use the shared GPU or Ollama during a measurement] → baseline sample and busy-GPU warning on each run; measurements started only when `/api/ps` shows no foreign model; results published with date and fingerprint.
- [Loading the 37 GB Q4_K_M model evicts other agents' models and takes about 15 GB of the 30 GB host RAM] → it runs last with `keep_alive: 1m`; `free -g` checked before the run; a failed load is recorded as `out_of_memory`, which is itself a result.
- [Requests from other agents interleave with ours in Ollama] → the platform sends one request at a time; interference cannot be prevented, only detected and documented.
- [Device-level GPU metrics include other processes] → labelled on every chart.
- [The two Qwen4 variants run on different Ollama runners] → runner and reported quantization recorded; README states that speed differences are not only due to quantization and offload.
- [GPU decoding at temperature 0 is not guaranteed to be deterministic] → reported as identical-answer share, not hidden.
- [Reasoning tokens make `gpt-oss:20b` slower in total time] → reasoning stored apart, marked in the comparison.
- [Simulated numbers taken for benchmarks] → fictional `sim/` names, `SIMULATED` label, separate database.
- [SQLite write contention between server and workers] → WAL, short transactions, busy timeout; acceptable at a few writes per second.
- [Expected-answer checks are shallow] → documented as fact and format checks, not quality scores.
- [Schedule overrun] → cut in this order: new-experiment form, CSV export, separate failures page (the status filter stays).
- [Development on Python 3.14, image on 3.12] → CI runs both.
- [No authentication] → default bind to `127.0.0.1`.

## Migration Plan

Not applicable: new project. Deleting `data/` resets both modes; `mrp demo` recreates the demo database.
