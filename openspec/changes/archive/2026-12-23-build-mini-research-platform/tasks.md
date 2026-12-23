# Tasks

## 1. Project skeleton

- [x] 1.1 Create `pyproject.toml` (src layout, hatchling, console script `mrp`, runtime and dev dependencies from design.md), `uv.lock`, `.gitignore` (`data/`, `.venv/`, the job-posting PDF, `.claude/`, `.agents/`) and `LICENSE` (MIT); verify `uv sync` succeeds and `uv run mrp --help` prints the command group
- [x] 1.2 Add `config` (environment settings, database path per mode) and a `README.md` skeleton (purpose, install with uv or pip, development commands); verify unit tests for defaults and for `MRP_MODE=real` → `data/real.db`, and that `ruff check`, `mypy src` and `pytest` pass

## 2. Experiment definition

- [x] 2.1 Implement the experiment models in `spec` (required and optional fields, ranges, supported parameters, `model_overrides`, `expect`) with errors that carry field paths and YAML line numbers; verify unit tests for the format, validation, parameter, override and expected-answer scenarios of `experiment-definition`
- [x] 2.2 Implement the sweep grid, expansion into ordered runs, seeds per repetition, the 500-run limit, the normalized snapshot and the SHA-256 hash; verify unit tests for the sweep, run count and order, limit, seed and hash scenarios
- [x] 2.3 Write the shared prompt set and `examples/demo/{model-comparison,temperature-sweep,failure-investigation}.yaml` and `examples/real/{model-comparison,temperature-sweep}.yaml` (Q4_K_M listed last with `keep_alive: 1m`, `num_ctx: 4096`); verify a test that loads every example, checks that demo and real prompts are identical and that D1 expands to 72 runs

## 3. Storage, lifecycle and submission

- [x] 3.1 Implement `db` and `repository` (five tables, WAL, busy timeout, schema version check); verify tests that a new database gets the schema, a database with another version is refused, and a rejected submission stores nothing
- [x] 3.2 Implement `lifecycle` (transition table, experiment status recomputed in the same transaction, one event per change); verify unit tests for the refused transition and every experiment-status scenario
- [x] 3.3 Implement `service.submit` and `mrp submit`, and add the experiment file reference to the README; verify CLI tests that submission prints the id and run count, that the experiment and runs are `queued` with events, and that the README example file is valid

## 4. Simulator and worker

- [x] 4.1 Define the backend, monitor and clock protocols; implement `WallClock`, `VirtualClock` and `SimulatedBackend` (profiles, answers to the shared prompts, temperature effect, offload, out-of-memory, `sim/flaky-8b`, `sim/stalled-8b`, unknown models); verify unit tests for determinism across databases, the offload and too-large scenarios and the catalogue scenarios
- [x] 4.2 Implement `SimulatedMonitor` with samples derived from the simulated timeline; verify tests that offsets increase, samples are identical between executions and peak GPU memory reflects the model size
- [x] 4.3 Implement the worker claim loop (atomic claim, one run at a time, `--concurrency`, result and samples written in one transaction) and `mrp worker`; verify an integration test that a demo experiment ends `succeeded` with metrics and samples, and a test where two workers process 50 runs and each run executes exactly once; temporarily make the claim non-atomic, confirm the test fails, restore it and record the result
- [x] 4.4 Implement `failures` (types, retryable set, hints), retry with `not_before` backoff, run timeout on the clock, and cancellation of queued and running runs; verify integration tests for the flaky retry, the missing model without retry, the stalled model timing out twice, cancellation of a running experiment within 5 s, refused cancellation of a finished one, and the event timeline of a retried run
- [x] 4.5 Implement heartbeats, the `workers` table and lease recovery; verify a test where a run with a 31-second-old heartbeat is returned to the queue as `worker_lost` and finished by a new worker
- [x] 4.6 Implement `scoring` (`contains`, `regex`, `exact`) and the cold-start flag; verify unit tests for the expected-answer and cold-start scenarios of `results-and-history`

## 5. Real mode

- [x] 5.1 Check `/api/ps` for foreign models, then record Ollama fixtures: one short streaming answer from `mistral-small3.2`, one reply for a non-existent model, `/api/tags`, `/api/ps` and `/api/version`; write the connection-refused and out-of-memory cases by hand from Ollama's error format and mark them as constructed; verify the fixture files exist and contain no host-specific secrets
- [x] 5.2 Implement `OllamaBackend` (streaming `/api/generate`, per-request options, time to first token, reasoning kept apart, metrics from the final chunk, 1 s read-timeout loop, classification); verify `httpx.MockTransport` tests for success metrics, reasoning split, `model_not_found`, `backend_unavailable`, `out_of_memory`, a stalled stream ending in `timeout` and cancellation mid-stream
- [x] 5.3 Implement `SystemMonitor` (NVML and psutil, no-GPU fallback), baseline sample, busy-GPU warning and model placement from `/api/ps`; verify unit tests with a fake NVML and recorded `/api/ps`, and check on the RTX 4090 that a sample shows the GPU name and memory
- [x] 5.4 Implement `fingerprint` (real and demo), drift comparison and `mrp doctor`, and add the real-mode setup to the README; verify tests that the fingerprint keeps the tag `IQ1_M` and the reported `IQ2_M`, that a changed digest is listed as drift, and the doctor exit codes for a missing model and for missing NVML
- [x] 5.5 Enforce mode isolation and mode labels in exports; verify tests that real mode does not list demo experiments and that CSV rows carry `mode`

## 6. Rerun, comparison and history

- [x] 6.1 Implement rerun from the snapshot with lineage; verify tests that a rerun after editing the example file keeps the original hash, seeds and run order, and that both pages link each other
- [x] 6.2 Implement `compare` (summaries per model and parameter combination, pass rate, cold starts kept out of medians, prompt × model matrix, alignment of 2–4 experiments, configuration diff, identical-answer share, rerun reproducibility summary); verify unit tests for every scenario of `experiment-comparison` and the reproducibility summary scenario
- [x] 6.3 Implement history queries and the commands `mrp ls`, `show` (with failed runs and hints), `compare`, `rerun`, `cancel` and `export` (CSV and JSON), and add the CLI reference to the README; verify `CliRunner` tests for each command

## 7. API and dashboard

- [x] 7.1 Implement the REST API and `/healthz` from design.md and add an API section to the README; verify `TestClient` tests for 201, 404, 409 on cancelling a finished experiment, 422 with field paths for bad YAML, 422 for 5 compare ids, CSV and JSON export, and the health fields
- [x] 7.2 Build the layout and header (mode, worker state, queue length, GPU) and the experiment list with filters, compare selection and the `SIMULATED` label; verify `TestClient` tests on the rendered HTML and a check in a browser
- [x] 7.3 Build the experiment page (summary, SVG bar charts, matrix, runs, configuration, fingerprint, timeline, rerun and cancel buttons, htmx refresh every 2 s while running); verify `TestClient` tests for the fragments and a browser check while the demo runs
- [x] 7.4 Build the run page (error panel first, memory chart, events), the comparison page and the failures page; verify a `TestClient` test for the failures-after-demo scenario and a browser check of each page
- [x] 7.5 Build the new-experiment form (YAML editor prefilled from an example, field errors shown inline); verify a `TestClient` test that invalid YAML shows field errors and valid YAML redirects to the new experiment

## 8. Demo and delivery

- [x] 8.1 Implement `mrp demo` (reset only the demo database, refuse in real mode, submit D1–D3 and the rerun D4, embedded worker and server, `--no-serve` summary with self-check) and add the quick start to the README; verify `mrp demo --no-serve` exits 0, a test that `data/real.db` is untouched, and that the demo finishes within 3 minutes at the default speed
- [x] 8.2 Add a demo reproducibility check that runs the demo twice and compares exports without identifiers and timestamps; verify the two exports are byte-identical
- [x] 8.3 Write the Dockerfile and `compose.yaml` from design.md; verify `docker compose up -d`, `curl -f http://127.0.0.1:8000/healthz` within 3 minutes, four experiments on the dashboard, a non-root user in the container, and note the image size
- [x] 8.4 Write the GitHub Actions workflow (ruff, format check, mypy, pytest on 3.12 and 3.14, docker build); verify by running the same commands locally, including pytest on 3.12 inside the image

## 9. Real-mode measurement

- [x] 9.1 Check that `/api/ps` shows no foreign model and `free -g` shows at least 16 GB available, run `mrp doctor examples/real/model-comparison.yaml`, then submit R1; verify 72 finished runs with GPU samples, a share outside GPU above 0 for `qwen4:35b-a3b-q4_K_M` (or an `out_of_memory` record), and that the model is unloaded afterwards
- [x] 9.2 Rerun R1 as R2 (and R3 only if the GPU is free); verify the reproducibility summary and the drift result on the R2 page
- [x] 9.3 Add the measured results to the README (date, Ollama version, GPU, driver, per-model table, the Qwen4 pair with its caveats about runners and reported quantization); verify every number against `mrp export` of R1 and R2

## 10. Project documents

- [x] 10.1 Write `AI_WORKFLOW.md` (brief, OpenSpec flow, who did what, decisions and corrections including the second Qwen4 model and the stalled model, one requirement traced from scenario to design, code and test); verify every link resolves
- [x] 10.2 Write `INTERVIEW.md` (main decisions, trade-offs, limitations, future improvements, mapping to the job requirements, likely questions with answers); verify every link resolves and each claim matches the code
- [x] 10.3 Complete the README (architecture diagram, capabilities, limitations, project layout, testing); verify every documented command runs as written

## 11. Final verification

- [x] 11.1 Run `ruff check`, `ruff format --check`, `mypy src`, `pytest`, `openspec validate build-mini-research-platform --strict`; review the code against every spec scenario and record the actual results for the handover
  - Results 2026-12-21: ruff and format clean; mypy 32 files, no issues; pytest 286 passed, 1 deselected (the `ollama` test passes on the RTX 4090); strict validation passes; demo exports byte-identical (sha256 128f3c15…); Docker test stage passes on Python 3.12; the suite also passes on 3.11. All 109 scenarios traced to tests; two bugs fixed with tests (retry after a cancel request, worker heartbeat not renewed on claim), four spec texts corrected, worker list added to the dashboard. Details in AI_WORKFLOW.md, "Final verification".

## Workflow follow-up

- Demo and measurement review by the user; fix requested issues within scope.
- Commit and push only on explicit instruction; before publishing, check that the PDF, `data/` and agent skill folders are not tracked.
- Archive the change only on explicit instruction, then verify the resulting `openspec/specs/`.
