# execution-modes Specification

## Purpose

Runs the same platform either against real models served by a local Ollama server or against a deterministic simulator that needs no GPU, no models and no network.

## Requirements

### Requirement: One mode per platform instance
The platform SHALL run in the mode set by `MRP_MODE` (`demo` or `real`, default `demo`). Each experiment SHALL record the mode it ran in.

#### Scenario: Default mode
- **WHEN** a user starts `mrp serve` without setting `MRP_MODE`
- **THEN** the platform runs in demo mode and the dashboard header shows `DEMO`

### Requirement: Separate data per mode
Demo and real mode SHALL use separate database files (by default `data/demo.db` and `data/real.db`), so that simulated results never appear next to real ones.

#### Scenario: Switching mode
- **WHEN** a user runs `mrp demo` and then starts `mrp serve` with `MRP_MODE=real`
- **THEN** the experiment list in real mode does not contain the demo experiments

### Requirement: Simulated results are labelled
In demo mode the dashboard SHALL show a `SIMULATED` label on every experiment, run and comparison page, and every CSV or JSON export SHALL contain the mode.

#### Scenario: Demo export
- **WHEN** a user exports runs of a demo experiment as CSV
- **THEN** every row has the value `demo` in the `mode` column

### Requirement: Real-mode generation through Ollama
In real mode the system SHALL send each run as one streaming generation request to the Ollama server at `MRP_OLLAMA_URL` (default `http://localhost:11434`), with the run's model, system prompt, prompt and parameters as options of that request only.

#### Scenario: Parameters stay per request
- **WHEN** a run uses `num_ctx: 4096`, `think: false` and `keep_alive: 1m`
- **THEN** these values are sent in that run's request
- **AND** no Ollama server setting is changed

### Requirement: No model management
The system SHALL NOT download, delete, copy or create models on the Ollama server.

#### Scenario: Model not installed
- **WHEN** a real-mode run uses a model that Ollama does not have
- **THEN** the run fails with `model_not_found` and the hint names the command `ollama pull <model>`
- **AND** the platform does not download the model

### Requirement: Answer and reasoning kept apart
When a model returns reasoning text separately from its answer, the system SHALL store the reasoning apart from the answer and SHALL run expected-answer checks on the answer only.

#### Scenario: Reasoning model
- **WHEN** a run on `gpt-oss:20b` with `think: low` returns reasoning and the answer `391`
- **THEN** the run stores both texts separately and its `contains: "391"` check passes on the answer

### Requirement: Deterministic simulation
In demo mode the answer text and all metrics of a run SHALL depend only on its model, system prompt, prompt, parameters, seed, attempt number and the simulated model that was loaded before it (the simulator keeps the last model loaded, as Ollama does). The same inputs SHALL give identical results on any machine and on every execution.

#### Scenario: Same run twice
- **WHEN** the run `sim/small-8b`, prompt `arithmetic`, `temperature: 0`, seed 42 is executed as the first run in two separate demo databases
- **THEN** both runs have the same answer, token counts, durations and resource samples

### Requirement: Simulated model catalogue
Demo mode SHALL provide the models `sim/small-8b`, `sim/medium-24b`, `sim/moe-35b-q1`, `sim/moe-35b-q4`, `sim/huge-120b`, `sim/flaky-8b` and `sim/stalled-8b`. A larger dense model SHALL answer correctly more often and generate fewer tokens per second than a smaller one; of the two quantizations of the mixture-of-experts model, `sim/moe-35b-q1` SHALL answer correctly less often than `sim/moe-35b-q4`. Any other model name SHALL fail with `model_not_found`.

#### Scenario: Unknown simulated model
- **WHEN** a demo run uses `sim/missing`
- **THEN** the run fails with `model_not_found`

#### Scenario: Flaky model
- **WHEN** a demo run on `sim/flaky-8b` is executed
- **THEN** attempt 1 fails with `backend_unavailable` and attempt 2 succeeds

#### Scenario: Stalled model
- **WHEN** a demo run on `sim/stalled-8b` is executed
- **THEN** the model accepts the request and produces no token, so every attempt ends with `timeout`

### Requirement: Simulated hardware limits
The simulator SHALL model a GPU with 24 GB of memory and a host with 32 GB of RAM. A model larger than the GPU memory SHALL run with the excess share offloaded to the host, with fewer tokens per second and higher CPU use; a model larger than GPU and host memory together SHALL fail with `out_of_memory`.

#### Scenario: Offloaded model
- **WHEN** demo runs on `sim/moe-35b-q1` (21 GB) and `sim/moe-35b-q4` (37 GB) use the same prompt
- **THEN** the `sim/moe-35b-q4` run reports a share of the model outside GPU memory above zero and fewer tokens per second than the `sim/moe-35b-q1` run

#### Scenario: Model too large
- **WHEN** a demo run uses `sim/huge-120b` (70 GB)
- **THEN** the run fails with `out_of_memory` after attempt 1

### Requirement: Demo speed
Demo metrics and demo timeouts SHALL use simulated time. The wall-clock wait of a demo run SHALL be its simulated duration multiplied by `MRP_DEMO_SPEED` (default 0.5); the value 0 SHALL mean no waiting.

#### Scenario: Fast demo for tests
- **WHEN** a demo experiment runs with `MRP_DEMO_SPEED=0`
- **THEN** it finishes without waiting and its metrics, statuses and error types equal those of a run with the default speed

### Requirement: Demo needs no GPU, models or network
Demo mode SHALL work on a machine without an NVIDIA GPU, without Ollama and without network access.

#### Scenario: Plain container
- **WHEN** the demo runs in the Docker image on a machine without a GPU
- **THEN** all demo experiments reach their expected final statuses

### Requirement: Preflight check
`mrp doctor [experiment-file]` SHALL check that the database is writable and, in real mode, that Ollama answers and reports its version, that NVML is available and that every model of the given experiment is installed. It SHALL print one line per check and exit with a non-zero code when a blocking check fails.

#### Scenario: Missing model before a real experiment
- **WHEN** a user runs `mrp doctor examples/real/model-comparison.yaml` in real mode and one listed model is not installed
- **THEN** the output marks that model as missing with the hint `ollama pull <model>`
- **AND** the command exits with a non-zero code

#### Scenario: No GPU
- **WHEN** a user runs `mrp doctor` in real mode on a machine without NVML
- **THEN** the GPU check is reported as a warning and the command still exits with code 0 if Ollama and the database are fine
