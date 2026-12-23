# demo-scenario Specification

## Purpose

Gives any visitor a complete, deterministic demonstration of the platform in about two minutes, from an empty database and without a GPU, models or network.

## Requirements

### Requirement: Demo command
`mrp demo` SHALL reset the demo database, submit the demonstration experiments, start a worker and the dashboard, and print the dashboard URL. With `--no-serve` it SHALL wait until all demonstration experiments have finished, print a summary and exit.

#### Scenario: Start the demo
- **WHEN** a user runs `mrp demo`
- **THEN** the output contains the dashboard URL and the experiment list shows four demonstration experiments

### Requirement: Demo touches only demo data
`mrp demo` SHALL delete and recreate only the demo database. It SHALL refuse to run when `MRP_MODE` is `real`.

#### Scenario: Real data is safe
- **WHEN** a user runs `mrp demo` while `data/real.db` contains experiments
- **THEN** `data/real.db` is unchanged

#### Scenario: Started in real mode
- **WHEN** a user runs `mrp demo` with `MRP_MODE=real`
- **THEN** the command exits with a non-zero code and a message that the demo runs only in demo mode

### Requirement: Demonstration experiments
The demo SHALL submit, in this order: D1 `model-comparison` (`sim/small-8b`, `sim/medium-24b`, `sim/moe-35b-q1`, `sim/moe-35b-q4` × 6 prompts × 3 repetitions, temperature 0, 72 runs); D2 `temperature-sweep` (`sim/small-8b` × 6 prompts × temperature 0, 0.7 and 1.2 × 3 repetitions, 54 runs); D3 `failure-investigation` (`sim/flaky-8b`, `sim/stalled-8b`, `sim/huge-120b`, `sim/missing` × 2 prompts, 8 runs); D4, a rerun of D1.

#### Scenario: Experiment files
- **WHEN** a user lists `examples/demo/`
- **THEN** it contains `model-comparison.yaml`, `temperature-sweep.yaml` and `failure-investigation.yaml`, which the demo submits unchanged

### Requirement: Shared prompt set
D1 and D2 SHALL use the prompts `arithmetic`, `fact`, `date-extraction`, `time-reasoning`, `json-format` (each with an expected answer) and `summary` (without one), the same prompts as the real-mode example experiments.

#### Scenario: Same prompts in both modes
- **WHEN** the prompts of `examples/demo/model-comparison.yaml` and `examples/real/model-comparison.yaml` are compared
- **THEN** their ids, texts and expected answers are identical

### Requirement: Expected demo outcome
After the demo finishes, D1, D2 and D4 SHALL be `succeeded` and D3 SHALL be `partially_failed`, with the `sim/flaky-8b` runs succeeded on attempt 2, the `sim/stalled-8b` runs failed with `timeout` after 2 attempts, the `sim/huge-120b` runs failed with `out_of_memory` and the `sim/missing` runs failed with `model_not_found`. `mrp demo --no-serve` SHALL exit with a non-zero code if any of these outcomes differs.

#### Scenario: Demo self-check
- **WHEN** a user runs `mrp demo --no-serve`
- **THEN** it prints the four experiments with their statuses and run counts and exits with code 0

### Requirement: Demo reproducibility
Two executions of the demo from an empty database SHALL produce identical exported run data apart from identifiers and timestamps.

#### Scenario: Two demo executions
- **WHEN** `mrp demo --no-serve` is run twice and the runs of all experiments are exported each time without identifiers and timestamps
- **THEN** the two exports are byte-identical

### Requirement: Demo duration
With the default `MRP_DEMO_SPEED` the whole demo SHALL finish within 3 minutes on a typical laptop, so that progress can be watched on the dashboard.

#### Scenario: Watching the demo
- **WHEN** a user starts `mrp demo` and opens the dashboard
- **THEN** runs move from `queued` to finished statuses while the page is open and all four experiments finish within 3 minutes

### Requirement: Demo in a container
`docker compose up` SHALL build and start the demo and serve the dashboard on `127.0.0.1:8000`, with a health check on `/healthz`.

#### Scenario: Compose start
- **WHEN** a user runs `docker compose up -d` in a fresh clone
- **THEN** within 3 minutes `curl -f http://127.0.0.1:8000/healthz` succeeds and the dashboard lists the four demonstration experiments
