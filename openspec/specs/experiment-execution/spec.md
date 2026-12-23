# experiment-execution Specification

## Purpose

Executes submitted experiments as a queue of runs with a tracked lifecycle, so that many runs from many experiments can be managed, retried, cancelled and recovered on a single GPU machine.

## Requirements

### Requirement: Submission
The system SHALL accept an experiment through the CLI (`mrp submit <file>`) and the REST API, and SHALL return the new experiment id. A new experiment and all its runs SHALL start in status `queued`.

#### Scenario: Submit from the CLI
- **WHEN** a user runs `mrp submit examples/demo/model-comparison.yaml`
- **THEN** the command prints the new experiment id and the number of runs
- **AND** the experiment and all its runs have status `queued`

#### Scenario: Submit through the API
- **WHEN** a client posts a valid experiment to `POST /api/experiments`
- **THEN** the response has status 201 and contains the experiment id

### Requirement: Run lifecycle
A run SHALL have one of the statuses `queued`, `running`, `succeeded`, `failed` or `cancelled`. The allowed transitions SHALL be `queued → running`, `queued → cancelled`, `running → succeeded`, `running → failed`, `running → cancelled` and `running → queued` (retry). Any other transition SHALL be refused.

#### Scenario: Finished run cannot restart
- **WHEN** the system attempts to move a `succeeded` run to `running`
- **THEN** the transition is refused and the run stays `succeeded`

### Requirement: Experiment status
The status of an experiment SHALL be derived from its runs: `queued` when all runs are queued; `running` while any run is running or runs are both finished and queued; `succeeded` when all runs succeeded; `partially_failed` when all runs finished with at least one success and one failure; `failed` when all runs finished and none succeeded; `cancelled` after a cancellation once no run is queued or running.

#### Scenario: Mixed outcome
- **WHEN** an experiment has 18 runs and they finish with 17 `succeeded` and 1 `failed`
- **THEN** the experiment status is `partially_failed`

#### Scenario: All runs failed
- **WHEN** every run of an experiment ends `failed`
- **THEN** the experiment status is `failed`

### Requirement: Lifecycle events
The system SHALL record an event with a UTC timestamp for every status change of an experiment or run, and for every retry, with the reason when there is one. Events SHALL be listed in time order on the experiment and run pages.

#### Scenario: Retried run timeline
- **WHEN** a run fails once with `backend_unavailable` and succeeds on its second attempt
- **THEN** its events show, in order: queued, running (attempt 1), retry scheduled with reason `backend_unavailable`, running (attempt 2), succeeded

### Requirement: Queue order
A worker SHALL take the oldest queued run that may start, ordering first by experiment submission time and then by run order within the experiment. In real mode a run returned to the queue for a retry may start only after 5 s × its attempt number, and later runs are taken in the meantime; in demo mode it may start at once.

#### Scenario: Two experiments in the queue
- **WHEN** experiment A with 18 runs is submitted before experiment B with 6 runs and one worker is running
- **THEN** all runs of A start before the first run of B

### Requirement: One run at a time per worker
A worker SHALL execute one run at a time by default. The concurrency SHALL be configurable with `mrp worker --concurrency N`.

#### Scenario: Default concurrency
- **WHEN** one worker processes an experiment with 6 runs
- **THEN** at no moment are two of its runs in status `running`

### Requirement: Exclusive claim of runs
A queued run SHALL be claimed by at most one worker, also when several workers poll the same database at the same time.

#### Scenario: Two workers, one queue
- **WHEN** two workers process the same queue of 50 demo runs at the same time
- **THEN** each run is executed exactly once
- **AND** every run has exactly one `running` event for each attempt

### Requirement: Retry of transient errors
When a run fails with a transient error (`backend_unavailable`, `timeout` or `worker_lost`) and its attempt number is below `max_attempts`, the system SHALL return it to `queued` with the next attempt number. Otherwise the run SHALL end `failed`.

#### Scenario: Transient error, retry succeeds
- **WHEN** the first attempt of a run on `sim/flaky-8b` fails with `backend_unavailable` and `max_attempts` is 2
- **THEN** the run is queued again as attempt 2 and ends `succeeded`

#### Scenario: Transient error, attempts exhausted
- **WHEN** both attempts of a run with `max_attempts: 2` end with `timeout`
- **THEN** the run ends `failed` with error type `timeout` and attempt 2

### Requirement: No retry of permanent errors
When a run fails with a permanent error (`model_not_found`, `invalid_request`, `out_of_memory` or `internal_error`), the system SHALL end it `failed` without another attempt.

#### Scenario: Missing model
- **WHEN** a run uses model `sim/missing`
- **THEN** the run ends `failed` with error type `model_not_found` after attempt 1

### Requirement: Run timeout
The system SHALL stop a run that has been running longer than the experiment `timeout_s` and SHALL record the error type `timeout`.

#### Scenario: Run exceeds its timeout
- **WHEN** a real-mode run is still generating after `timeout_s: 120`
- **THEN** the platform stops the request after 120 seconds and records error type `timeout`

#### Scenario: Demo run on a stalled model
- **WHEN** a demo run on `sim/stalled-8b` has `timeout_s: 10`
- **THEN** the attempt ends with `timeout` after 10 seconds of simulated time

### Requirement: Cancellation
A user SHALL be able to cancel a queued or running experiment through the CLI, the API and the dashboard. Its queued runs SHALL become `cancelled` at once and its running run SHALL be stopped and become `cancelled` within 5 seconds. A run of an experiment whose cancellation was requested SHALL NOT return to the queue for a retry; it SHALL become `cancelled`. Cancelling an experiment that has finished SHALL be refused.

#### Scenario: Cancel a running experiment
- **WHEN** a user runs `mrp cancel <id>` while one run is running and 10 are queued
- **THEN** the 10 queued runs become `cancelled` at once
- **AND** the running run becomes `cancelled` within 5 seconds

#### Scenario: Attempt fails after the cancellation
- **WHEN** the running run of an experiment fails with `backend_unavailable` on attempt 1 of 2 after the experiment's cancellation was requested
- **THEN** the run becomes `cancelled` and does not return to the queue
- **AND** the experiment ends `cancelled`

#### Scenario: Lost worker of a cancelled experiment
- **WHEN** the worker of the running run stops sending heartbeats after the experiment's cancellation was requested
- **THEN** after 30 seconds the run becomes `cancelled`, not `queued`
- **AND** the experiment status becomes `cancelled`

#### Scenario: Cancel a finished experiment
- **WHEN** a client calls `POST /api/experiments/<id>/cancel` for a `succeeded` experiment
- **THEN** the response has status 409 and the experiment does not change

### Requirement: Recovery of runs from a lost worker
A worker SHALL renew a heartbeat for its running run at least every 5 seconds. A run in status `running` whose heartbeat is older than 30 seconds SHALL be treated as lost with error type `worker_lost`, which is transient.

#### Scenario: Worker killed during a run
- **WHEN** a worker process is killed while a run with `max_attempts: 2` is on attempt 1 and a new worker starts 31 seconds later
- **THEN** the new worker returns the run to `queued` as attempt 2 with an event naming `worker_lost`
- **AND** the run is then executed by the new worker

### Requirement: Queue and worker overview
The system SHALL show the number of queued and running runs across all experiments, and for each worker its id, current run and time since its last heartbeat, on the dashboard and through `/healthz`.

#### Scenario: Worker stopped
- **WHEN** no worker has sent a heartbeat for 60 seconds
- **THEN** the dashboard header shows the worker as offline and the number of queued runs

#### Scenario: Worker executing a run
- **WHEN** a worker is executing run 17
- **THEN** the experiment list page shows the worker's id, run 17 and the seconds since its last heartbeat
