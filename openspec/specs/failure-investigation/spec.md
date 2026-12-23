# failure-investigation Specification

## Purpose

Turns execution failures into classified, explained records with the context needed to find their cause, and shows where failures cluster across models and experiments.

## Requirements

### Requirement: Error types
Every failed attempt SHALL be classified as exactly one of `backend_unavailable`, `timeout`, `worker_lost` (transient) or `model_not_found`, `invalid_request`, `out_of_memory`, `internal_error` (permanent).

#### Scenario: Unexpected exception
- **WHEN** a run fails with an exception that matches no other rule
- **THEN** it is classified as `internal_error`

### Requirement: Classification of inference server errors
In real mode the system SHALL classify a refused or dropped connection as `backend_unavailable`, a reply that the model does not exist as `model_not_found`, any other rejected request as `invalid_request`, and an error message reporting insufficient GPU or system memory as `out_of_memory`.

#### Scenario: Ollama not running
- **WHEN** a real-mode run starts and nothing listens at `MRP_OLLAMA_URL`
- **THEN** the attempt is classified as `backend_unavailable`

#### Scenario: Not enough memory to load a model
- **WHEN** Ollama answers a run on `qwen4:35b-a3b-q4_K_M` with an error saying the model requires more system memory than is available
- **THEN** the run fails with `out_of_memory` after attempt 1

### Requirement: Failure record
For a failed run the system SHALL store the error type, the error message, a hint for the error type, the attempt number and, for `internal_error`, the stack trace. The error of every earlier attempt SHALL remain in the run's events.

#### Scenario: Error of a retried attempt
- **WHEN** a run fails with `timeout` on attempt 1 and with `timeout` again on attempt 2
- **THEN** the run stores error type `timeout` with attempt 2 and its events contain the attempt 1 error

### Requirement: Hints
Each error type SHALL have a hint that names a next step, including at least: for `model_not_found` the command `ollama pull <model>` in real mode and the list of simulated models in demo mode; for `backend_unavailable` checking the server with `mrp doctor`; for `out_of_memory` a smaller quantization, a lower `num_ctx` or freeing GPU and host memory; for `timeout` a higher `timeout_s` or a lower `max_tokens`.

#### Scenario: Hint for a missing model in real mode
- **WHEN** a real-mode run fails with `model_not_found` for `llama3.3:70b`
- **THEN** its hint reads `Model llama3.3:70b is not available. Install it with: ollama pull llama3.3:70b`

#### Scenario: Hint for a missing model in demo mode
- **WHEN** a demo run fails with `model_not_found` for `sim/missing`
- **THEN** its hint names `sim/missing` and lists the available simulated models

### Requirement: Failed run page
The page of a failed run SHALL show the error type, message, hint and stack trace first, followed by the events and the resource samples recorded up to the failure.

#### Scenario: Investigating an out-of-memory failure
- **WHEN** a user opens a run that failed with `out_of_memory`
- **THEN** the page shows the error and its hint at the top and the memory chart up to the moment of failure

### Requirement: Failures overview
The system SHALL list failed runs across all experiments grouped by error type and model, with count, first and last occurrence and a link to the latest run, through the dashboard and `GET /api/failures`.

#### Scenario: Failures after the demo
- **WHEN** a user opens the failures page after `mrp demo`
- **THEN** it lists groups for `out_of_memory` with `sim/huge-120b`, `model_not_found` with `sim/missing` and `timeout` with `sim/stalled-8b`
- **AND** it lists no group for `sim/flaky-8b`, whose runs succeeded on retry

### Requirement: Failures in the CLI
`mrp show <experiment-id>` SHALL list the failed runs of the experiment with model, prompt id, error type and hint.

#### Scenario: CLI view of a failed run
- **WHEN** a user runs `mrp show <id>` for the demo experiment `failure-investigation`
- **THEN** the output lists each failed run with its error type and hint
