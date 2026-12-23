# results-and-history Specification

## Purpose

Keeps the answer, checks and performance metrics of every run, and lets users browse, filter and export the history of all experiments.

## Requirements

### Requirement: Stored run result
For every finished run the system SHALL store the model, prompt id and text, parameters, seed, attempt number, start and end time, the answer text and, when present, the reasoning text.

#### Scenario: Completed run
- **WHEN** a run on `mistral-small3.2` with prompt `fact` succeeds
- **THEN** the run page shows the answer, the prompt, the parameters, the seed, the attempt number and the duration

### Requirement: Performance metrics
For every succeeded run the system SHALL store total duration, time to first token (first token of any kind, measured by the platform), model load time, prompt tokens, generated tokens, generation tokens per second and prompt tokens per second.

#### Scenario: Metrics from a real run
- **WHEN** Ollama reports 128 generated tokens over an evaluation time of 2.0 seconds
- **THEN** the run stores 64.0 generation tokens per second

### Requirement: Cold-start flag
A run SHALL be marked as a cold start when the reported model load time is 1 second or more.

#### Scenario: First run of a large model
- **WHEN** the first run on `qwen4:35b-a3b-q4_K_M` reports a load time of 48 seconds
- **THEN** the run is marked as a cold start and the next run of that model, with a load time below 1 second, is not

### Requirement: Expected-answer check
For a succeeded run whose prompt has an `expect`, the system SHALL store `pass` or `fail` from applying the check to the answer text; otherwise it SHALL store no check result.

#### Scenario: Contains check passes
- **WHEN** the prompt `arithmetic` expects `contains: "391"` and the answer is `17 * 23 = 391`
- **THEN** the run's check result is `pass`

#### Scenario: Regex check fails
- **WHEN** the prompt `fact` expects `regex: "(?i)\\bcanberra\\b"` and the answer is `Sydney`
- **THEN** the run's check result is `fail`

#### Scenario: Prompt without a check
- **WHEN** the prompt `summary` has no `expect`
- **THEN** the run has no check result and is left out of pass rates

### Requirement: Experiment history
The system SHALL list all experiments, newest first, with name, mode, status, run counts per status, submission time, duration and short configuration hash, and SHALL filter the list by status and by text in the name.

#### Scenario: Filter by status
- **WHEN** a user filters the experiment list by `partially_failed`
- **THEN** only experiments with that status are listed

#### Scenario: CLI listing
- **WHEN** a user runs `mrp ls --status failed`
- **THEN** the command prints the failed experiments with id, name, status and run counts

### Requirement: Experiment and run detail
The experiment page SHALL show the stored configuration snapshot, the environment fingerprint, the runs with status, check result and main metrics, and the event timeline. The run page SHALL show all stored data of the run, its resource samples and its events.

#### Scenario: Open an experiment
- **WHEN** a user opens a finished experiment with 72 runs
- **THEN** the page shows the configuration as YAML, the fingerprint, 72 run rows and the timeline

### Requirement: Export
The system SHALL export the runs of an experiment as CSV and as JSON, with one record per run containing mode, experiment id, configuration hash, model, prompt id, parameters, seed, repetition, status, error type, check result, all performance metrics and the resource summary.

#### Scenario: CSV export through the CLI
- **WHEN** a user runs `mrp export <id> --format csv`
- **THEN** a CSV file with a header row and one row per run is written

#### Scenario: JSON export through the API
- **WHEN** a client requests `GET /api/experiments/<id>/runs?format=json`
- **THEN** the response is a JSON array with one object per run

### Requirement: Persistence across restarts
Experiments, runs, samples and events SHALL survive restarts of the server and of the worker.

#### Scenario: Server restart
- **WHEN** the server and worker are stopped and started again
- **THEN** all previously finished experiments are listed with unchanged results
