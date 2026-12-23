# experiment-definition Specification

## Purpose

Lets a researcher describe an LLM experiment as a reviewable YAML file and turns it into an immutable, hashed configuration and a list of runs.

## Requirements

### Requirement: Experiment file format
The system SHALL accept an experiment as a YAML document with required fields `name`, `models` (at least one) and `prompts` (at least one, each with a unique `id` and a `text`), and optional fields `description`, `system_prompt`, `parameters`, `model_overrides`, `repetitions` (1–20, default 1), `timeout_s` (1–3600, default 120) and `max_attempts` (1–5, default 2).

#### Scenario: Minimal valid experiment
- **WHEN** a user submits YAML with `name: smoke`, `models: [sim/small-8b]` and one prompt `{id: arithmetic, text: "What is 17 * 23?"}`
- **THEN** the experiment is accepted with `repetitions` 1, `timeout_s` 120 and `max_attempts` 2

#### Scenario: Duplicate prompt id
- **WHEN** a submitted experiment has two prompts with id `fact`
- **THEN** the submission is rejected with an error naming `prompts` and the duplicate id `fact`

### Requirement: Validation errors are reported before anything is stored
The system SHALL validate the whole experiment before storing it and SHALL report every validation error with the path of the offending field. A rejected submission SHALL leave no experiment or run in the database.

#### Scenario: Several invalid fields
- **WHEN** a submitted experiment has `repetitions: 0` and `parameters: {temperature: -1}`
- **THEN** the response lists one error for `repetitions` and one for `parameters.temperature`
- **AND** the number of stored experiments does not change

#### Scenario: Malformed YAML
- **WHEN** the submitted text is not valid YAML
- **THEN** the submission is rejected with an error that gives the line of the syntax problem

### Requirement: Supported inference parameters
The system SHALL accept the parameters `temperature` (0–2), `top_p` (0–1), `max_tokens` (1–8192), `num_ctx` (256–131072), `seed` (integer ≥ 0), `think` (true, false, `low`, `medium`, `high`) and `keep_alive` (duration such as `1m` or `0`). Any other parameter name SHALL be rejected.

#### Scenario: Unknown parameter
- **WHEN** a submitted experiment sets `parameters: {top_k: 20}`
- **THEN** the submission is rejected with an error naming `parameters.top_k`

### Requirement: Parameter sweeps
A parameter given as a list SHALL define a sweep axis. The system SHALL build the full grid of all sweep axes; a parameter given as a single value SHALL apply to every grid point.

#### Scenario: Two sweep axes
- **WHEN** an experiment sets `parameters: {temperature: [0, 0.7], top_p: [0.9, 1.0], max_tokens: 128}`
- **THEN** it has four parameter combinations, each with `max_tokens` 128

### Requirement: Per-model overrides
`model_overrides` SHALL map a model name from `models` to parameters that replace the experiment parameters for that model only. An override for a model not listed in `models` SHALL be rejected.

#### Scenario: Override applies to one model
- **WHEN** an experiment lists `gpt-oss:20b` and `mistral-small3.2`, sets `think: false` and overrides `gpt-oss:20b` with `think: low`
- **THEN** runs of `gpt-oss:20b` use `think: low` and runs of `mistral-small3.2` use `think: false`

#### Scenario: Override for an unlisted model
- **WHEN** `model_overrides` names `qwen3.5:2b` and `models` does not list it
- **THEN** the submission is rejected with an error naming `model_overrides.qwen3.5:2b`

### Requirement: Expected answers
The system SHALL accept an optional `expect` on a prompt with exactly one of `contains` (case-sensitive substring), `regex` (Python regular expression) or `exact` (whole answer after trimming whitespace). A regular expression that does not compile SHALL be rejected at submission.

#### Scenario: Invalid regular expression
- **WHEN** a prompt sets `expect: {regex: "(age"}`
- **THEN** the submission is rejected with an error naming that prompt's `expect.regex`

#### Scenario: Two checks on one prompt
- **WHEN** a prompt sets `expect: {contains: "391", exact: "391"}`
- **THEN** the submission is rejected because only one check is allowed

### Requirement: Expansion into runs
On submission the system SHALL create one run for each combination of model, prompt, parameter combination and repetition. Runs SHALL be ordered by model in the order listed, so that one model's runs are consecutive.

#### Scenario: Run count and order
- **WHEN** an experiment has 4 models, 6 prompts, one parameter combination and `repetitions: 3`
- **THEN** 72 runs are created
- **AND** the first 18 runs all use the first listed model

### Requirement: Limit on runs per experiment
The system SHALL reject an experiment that would expand into more than 500 runs and SHALL report the computed run count.

#### Scenario: Too many runs
- **WHEN** an experiment has 5 models, 10 prompts, 4 temperatures and `repetitions: 5`
- **THEN** the submission is rejected with a message that it would create 1000 runs and the limit is 500

### Requirement: Seeds per repetition
Every run SHALL have an explicit seed. The seed of a run SHALL be the experiment `seed` (default 0) plus the zero-based repetition index.

#### Scenario: Seeds across repetitions
- **WHEN** an experiment sets `seed: 42` and `repetitions: 3`
- **THEN** the runs of each model, prompt and parameter combination use seeds 42, 43 and 44

#### Scenario: Seed omitted
- **WHEN** an experiment does not set `seed`
- **THEN** its stored snapshot contains `seed: 0` and its first repetition uses seed 0

### Requirement: Configuration snapshot and hash
On submission the system SHALL store the normalized configuration (with defaults filled in) as an immutable snapshot and SHALL compute its hash as SHA-256 of the canonical JSON form. Formatting and key order of the YAML SHALL NOT change the hash.

#### Scenario: Same content, different formatting
- **WHEN** two YAML files define the same experiment with different key order, comments and indentation
- **THEN** both submissions get the same configuration hash

#### Scenario: Changed parameter
- **WHEN** a second submission differs from the first only by `temperature: 0.7` instead of `0`
- **THEN** the two configuration hashes differ

#### Scenario: File edited after submission
- **WHEN** the YAML file is edited after the experiment was submitted
- **THEN** the stored snapshot and its runs do not change
