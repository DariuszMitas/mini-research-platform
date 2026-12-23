# experiment-comparison Specification

## Purpose

Shows how models, parameter values and whole experiments differ in correctness, speed and resource use, so that a researcher can answer questions such as "does the 37 GB quantization justify being offloaded to the CPU".

## Requirements

### Requirement: Per-model summary
The experiment page SHALL show one row per model, or per model and parameter combination when the experiment sweeps parameters, with run count, succeeded runs, pass rate, median time to first token, median duration, median generation tokens per second, median cold load time, peak GPU memory, peak RAM, mean CPU, share outside GPU memory, quantization and runner.

#### Scenario: Four models
- **WHEN** a user opens a finished experiment with 4 models and one parameter combination
- **THEN** the summary has 4 rows, one per model

#### Scenario: Temperature sweep
- **WHEN** a user opens a finished experiment with one model and `temperature: [0, 0.7, 1.2]`
- **THEN** the summary has 3 rows, one per temperature

### Requirement: Pass rate
The pass rate SHALL be the number of `pass` results divided by the number of runs with a check result. Runs without a check and failed runs SHALL be shown in counts but left out of the pass rate.

#### Scenario: Pass rate with an unchecked prompt
- **WHEN** a model has 18 runs, 15 with a check result of which 12 are `pass`, and 3 runs of the unchecked prompt `summary`
- **THEN** its pass rate is 80%

### Requirement: Cold starts kept out of latency medians
Median time to first token and median duration SHALL be computed from runs that are not cold starts. Cold load time SHALL be shown separately as the median over cold-start runs.

#### Scenario: One cold start among three runs
- **WHEN** a model has 3 runs with durations 50 s (cold start), 4 s and 5 s
- **THEN** its median duration is 4.5 s and its median cold load time is taken from the 50 s run

### Requirement: Prompt by model matrix
The experiment page SHALL show a matrix with one row per prompt and one column per model, where each cell gives the number of passed checks over checked runs (for example `3/3`) and the start of the first answer, and links to the runs.

#### Scenario: Matrix cell
- **WHEN** a model passed the `time-reasoning` check in 2 of 3 repetitions
- **THEN** the cell for `time-reasoning` and that model shows `2/3` and links to the three runs

### Requirement: Summary charts
The experiment page SHALL show a bar chart of median generation tokens per second and a bar chart of pass rate per summary row, and a chart of GPU memory and host RAM over time for the runs of a selected model.

#### Scenario: Memory of the offloaded model
- **WHEN** a user selects `qwen4:35b-a3b-q4_K_M` on a finished real experiment
- **THEN** the memory chart shows GPU memory and host RAM over the runs of that model

### Requirement: Comparison of experiments
The system SHALL compare 2 to 4 experiments through the dashboard, `mrp compare <id> <id> ...` and `GET /api/compare?ids=...`. Runs SHALL be matched by model, prompt id, parameters other than the seed, and repetition, so that experiments with different base seeds can be compared; the per-model summaries SHALL be shown side by side with differences. Fewer than 2 or more than 4 experiments SHALL be refused.

#### Scenario: Compare two experiments
- **WHEN** a user compares two experiments that both ran `mistral-small3.2` on the same prompts
- **THEN** the page shows both summary rows for `mistral-small3.2` side by side with the difference in pass rate and tokens per second

#### Scenario: Too many experiments
- **WHEN** a client calls `GET /api/compare` with 5 experiment ids
- **THEN** the response has status 422

### Requirement: Configuration differences
When compared experiments have different configuration hashes, the comparison SHALL list each configuration field that differs with its values per experiment.

#### Scenario: Different temperature
- **WHEN** two compared experiments differ only in `temperature` (0 and 0.7)
- **THEN** the comparison lists `parameters.temperature: 0 → 0.7` and no other field

### Requirement: Output agreement between experiments
For matched runs that both succeeded, the comparison SHALL show the share with identical answer text, per model and overall.

#### Scenario: Rerun of a demo experiment
- **WHEN** a user compares demo experiment D1 with its rerun D4
- **THEN** the identical-answer share is 100% for every model
