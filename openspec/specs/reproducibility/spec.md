# reproducibility Specification

## Purpose

Lets a researcher repeat an experiment with exactly the same configuration and see whether the results and the environment changed between the two executions.

## Requirements

### Requirement: Rerun from the stored snapshot
A user SHALL be able to rerun any experiment through `mrp rerun <id>`, `POST /api/experiments/<id>/rerun` and a dashboard button. The rerun SHALL be a new experiment built from the stored snapshot, not from the original file, with the same configuration hash.

#### Scenario: Rerun after the file changed
- **WHEN** a user edits `examples/demo/model-comparison.yaml` after submitting experiment D1 and then runs `mrp rerun <D1 id>`
- **THEN** the new experiment has the configuration hash of D1 and the runs of D1's snapshot

### Requirement: Identical run plan
A rerun SHALL contain the same runs as the original: same models, prompts, parameters, seeds, repetitions and order.

#### Scenario: Seeds of a rerun
- **WHEN** experiment R1 has a run of `gpt-oss:20b` on prompt `arithmetic` with seed 43
- **THEN** its rerun has a run of `gpt-oss:20b` on prompt `arithmetic` with seed 43 at the same position

### Requirement: Rerun lineage
A rerun SHALL record the experiment it repeats. The experiment page SHALL link to the original and to all its reruns.

#### Scenario: Lineage links
- **WHEN** experiment D4 is a rerun of D1
- **THEN** the page of D4 shows `rerun of D1` and the page of D1 lists D4 among its reruns

### Requirement: Environment fingerprint
When an experiment starts executing, the system SHALL record its environment: platform version and source revision when known, Python version, operating system, mode, inference server URL and version, and for each model its digest, size, parameter count and quantization as reported by the server; GPU name, driver version, GPU memory and host RAM. Demo mode SHALL record the simulator version and simulated hardware.

#### Scenario: Real-mode fingerprint
- **WHEN** a real experiment with 4 models starts
- **THEN** its fingerprint contains the Ollama version, 4 model digests, the GPU name `NVIDIA GeForce RTX 4090` and the driver version

### Requirement: Reported model metadata over tag names
The fingerprint SHALL store the quantization and size reported by the inference server, together with the model tag as written in the experiment, and SHALL NOT derive them from the tag.

#### Scenario: Tag and reported quantization differ
- **WHEN** the model `hf.co/KarLexAI/Qwen4-35B-A3B-GGUF:IQ1_M` is reported by Ollama with quantization `IQ2_M`
- **THEN** the fingerprint records the tag `...:IQ1_M` and the quantization `IQ2_M`

### Requirement: Environment drift warning
When the fingerprint of a rerun differs from that of the original in a model digest, the inference server version, the GPU or the driver version, the rerun page and any comparison of the two SHALL list each differing field with both values. Digests SHALL be compared only for models used by both executions; a model that is no longer installed counts as a changed digest.

#### Scenario: Model updated between runs
- **WHEN** the digest of `mistral-small3.2` differs between R1 and its rerun R2
- **THEN** the R2 page shows a drift warning listing the old and new digest of `mistral-small3.2`

#### Scenario: Unchanged environment
- **WHEN** a rerun has the same model digests, server version, GPU and driver as its original
- **THEN** no drift warning is shown

### Requirement: Reproducibility summary of a rerun
The page of a finished rerun SHALL show, against its original, the share of matched runs with identical answers, the change in median generation tokens per second per model and the change in pass rate per model.

#### Scenario: Real rerun with partly different answers
- **WHEN** 70 of 72 matched runs of R2 have the same answer as in R1
- **THEN** the R2 page shows an identical-answer share of 97.2% and lists the 2 differing runs
