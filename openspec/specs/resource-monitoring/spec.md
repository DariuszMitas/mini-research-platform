# resource-monitoring Specification

## Purpose

Records GPU, CPU and memory use during every run, so that performance numbers come with the hardware state that produced them and resource problems can be seen while an experiment runs.

## Requirements

### Requirement: Sampling during runs
While a run is executing, the system SHALL record a sample every 0.5 seconds (configurable with `MRP_SAMPLE_INTERVAL`) with the time since the run started, GPU utilisation (%), GPU memory used (MB), host CPU utilisation (%) and host RAM used (MB). Samples SHALL be stored with the run.

#### Scenario: Samples of a run
- **WHEN** a real-mode run takes 4 seconds with the default interval
- **THEN** the run has at least 7 samples with increasing time offsets

### Requirement: Device-level GPU metrics
GPU values SHALL describe the whole GPU device, not a single process. The run page SHALL state that GPU values include all processes on the device.

#### Scenario: Note on the run page
- **WHEN** a user opens a real-mode run page
- **THEN** the resource chart is labelled as device-level GPU usage

### Requirement: Operation without a GPU
When GPU metrics cannot be read, the system SHALL still execute the run, SHALL record CPU and RAM samples, and SHALL mark the run as having no GPU metrics.

#### Scenario: Real mode on a machine without NVML
- **WHEN** a real-mode run executes and NVML cannot be initialised
- **THEN** the run completes, its samples have empty GPU values and the run page shows `GPU metrics unavailable`

### Requirement: Per-run resource summary
For each finished run the system SHALL store the peak GPU memory, mean GPU utilisation, peak host RAM and mean CPU utilisation computed from its samples.

#### Scenario: Summary values
- **WHEN** a run has samples with GPU memory 9000, 15800 and 15600 MB
- **THEN** its peak GPU memory is 15800 MB

### Requirement: Baseline and busy-GPU warning
Before each run the system SHALL record a baseline sample. In real mode the baseline SHALL be taken no earlier than 1 s after the worker's previous run ended, so that the device's averaged utilisation does not count the worker's own previous run. When the baseline GPU utilisation is 10% or more, or the inference server reports a loaded model that the experiment does not use, the run SHALL carry a warning that its measurements may include other workloads.

#### Scenario: Another model loaded on the shared server
- **WHEN** a real-mode run on `mistral-small3.2` starts while Ollama reports `qwen3.5:27b` as loaded
- **THEN** the run carries the warning `Measurements may include other workloads: other models were loaded: qwen3.5:27b.`

#### Scenario: Idle GPU
- **WHEN** the baseline shows 0% GPU utilisation and no loaded model outside the experiment
- **THEN** the run carries no busy-GPU warning

#### Scenario: Back-to-back runs
- **WHEN** a real-mode run starts right after the same worker's previous run, the device reports utilisation averaged over up to the last second, and nothing else uses the GPU
- **THEN** the baseline is taken at least 1 s after the previous run ended and the run carries no busy-GPU warning

### Requirement: Model placement
After each real-mode run the system SHALL record the model's total size and the part held in GPU memory as reported by the inference server, and the share outside GPU memory. Demo mode SHALL record the simulated values.

#### Scenario: Model larger than GPU memory
- **WHEN** a run on `qwen4:35b-a3b-q4_K_M` (about 37 GB) finishes on a 24 GB GPU
- **THEN** the run records a share outside GPU memory above zero

#### Scenario: Model that fits
- **WHEN** a run on `hf.co/KarLexAI/Qwen4-35B-A3B-GGUF:IQ1_M` finishes with the whole model in GPU memory
- **THEN** the run records a share outside GPU memory of 0

### Requirement: Live resource view
While an experiment is running, its page SHALL show GPU utilisation and GPU memory over time, refreshed at least every 2 seconds, and the dashboard header SHALL show the current GPU utilisation and memory.

#### Scenario: Watching a running experiment
- **WHEN** a user keeps the page of a running experiment open for 10 seconds
- **THEN** the chart gains new points without reloading the page
