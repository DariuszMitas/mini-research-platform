# AI workflow

This project was built by one developer working with an AI coding agent, Claude Code (model Claude Opus 5.5), and with [OpenSpec](https://github.com/Fission-AI/OpenSpec) 2.3.0 for specification-driven development. This document records how the work was split, which decisions came from the developer, what the agent found and corrected along the way, and how one requirement travels from a spec scenario to a test.

The brief is [mini-research-project-OpenSpec.md](mini-research-project-OpenSpec.md). The OpenSpec change with all planning artifacts is [openspec/changes/archive/2026-12-23-build-mini-research-platform/](openspec/changes/archive/2026-12-23-build-mini-research-platform/).

## Tools

| Tool | Use |
|---|---|
| Claude Code, Claude Opus 5.5 | Planning, OpenSpec artifacts, code, tests, documentation, measurements |
| OpenSpec 2.3.0, schema `spec-driven` | Proposal, capability specs with scenarios, design, task list; `openspec validate --strict` after every change to an artifact |
| uv 0.14 | Environment and lock file; Python 3.14 locally, 3.12 in the Docker image |
| pytest, ruff, mypy (strict) | Run after every task |
| Headless Chromium (Playwright) | Screenshots of the dashboard in light and dark mode; run from a scratch directory, not a project dependency |

## Flow and gates

The brief asks to start in planning mode, ask for clarification where a decision needs the developer, present the specification for review and wait for approval before implementation. The work followed four stages, each ending at a gate the developer controlled.

| Stage | What happened | Gate |
|---|---|---|
| 1. Planning | The agent read the brief and the job posting, listed the ambiguities and asked four questions (interface, what "compare results" means, which models, packaging). It wrote a plan with architecture, stack, experiments and tests. The developer rejected the plan three times with questions and one addition (below), then approved it. | Plan approval |
| 2. Propose | `openspec init`, project context and rules in [openspec/config.yaml](openspec/config.yaml), then the change `build-mini-research-platform`: [proposal](openspec/changes/archive/2026-12-23-build-mini-research-platform/proposal.md), nine capability specs, [design](openspec/changes/archive/2026-12-23-build-mini-research-platform/design.md) and [tasks](openspec/changes/archive/2026-12-23-build-mini-research-platform/tasks.md). Every task ends with how it is verified. | Review of the artifacts, then "apply" |
| 3. Apply | Tasks in order. A task was ticked only after its verification passed. When a decision changed during implementation, the spec or design was edited and validated first, then the code. | None inside the stage; stop after the real measurement and the documents for a review of the demo |
| 4. Archive | On 2026-12-23 the nine delta specs became the main specs in [openspec/specs/](openspec/specs/), and the change moved to [openspec/changes/archive/2026-12-23-build-mini-research-platform/](openspec/changes/archive/2026-12-23-build-mini-research-platform/). | Only on the developer's instruction; the same holds for every commit and push |

## Who did what

| The developer | The agent |
|---|---|
| Wrote the brief and set the budget (3 to 4 days) | Proposed the architecture, stack, test strategy and the demo and real-mode experiments |
| Chose the interface, the meaning of "compare", the models and the packaging | Wrote the OpenSpec artifacts, the code, the tests and the documents |
| Added the second Qwen4 quantization to the comparison | Turned that addition into a research question and the paired experiment |
| Questioned the purpose of the demo mode and decided to keep it | Explained what the demo is for (visitors without a GPU, CI) without changing the artifacts |
| Set the rules for the shared GPU server | Ran the real-mode measurements under those rules |
| Approves the plan, implementation, archive and every commit | Stops at each gate and reports what is not done or not verified |

## Decisions made by the developer

- Interface: a CLI, a REST API and a light server-rendered dashboard.
- "Compare results" means performance plus optional expected-answer checks per prompt (`contains`, `regex`, `exact`). No LLM-as-judge.
- Real-mode models: `mistral-small3.2`, `gpt-oss:20b` and `hf.co/KarLexAI/Qwen4-35B-A3B-GGUF:IQ1_M`. On review of the plan the developer added `qwen4:35b-a3b-q4_K_M`: the server holds two quantizations of the same model, a compressed one that fits in GPU memory and a larger one that does not, and comparing them is worth it. The agent framed this as "heavy compression or partial CPU offload: which costs more?" and put both models in one experiment ([examples/real/model-comparison.yaml](examples/real/model-comparison.yaml)).
- Packaging: uv with a committed `uv.lock`; `pip install -e .` still works.
- Demo mode: after the artifacts were written, the developer asked what the deterministic demo is for and whether it could be dropped or decoupled. The agent answered that visitors of the public repository usually have no GPU and that CI needs it. The developer kept the demo as the brief describes.
- The Ollama server on the development machine is shared with other agents. Standing rules: one request at a time; never pull, delete or reconfigure models or the server; set `think`, `temperature`, `num_ctx` and `keep_alive` only per request. Before each real measurement: no foreign model in `/api/ps`, at least 16 GB of available RAM; afterwards: the 37 GB model must be unloaded.

## Corrections and findings

Each entry says what was found, how it was found and what changed. Entries marked "spec first" changed a spec or the design before the code.

### Planning and proposal

- The demo timeout case uses `sim/stalled-8b`, a model that never answers, instead of a slow model with a short `timeout_s`. The outcome then does not depend on tuning a timeout against simulated load times.
- The hint for a missing model lists the simulated catalogue in demo mode instead of suggesting `ollama pull`.
- Recorded Ollama responses for the tests ([tests/fixtures/ollama/](tests/fixtures/ollama/)) came from one short request to `mistral-small3.2`, with the model unloaded afterwards.

### Implementation

- A lifecycle test failed about once in five runs. The `experiment.submitted` event could get a later timestamp than the `run.queued` events written after it. All submission events now share one timestamp.
- Warm runs shorter than the 0.5 s sampling interval had no resource summary. The sampler now takes a last sample when a run ends (spec first, design decision 4).
- The simulator keeps the last loaded model, as Ollama does. A wall-clock retry backoff in demo mode would let the worker take another run first, so the run order would depend on `MRP_DEMO_SPEED`. Demo retries skip the backoff (spec first).
- The simulated GPU memory peak of the offloaded model exceeded 24 GB. Placement now reserves the KV cache.
- The first demo comparison showed the small simulated model beating the medium one, because accuracy was random. The simulator now compares model skill with prompt difficulty (spec first, design decision 7).
- Mutation checks. Making the queue claim non-atomic (a `SELECT`, then an `UPDATE` in another transaction) made the two-worker test fail: all 50 runs executed twice. Keeping timestamps in the stable export made the demo reproducibility test fail. Both files were restored and checked by hash.

### Dashboard

- Screenshots showed what the HTML tests could not: clipped model names in the bar charts, a summary table wider than the page and a header split over two lines.
- Comparing experiments with different model lists reported models used by only one of them as environment drift. The reproducibility spec now compares digests only for models used by both executions; a model that is no longer installed still counts (spec first).
- The experiment page of a running experiment had no resource data until a run finished. The worker now stores the baseline before the request and new samples every 2 s.

### Real-mode measurement

- R1 flagged 68 of 72 runs with "GPU busy" on a GPU that was idle apart from the measurement. NVML reports utilisation averaged over up to the last second, so the baseline sample taken right after a run saw that run. The resource-monitoring spec gained the scenario "Back-to-back runs", the design names the rejected alternative (per-process utilisation, which cannot separate other agents' requests in the same Ollama runner), and a real-mode worker now waits until 1 s has passed since its previous run before the baseline. R2, the rerun of R1, ran with the fix: no run was flagged, and all 72 answers matched R1's.
- Host RAM is measured as total minus available memory. Ollama maps model files into memory, so the offloaded part of `qwen4:35b-a3b-q4_K_M` sits in the page cache and does not appear in that number. The README reports the share outside GPU memory from `/api/ps` as the measure of offload.
- [design.md](openspec/changes/archive/2026-12-23-build-mini-research-platform/design.md) still described a `seq` column and a queue ordered by it, which the code never had. The design now matches the code.
- At the default `MRP_DEMO_SPEED` of 0.1 the demo finished in 18 s, too fast to watch. The default is 0.5 (about 90 s).

### Final verification

The last task reviews the code against every spec scenario. A separate agent, given only the specs, code and tests, traced each of the 109 scenarios to its tests. It found every scenario implemented, 18 only partly tested, and eight places where the code and the spec text differed. Each was checked in the code before anything changed:

- A real bug: a run whose attempt failed with a transient error, or whose worker was lost, after its experiment's cancellation was requested went back to the queue. The cancellation spec gained two scenarios; a retry now checks the cancel flag in the same transaction that would queue the run again. The new tests failed with the fix removed.
- A bug found while looking at the worker list: claiming a run renewed the run's heartbeat but not the worker's own row. With runs shorter than 2.5 s, as in R1, the worker's heartbeat stood still; after 30 s recovery would delete the row of a busy worker, and after 60 s the dashboard would show it offline. A test with 20 short runs measured 38.8 s before the fix. Claiming now writes both.
- Behaviour the spec asked for but the dashboard did not show: the worker list with current run and heartbeat age was only in `/healthz`. The experiment list page now shows it.
- Heartbeats were renewed only after 5 s had passed, so the gap could reach about 6 s against the spec's 5 s. They are now renewed at half the interval.
- Four places where the code was right and the spec text was out of date: the default demo speed (0.5, not 0.1), the exact warning text, run matching in comparisons without the seed, and the queue order while a real-mode retry waits. The specs were corrected.
- Tests were added for the partly covered scenarios, among them four real-mode failures run through the whole worker against a mock Ollama: timeout, missing model with no download request, out of memory without retry, and a machine without NVML.
- Running every README command as written found that `mrp ls` printed "1 experiments" (fixed for all counts) and that `docker compose up -d` would reuse a stale image (the README now says `--build`). The test suite also passes on Python 3.11, the oldest version the README claims.

## One requirement, end to end

The requirement "Exclusive claim of runs" shows how a scenario becomes a design decision, code and a test that is known to fail when the code is wrong.

1. Spec, [experiment-execution](openspec/specs/experiment-execution/spec.md):

   > A queued run SHALL be claimed by at most one worker, also when several workers poll the same database at the same time.
   >
   > WHEN two workers process the same queue of 50 demo runs at the same time, THEN each run is executed exactly once, AND every run has exactly one `running` event for each attempt.

2. Design, decisions 1 and 2 in [design.md](openspec/changes/archive/2026-12-23-build-mini-research-platform/design.md): SQLite is both the store and the queue, and a run is claimed by one `UPDATE ... RETURNING` inside `BEGIN IMMEDIATE`. Decision 2 rejects an ORM because it would hide this query.

3. Code: `Repository.claim_run` in [src/mrp/repository.py](src/mrp/repository.py) runs that statement and writes the `run.running` event in the same transaction.

4. Test: `test_two_workers_execute_each_run_exactly_once` in [tests/integration/test_worker.py](tests/integration/test_worker.py) runs two demo workers in threads on a queue of 50 runs. It counts the backend calls per run and the `running` events per attempt.

5. Task 4.3 in [tasks.md](openspec/changes/archive/2026-12-23-build-mini-research-platform/tasks.md) required a mutation check: with the claim split into two transactions the test failed with every run executed twice; with the original code restored it passed.

## How the agent's work was checked

- After every task: `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy` and `openspec validate build-mini-research-platform --strict`.
- Tests written against spec scenarios with concrete values: model names, statuses, error types.
- Mutation checks for the queue claim and the demo reproducibility test.
- Dashboard pages checked as screenshots in light and dark mode, including a running experiment refreshing itself.
- The demo run twice from empty databases; the exports without identifiers and timestamps are byte-identical ([scripts/check-demo-reproducibility.sh](scripts/check-demo-reproducibility.sh)).
- The Docker image built, the test suite run inside it on Python 3.12, and the demo container checked through `/healthz`.
- Real-mode measurements on the RTX 4090 with the checks listed above before and after each experiment.

## What the agent did not do

- It did not pull, delete or reconfigure models or the Ollama server, and it sent one request at a time.
- It did not commit, push or archive without an instruction.
- The job posting and `INTERVIEW.md` (the interview notes the brief asks for) are kept out of the public repository; `data/`, `.claude/` and `.agents/` are excluded by `.gitignore`.
- Commits name only the developer as author.
