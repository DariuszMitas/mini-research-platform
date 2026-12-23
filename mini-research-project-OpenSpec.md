# Mini Research Platform

## Project context

I want to build a small but professionally designed software engineering
demonstrator for my public GitHub portfolio.

The project is intended to support a job application for a research platform engineering role,
particularly demonstrating competencies relevant to research computing,
AI infrastructure, platform engineering and software engineering.

The project should demonstrate engineering maturity, practical
problem-solving, reproducibility and an understanding of the needs
of researchers working with large language models.

## Project objective

Build a lightweight research platform that enables users to define,
execute, monitor and compare experiments involving locally hosted
large language models.

The platform should demonstrate how computational experiments can
be managed in a structured, reproducible and observable manner.

## Functional requirements

The platform should allow users to:

- Define experiments involving different language models,
  prompts and inference parameters.
- Submit experiments for execution.
- Track the lifecycle and execution status of experiments.
- Manage multiple computational tasks.
- Monitor computational resource utilisation during execution.
- Collect and persist experimental results and execution metrics.
- Inspect the history of completed and failed experiments.
- Compare results and performance across experiments.
- Repeat previously executed experiments using the same configuration.
- Identify and investigate execution failures.

## Execution modes

The application should support two operating modes.

### Real mode

Execute real experiments using locally hosted language models
through Ollama.

The available development environment includes an NVIDIA GeForce
RTX 4090 GPU.

### Demo mode

Provide a deterministic simulation of experiment execution that
allows the complete application to be demonstrated without requiring
a GPU, installed language models or external AI services.

The demo mode should make the project easily accessible to recruiters,
engineers and other GitHub visitors.

## Project constraints

- Python as the primary programming language.
- Small, self-contained portfolio project.
- Target implementation effort of approximately 3–4 days.
- Suitable for publication in a public GitHub repository.
- No dependency on paid external services.
- Simple installation and execution.
- Realistic and meaningful demonstration scenarios.
- English language for source code, documentation and user interface.

Keep the scope appropriate for a small engineering demonstrator.
Prioritise clarity, reliability and completeness.

## Expected deliverables

- A working application.
- A complete and reproducible demonstration scenario.
- Automated tests covering the essential functionality.
- Clear installation and execution instructions.
- README.md explaining the project, its purpose, architecture,
  capabilities and limitations.
- AI_WORKFLOW.md documenting how AI-assisted development and
  specification-driven development were used during the project.
- INTERVIEW.md explaining the main engineering decisions,
  trade-offs, limitations and possible future improvements,
  to help me prepare for technical interviews.

## Development methodology — OpenSpec

Use OpenSpec for specification-driven development throughout
the project.

Start in planning mode.

Analyse the objectives and functional requirements, identify
ambiguities and propose an appropriate solution.

Use the OpenSpec workflow to prepare the project proposal,
functional specifications, technical design and implementation
tasks before writing application code.

You are responsible for proposing the architecture, technology
stack, implementation approach and testing strategy.

Justify your engineering decisions in the context of the project
objectives, available resources and limited implementation time.

Do not introduce unnecessary complexity or expand the project
beyond its intended scope.

Ask clarification questions whenever a decision requires my input.

Present the proposed specification and implementation plan for
my review before starting implementation.

Wait for my approval before proceeding with implementation.