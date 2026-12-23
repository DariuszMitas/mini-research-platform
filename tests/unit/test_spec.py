"""Scenarios of the `experiment-definition` capability."""

import pytest

from mrp.spec import MAX_RUNS, SpecError, load_experiment

MINIMAL = """
name: smoke
models: [sim/small-8b]
prompts:
  - {id: arithmetic, text: "What is 17 * 23?"}
"""


def errors_of(text: str) -> dict[str, str]:
    with pytest.raises(SpecError) as info:
        load_experiment(text)
    return {e.path: e.message for e in info.value.errors}


# ---- format and validation -----------------------------------------------------


def test_minimal_valid_experiment_gets_defaults() -> None:
    spec = load_experiment(MINIMAL)
    assert spec.repetitions == 1
    assert spec.timeout_s == 120
    assert spec.max_attempts == 2


def test_duplicate_prompt_id() -> None:
    errs = errors_of(
        """
name: x
models: [m]
prompts:
  - {id: fact, text: a}
  - {id: fact, text: b}
"""
    )
    assert "prompts" in errs
    assert "'fact'" in errs["prompts"]


def test_several_invalid_fields_are_all_reported() -> None:
    text = MINIMAL + "repetitions: 0\nparameters: {temperature: -1}\n"
    with pytest.raises(SpecError) as info:
        load_experiment(text)
    paths = [e.path for e in info.value.errors]
    assert sorted(paths) == ["parameters.temperature", "repetitions"]


def test_errors_carry_yaml_lines() -> None:
    text = MINIMAL + "repetitions: 0\n"
    with pytest.raises(SpecError) as info:
        load_experiment(text)
    (err,) = info.value.errors
    assert err.path == "repetitions"
    assert err.line == 6


def test_malformed_yaml_reports_the_line() -> None:
    with pytest.raises(SpecError) as info:
        load_experiment("name: x\nmodels: [a, b\nprompts: []\n")
    (err,) = info.value.errors
    assert "invalid YAML" in err.message
    assert err.line is not None and err.line >= 2


def test_top_level_must_be_a_mapping() -> None:
    assert "" in errors_of("- just\n- a list\n")


def test_unknown_top_level_field() -> None:
    assert "temprature" in errors_of(MINIMAL + "temprature: 0\n")


def test_unknown_parameter() -> None:
    errs = errors_of(MINIMAL + "parameters: {top_k: 20}\n")
    assert list(errs) == ["parameters.top_k"]


@pytest.mark.parametrize(
    "params",
    [
        "{top_p: 1.5}",
        "{max_tokens: 0}",
        "{num_ctx: 100}",
        "{seed: -1}",
        "{think: maybe}",
        "{keep_alive: soon}",
        "{temperature: [0, 3]}",
        "{temperature: [0, 0]}",
        "{temperature: []}",
    ],
)
def test_invalid_parameter_values(params: str) -> None:
    errs = errors_of(MINIMAL + f"parameters: {params}\n")
    assert all(p.startswith("parameters.") for p in errs)


@pytest.mark.parametrize(
    "params",
    ["{think: false}", "{think: low}", "{keep_alive: 1m}", "{keep_alive: 0}", "{seed: 7}"],
)
def test_valid_parameter_values(params: str) -> None:
    load_experiment(MINIMAL + f"parameters: {params}\n")


def test_override_applies_to_one_model() -> None:
    spec = load_experiment(
        """
name: x
models: [gpt-oss:20b, mistral-small3.2]
prompts: [{id: a, text: t}]
parameters: {think: false}
model_overrides:
  gpt-oss:20b: {think: low}
"""
    )
    runs = spec.expand()
    by_model = {r.model: r.params["think"] for r in runs}
    assert by_model == {"gpt-oss:20b": "low", "mistral-small3.2": False}


def test_override_for_unlisted_model() -> None:
    errs = errors_of(MINIMAL + "model_overrides:\n  qwen3.5:2b: {think: false}\n")
    assert list(errs) == ["model_overrides.qwen3.5:2b"]


def test_override_line_is_found_for_dotted_model_name() -> None:
    with pytest.raises(SpecError) as info:
        load_experiment(MINIMAL + "model_overrides:\n  qwen3.5:2b: {think: false}\n")
    assert info.value.errors[0].line == 7


def test_override_takes_single_values() -> None:
    errs = errors_of(MINIMAL + "model_overrides:\n  sim/small-8b: {temperature: [0, 1]}\n")
    assert list(errs) == ["model_overrides.sim/small-8b.temperature"]


def test_invalid_regular_expression() -> None:
    errs = errors_of(
        """
name: x
models: [m]
prompts:
  - {id: json, text: t, expect: {regex: "(age"}}
"""
    )
    assert list(errs) == ["prompts.0.expect.regex"]


def test_two_checks_on_one_prompt() -> None:
    errs = errors_of(
        """
name: x
models: [m]
prompts:
  - {id: a, text: t, expect: {contains: "391", exact: "391"}}
"""
    )
    assert list(errs) == ["prompts.0.expect"]
    assert "exactly one" in errs["prompts.0.expect"]


def test_duplicate_model() -> None:
    assert "models" in errors_of(MINIMAL.replace("[sim/small-8b]", "[a, a]"))


# ---- sweeps, expansion, seeds, limit ---------------------------------------------


def test_two_sweep_axes() -> None:
    spec = load_experiment(
        MINIMAL + "parameters: {temperature: [0, 0.7], top_p: [0.9, 1.0], max_tokens: 128}\n"
    )
    grid = spec.parameter_grid()
    assert len(grid) == 4
    assert all(c["max_tokens"] == 128 for c in grid)


def four_models_six_prompts(reps: int = 3) -> str:
    prompts = "\n".join(f"  - {{id: p{i}, text: t{i}}}" for i in range(6))
    return f"""
name: big
models: [m1, m2, m3, m4]
prompts:
{prompts}
repetitions: {reps}
"""


def test_run_count_and_order() -> None:
    runs = load_experiment(four_models_six_prompts()).expand()
    assert len(runs) == 72
    assert {r.model for r in runs[:18]} == {"m1"}
    assert [r.index for r in runs] == list(range(72))


def test_too_many_runs() -> None:
    prompts = "\n".join(f"  - {{id: p{i}, text: t}}" for i in range(10))
    text = f"""
name: huge
models: [a, b, c, d, e]
prompts:
{prompts}
parameters: {{temperature: [0, 0.5, 1, 1.5]}}
repetitions: 5
"""
    errs = errors_of(text)
    assert "1000 runs" in errs[""]
    assert str(MAX_RUNS) in errs[""]


def test_seeds_per_repetition() -> None:
    spec = load_experiment(MINIMAL + "parameters: {seed: 42}\nrepetitions: 3\n")
    assert [r.seed for r in spec.expand()] == [42, 43, 44]
    assert [r.params["seed"] for r in spec.expand()] == [42, 43, 44]


def test_seed_omitted_defaults_to_zero() -> None:
    spec = load_experiment(MINIMAL)
    assert spec.snapshot()["parameters"]["seed"] == 0
    assert spec.expand()[0].seed == 0


# ---- snapshot and hash -----------------------------------------------------------


def test_same_content_different_formatting_same_hash() -> None:
    a = load_experiment(
        """
name: h
models: [m1, m2]
prompts:
  - {id: a, text: "hello", expect: {contains: "x"}}
parameters: {temperature: 0, max_tokens: 64}
"""
    )
    b = load_experiment(
        """
# same experiment, other layout
parameters:
    max_tokens: 64
    temperature: 0.0
prompts:
    -   expect:
            contains: x
        text: hello
        id: a
models:
    - m1
    - m2
name: h
"""
    )
    assert a.config_hash() == b.config_hash()


def test_changed_parameter_changes_hash() -> None:
    a = load_experiment(MINIMAL + "parameters: {temperature: 0}\n")
    b = load_experiment(MINIMAL + "parameters: {temperature: 0.7}\n")
    assert a.config_hash() != b.config_hash()


def test_snapshot_round_trip_keeps_hash_and_runs() -> None:
    spec = load_experiment(four_models_six_prompts())
    again = type(spec).from_snapshot(spec.snapshot())
    assert again.config_hash() == spec.config_hash()
    assert [(r.model, r.prompt.id, r.seed) for r in again.expand()] == [
        (r.model, r.prompt.id, r.seed) for r in spec.expand()
    ]
