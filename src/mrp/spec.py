"""Experiment files: validation, normalized snapshot, hash and expansion into runs.

An experiment file is YAML (JSON also works). Validation collects every error with
the path of the offending field and, when the source text is known, its line.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

MAX_RUNS = 500

ParamValue = float | int | bool | str

_THINK_LEVELS = ("low", "medium", "high")
_KEEP_ALIVE_RE = r"^(-1|0|\d+(\.\d+)?(ms|s|m|h))$"

# One adapter per supported parameter; a list value is a sweep axis of such values.
_PARAM_TYPES: dict[str, TypeAdapter[Any]] = {
    "temperature": TypeAdapter(Annotated[float, Field(ge=0, le=2)]),
    "top_p": TypeAdapter(Annotated[float, Field(ge=0, le=1)]),
    "max_tokens": TypeAdapter(Annotated[int, Field(ge=1, le=8192, strict=True)]),
    "num_ctx": TypeAdapter(Annotated[int, Field(ge=256, le=131072, strict=True)]),
    "seed": TypeAdapter(Annotated[int, Field(ge=0, strict=True)]),
    "think": TypeAdapter(bool | Literal["low", "medium", "high"]),
    "keep_alive": TypeAdapter(
        Annotated[int, Field(ge=-1, strict=True)] | Annotated[str, Field(pattern=_KEEP_ALIVE_RE)]
    ),
}
SUPPORTED_PARAMETERS = tuple(_PARAM_TYPES)


@dataclass(frozen=True)
class FieldError:
    path: str
    message: str
    line: int | None = None

    def __str__(self) -> str:
        where = self.path or "experiment"
        at = f" (line {self.line})" if self.line else ""
        return f"{where}{at}: {self.message}"


class SpecError(ValueError):
    """The experiment is invalid. `errors` lists every problem found."""

    def __init__(self, errors: list[FieldError]) -> None:
        self.errors = errors
        super().__init__("; ".join(str(e) for e in errors))


class Expect(BaseModel):
    """Expected answer: exactly one of `contains`, `regex` or `exact`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    contains: str | None = None
    regex: str | None = None
    exact: str | None = None

    @field_validator("regex")
    @classmethod
    def _regex_compiles(cls, value: str | None) -> str | None:
        if value is not None:
            try:
                re.compile(value)
            except re.error as exc:
                raise ValueError(f"invalid regular expression: {exc}") from exc
        return value

    @model_validator(mode="after")
    def _exactly_one(self) -> Expect:
        given = [k for k in ("contains", "regex", "exact") if getattr(self, k) is not None]
        if len(given) != 1:
            raise ValueError("set exactly one of contains, regex or exact")
        return self

    @property
    def kind(self) -> str:
        return next(k for k in ("contains", "regex", "exact") if getattr(self, k) is not None)

    @property
    def value(self) -> str:
        return str(getattr(self, self.kind))


class Prompt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    text: str = Field(min_length=1)
    expect: Expect | None = None


class ExperimentSpec(BaseModel):
    """A validated, normalized experiment. Parameters are already type-checked."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=100)
    description: str = ""
    models: list[Annotated[str, Field(min_length=1)]] = Field(min_length=1)
    prompts: list[Prompt] = Field(min_length=1)
    system_prompt: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    model_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    repetitions: int = Field(default=1, ge=1, le=20)
    timeout_s: int = Field(default=120, ge=1, le=3600)
    max_attempts: int = Field(default=2, ge=1, le=5)

    # ---- snapshot and hash ------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        """Normalized configuration with defaults filled in; stored with the experiment."""
        return self.model_dump(mode="json", exclude_none=True)

    def config_hash(self) -> str:
        return config_hash(self.snapshot())

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.snapshot(), sort_keys=False, allow_unicode=True)

    @classmethod
    def from_snapshot(cls, snapshot: dict[str, Any]) -> ExperimentSpec:
        return parse_experiment(snapshot)

    # ---- expansion ---------------------------------------------------------

    def parameter_grid(self) -> list[dict[str, ParamValue]]:
        """All parameter combinations. Sweep axes are taken in name order."""
        axes = sorted(self.parameters)
        values = [
            self.parameters[a] if isinstance(self.parameters[a], list) else [self.parameters[a]]
            for a in axes
        ]
        return [dict(zip(axes, combo, strict=True)) for combo in itertools.product(*values)]

    def run_count(self) -> int:
        return len(self.models) * len(self.parameter_grid()) * len(self.prompts) * self.repetitions

    def expand(self) -> list[PlannedRun]:
        """One run per model x parameter combination x prompt x repetition, grouped by model."""
        runs: list[PlannedRun] = []
        grid = self.parameter_grid()
        for model in self.models:
            override = self.model_overrides.get(model, {})
            for combo_index, combo in enumerate(grid):
                params = {**combo, **override}
                base_seed = int(params.get("seed", 0))
                for prompt in self.prompts:
                    for rep in range(self.repetitions):
                        seed = base_seed + rep
                        runs.append(
                            PlannedRun(
                                index=len(runs),
                                model=model,
                                prompt=prompt,
                                system_prompt=self.system_prompt,
                                params={**params, "seed": seed},
                                combo_index=combo_index,
                                repetition=rep,
                                seed=seed,
                            )
                        )
        return runs


@dataclass(frozen=True)
class PlannedRun:
    index: int
    model: str
    prompt: Prompt
    system_prompt: str | None
    params: dict[str, ParamValue]
    combo_index: int
    repetition: int
    seed: int
    extra: dict[str, Any] = field(default_factory=dict)


def config_hash(snapshot: dict[str, Any]) -> str:
    canonical = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---- parsing --------------------------------------------------------------


def load_experiment(text: str) -> ExperimentSpec:
    """Parse and validate experiment YAML (or JSON) text."""
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        line = mark.line + 1 if mark is not None else None
        problem = getattr(exc, "problem", None) or str(exc)
        raise SpecError([FieldError("", f"invalid YAML: {problem}", line)]) from exc
    return parse_experiment(data, text)


def parse_experiment(data: Any, text: str | None = None) -> ExperimentSpec:
    """Validate already-parsed data. `text` is used only to add line numbers to errors."""
    if not isinstance(data, dict):
        raise SpecError([FieldError("", "the experiment must be a mapping of fields")])

    errors: list[FieldError] = []
    params_raw = data.get("parameters", {})
    overrides_raw = data.get("model_overrides", {})

    parameters = _check_parameters(params_raw, "parameters", errors, allow_sweep=True)
    overrides: dict[str, dict[str, Any]] = {}
    if overrides_raw is None:
        overrides_raw = {}
    if not isinstance(overrides_raw, dict):
        errors.append(FieldError("model_overrides", "must map model names to parameters"))
    else:
        models_raw = data.get("models")
        listed: list[Any] = models_raw if isinstance(models_raw, list) else []
        for model, params in overrides_raw.items():
            path = f"model_overrides.{model}"
            if model not in listed:
                errors.append(FieldError(path, f"model {model!r} is not listed in models"))
                continue
            overrides[str(model)] = _check_parameters(params, path, errors, allow_sweep=False)

    try:
        # parameters and model_overrides were checked above; validate everything else here.
        spec = ExperimentSpec.model_validate({**data, "parameters": {}, "model_overrides": {}})
    except ValidationError as exc:
        for err in exc.errors():
            loc = [str(p) for p in err["loc"]]
            if loc and loc[0] in ("parameters", "model_overrides"):
                continue  # reported by _check_parameters
            errors.append(FieldError(".".join(loc), _clean_message(err["msg"])))
        spec = None

    if spec is not None:
        errors.extend(_check_uniqueness(spec))

    if errors:
        raise SpecError(_with_lines(errors, text))

    assert spec is not None
    parameters.setdefault("seed", 0)
    spec = spec.model_copy(update={"parameters": parameters, "model_overrides": overrides})
    count = spec.run_count()
    if count > MAX_RUNS:
        raise SpecError(
            [FieldError("", f"the experiment would create {count} runs; the limit is {MAX_RUNS}")]
        )
    return spec


def _check_parameters(
    raw: Any, path: str, errors: list[FieldError], *, allow_sweep: bool
) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        errors.append(FieldError(path, "must be a mapping of parameter names to values"))
        return {}
    result: dict[str, Any] = {}
    for name, value in raw.items():
        p = f"{path}.{name}"
        adapter = _PARAM_TYPES.get(str(name))
        if adapter is None:
            supported = ", ".join(SUPPORTED_PARAMETERS)
            errors.append(FieldError(p, f"unknown parameter; supported: {supported}"))
            continue
        if isinstance(value, list):
            if not allow_sweep:
                errors.append(FieldError(p, "model overrides take a single value, not a list"))
                continue
            if not value:
                errors.append(FieldError(p, "a sweep needs at least one value"))
                continue
            checked = []
            for i, item in enumerate(value):
                ok, v = _validate_value(adapter, item, f"{p}.{i}", errors)
                if ok:
                    checked.append(v)
            if len(checked) == len(value):
                if len(set(map(repr, checked))) != len(checked):
                    errors.append(FieldError(p, "sweep values must be distinct"))
                else:
                    result[str(name)] = checked
        else:
            ok, v = _validate_value(adapter, value, p, errors)
            if ok:
                result[str(name)] = v
    return result


def _validate_value(
    adapter: TypeAdapter[Any], value: Any, path: str, errors: list[FieldError]
) -> tuple[bool, Any]:
    try:
        return True, adapter.validate_python(value)
    except ValidationError as exc:
        messages = sorted({_clean_message(e["msg"]) for e in exc.errors()})
        errors.append(FieldError(path, " or ".join(messages)))
        return False, None


def _check_uniqueness(spec: ExperimentSpec) -> list[FieldError]:
    errors: list[FieldError] = []
    seen_models: set[str] = set()
    for m in spec.models:
        if m in seen_models:
            errors.append(FieldError("models", f"duplicate model {m!r}"))
        seen_models.add(m)
    seen_ids: set[str] = set()
    for p in spec.prompts:
        if p.id in seen_ids:
            errors.append(FieldError("prompts", f"duplicate prompt id {p.id!r}"))
        seen_ids.add(p.id)
    return errors


def _clean_message(msg: str) -> str:
    return msg.removeprefix("Value error, ")


# ---- line numbers ---------------------------------------------------------


def _with_lines(errors: list[FieldError], text: str | None) -> list[FieldError]:
    if not text:
        return errors
    try:
        root = yaml.compose(text, Loader=yaml.SafeLoader)
    except yaml.YAMLError:
        return errors
    if root is None:
        return errors
    return [FieldError(e.path, e.message, _locate(root, e.path)) for e in errors]


def _locate(node: yaml.Node, path: str) -> int | None:
    """Line (1-based) of the deepest node on `path` that exists in the YAML tree."""
    line: int | None = None
    parts = path.split(".") if path else []
    current: yaml.Node | None = node
    i = 0
    while current is not None and i < len(parts):
        nxt: yaml.Node | None = None
        if isinstance(current, yaml.MappingNode):
            # Keys may contain dots (model names such as "qwen3.5:2b"): try longest match first.
            for j in range(len(parts), i, -1):
                key = ".".join(parts[i:j])
                for k, v in current.value:
                    if isinstance(k, yaml.ScalarNode) and k.value == key:
                        line = k.start_mark.line + 1
                        nxt, i = v, j
                        break
                if nxt is not None:
                    break
        elif isinstance(current, yaml.SequenceNode) and parts[i].isdigit():
            idx = int(parts[i])
            if idx < len(current.value):
                nxt = current.value[idx]
                line = nxt.start_mark.line + 1
                i += 1
        current = nxt
    return line
