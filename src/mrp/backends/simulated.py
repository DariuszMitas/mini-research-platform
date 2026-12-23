"""Deterministic simulation of an Ollama-like server on a 24 GB GPU.

Every random draw is seeded from the run's inputs, so the same run gives the same
answer and the same timings on any machine. The simulated machine keeps the last
loaded model, as Ollama does: the first run of a model after another one pays the
load time. Larger models answer correctly more often and generate fewer tokens per
second; a model larger than free GPU memory is partly offloaded to host RAM, and a
model larger than GPU and host memory together cannot be loaded.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from typing import Any

from mrp.backends.base import (
    GenerationRequest,
    GenerationResult,
    InferenceError,
    LoadedModel,
    ModelInfo,
    OnToken,
    ShouldStop,
    StopRequested,
)
from mrp.clock import Clock

SIMULATOR_VERSION = "1.0"

GPU_TOTAL_MB = 24 * 1024
GPU_BASELINE_MB = 1024  # used by other processes before any model is loaded
RAM_TOTAL_MB = 32 * 1024
RAM_BASELINE_MB = 6 * 1024
RAM_RESERVE_MB = 2 * 1024  # left to the operating system
KV_CACHE_MB = 300.0  # GPU memory for the context while a model is active
OLLAMA_DEFAULT_TEMPERATURE = 0.8
_STEP_S = 0.25  # longest simulated wait between two stop checks


@dataclass(frozen=True)
class SimProfile:
    size_gb: float
    gen_tps: float
    prompt_tps: float
    load_s: float
    skill: float  # 0..1; compared with prompt difficulty
    quantization: str
    parameter_size: str
    family: str
    behaviour: str = "normal"  # normal | flaky | stalled

    @property
    def size_mb(self) -> float:
        return self.size_gb * 1024


CATALOGUE: dict[str, SimProfile] = {
    "sim/small-8b": SimProfile(5.0, 95, 900, 3.0, 0.70, "Q4_K_M", "8B", "sim-dense"),
    "sim/medium-24b": SimProfile(14.5, 42, 450, 7.0, 0.78, "Q4_K_M", "24B", "sim-dense"),
    "sim/moe-35b-q1": SimProfile(21.0, 110, 600, 9.0, 0.62, "IQ1_M", "35B", "sim-moe"),
    "sim/moe-35b-q4": SimProfile(37.0, 110, 600, 16.0, 0.92, "Q4_K_M", "35B", "sim-moe"),
    "sim/huge-120b": SimProfile(70.0, 20, 200, 30.0, 0.95, "Q4_K_M", "120B", "sim-dense"),
    "sim/flaky-8b": SimProfile(5.0, 95, 900, 3.0, 0.70, "Q4_K_M", "8B", "sim-dense", "flaky"),
    "sim/stalled-8b": SimProfile(5.0, 95, 900, 3.0, 0.70, "Q4_K_M", "8B", "sim-dense", "stalled"),
}

# Answers the simulator knows for the shared prompt set: (correct variants, wrong variants).
KNOWN_ANSWERS: dict[str, tuple[list[str], list[str]]] = {
    "arithmetic": (["391", "17 * 23 = 391", "The answer is 391."], ["381", "401", "17 * 23 = 371"]),
    "fact": (["Canberra", "Canberra."], ["Sydney", "Melbourne", "Sydney."]),
    "date-extraction": (["2025-03-03"], ["2025-03-13", "03/03/2025", "2025-3-3"]),
    "time-reasoning": (["17:15", "It arrives at 17:15."], ["17:05", "16:15", "17:25"]),
    "json-format": (
        ['{"name": "Anna", "age": 31}', '{\n  "name": "Anna",\n  "age": 31\n}'],
        ['{"name": "Anna", "age": "31 years"}', "name: Anna, age: 31", '{"Anna": 31}'],
    ),
    "summary": (
        [
            "Ollama runs language models locally, keeping as much of a model in GPU "
            "memory as fits, offloading the rest to the CPU, and serving it through "
            "a local HTTP API.",
            "Ollama serves quantized language models from a local machine over an HTTP "
            "API, using the GPU when the model fits and the CPU for the remainder.",
        ],
        [
            "Ollama is a tool for language models.",
            "The paragraph is about running models and an API that sends prompts.",
        ],
    ),
}

# Difficulty of the shared prompts (0..1). A model answers correctly at temperature 0
# when its skill reaches the difficulty, so a more capable model passes a superset of
# the prompts a less capable one passes. Other prompt ids get a difficulty from a hash.
DIFFICULTY: dict[str, float] = {
    "fact": 0.40,
    "arithmetic": 0.55,
    "date-extraction": 0.65,
    "json-format": 0.75,
    "time-reasoning": 0.80,
}

_FILLER = [
    "the",
    "model",
    "considers",
    "the",
    "request",
    "and",
    "returns",
    "a",
    "short",
    "simulated",
    "answer",
    "with",
    "plausible",
    "wording",
    "but",
    "no",
    "real",
    "reasoning",
    "behind",
    "it",
]


@dataclass
class Placement:
    vram_mb: float
    ram_mb: float

    @property
    def offload_share(self) -> float:
        total = self.vram_mb + self.ram_mb
        return round(self.ram_mb / total, 4) if total else 0.0


def placement_for(profile: SimProfile) -> Placement | None:
    """Where a model would live in memory, or None if it does not fit at all."""
    free_vram = GPU_TOTAL_MB - GPU_BASELINE_MB - KV_CACHE_MB
    vram = min(profile.size_mb, free_vram)
    ram = profile.size_mb - vram
    if ram > RAM_TOTAL_MB - RAM_BASELINE_MB - RAM_RESERVE_MB:
        return None
    return Placement(vram, ram)


class SimulatedMachine:
    """State shared by the simulated backend and the simulated monitor."""

    def __init__(self) -> None:
        self.loaded: str | None = None
        self.placement: Placement | None = None
        self.phase = "idle"  # idle | loading | prompt | generating | stalled
        self.progress = 0.0  # load progress 0..1

    @property
    def offload_share(self) -> float:
        return self.placement.offload_share if self.placement else 0.0

    def unload(self) -> None:
        self.loaded = None
        self.placement = None
        self.progress = 0.0


def _rng(*parts: Any) -> random.Random:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return random.Random(int(digest[:16], 16))


class SimulatedBackend:
    name = "simulator"

    def __init__(self, machine: SimulatedMachine | None = None) -> None:
        self.machine = machine or SimulatedMachine()

    # ---- metadata --------------------------------------------------------

    def server_info(self) -> dict[str, Any]:
        return {"server": "simulator", "version": SIMULATOR_VERSION}

    def available_models(self) -> list[str]:
        return list(CATALOGUE)

    def model_info(self, names: list[str]) -> dict[str, ModelInfo]:
        info = {}
        for name in names:
            p = CATALOGUE.get(name)
            if p is None:
                continue
            digest = hashlib.sha256(f"sim|{name}|{SIMULATOR_VERSION}".encode()).hexdigest()
            info[name] = ModelInfo(
                name=name,
                digest=digest,
                size_mb=p.size_mb,
                parameter_size=p.parameter_size,
                quantization=p.quantization,
                family=p.family,
                runner="simulator",
            )
        return info

    def loaded_models(self) -> list[LoadedModel]:
        m = self.machine
        if m.loaded is None or m.placement is None:
            return []
        return [LoadedModel(m.loaded, CATALOGUE[m.loaded].size_mb, m.placement.vram_mb)]

    # ---- generation ------------------------------------------------------

    def generate(
        self,
        request: GenerationRequest,
        *,
        clock: Clock,
        on_token: OnToken,
        should_stop: ShouldStop,
    ) -> GenerationResult:
        machine = self.machine
        try:
            return self._generate(request, clock, on_token, should_stop)
        finally:
            machine.phase = "idle"

    def _generate(
        self, req: GenerationRequest, clock: Clock, on_token: OnToken, should_stop: ShouldStop
    ) -> GenerationResult:
        profile = CATALOGUE.get(req.model)
        if profile is None:
            self._wait(clock, 0.05, should_stop)
            raise InferenceError("model_not_found", f"model '{req.model}' not found")
        if profile.behaviour == "flaky" and req.attempt == 1:
            self._wait(clock, 0.4, should_stop)
            raise InferenceError(
                "backend_unavailable",
                "connection reset by peer before the first token (simulated)",
            )

        answer_key = self._answer_key(req)
        timing = _rng(answer_key, req.params.get("seed"), "timing")
        machine = self.machine

        # Load the model if another one (or none) is in memory.
        load_s = 0.02
        if machine.loaded != req.model:
            machine.unload()
            place = placement_for(profile)
            if place is None:
                self._wait(clock, 1.0, should_stop)
                available = (RAM_TOTAL_MB - RAM_BASELINE_MB - RAM_RESERVE_MB) / 1024
                needed = profile.size_gb - (GPU_TOTAL_MB - GPU_BASELINE_MB) / 1024
                raise InferenceError(
                    "out_of_memory",
                    f"model requires more system memory ({needed:.1f} GiB) "
                    f"than is available ({available:.1f} GiB)",
                )
            machine.loaded, machine.placement = req.model, place
            machine.phase = "loading"
            load_s = profile.load_s * timing.uniform(0.97, 1.03)
            steps = max(1, round(load_s / _STEP_S))
            for i in range(steps):
                machine.progress = (i + 1) / steps
                self._wait(clock, load_s / steps, should_stop)
        machine.progress = 1.0

        slow = 1 + 4 * machine.offload_share
        gen_tps = profile.gen_tps / slow * timing.uniform(0.95, 1.05)
        prompt_tps = profile.prompt_tps / slow * timing.uniform(0.95, 1.05)
        prompt_tokens = round(len((req.system or "") + req.prompt) / 3.8) + 8
        machine.phase = "prompt"
        prompt_s = prompt_tokens / prompt_tps
        self._wait(clock, prompt_s, should_stop)

        if profile.behaviour == "stalled":
            machine.phase = "stalled"
            while True:
                self._wait(clock, _STEP_S, should_stop)

        answer = self._answer(req, profile, answer_key)
        max_tokens = int(req.params.get("max_tokens", 4096))
        gen_tokens = max(1, round(len(answer) / 3.6))
        if gen_tokens > max_tokens:
            answer = answer[: int(max_tokens * 3.6)]
            gen_tokens = max_tokens

        machine.phase = "generating"
        emitted = 0
        chunk = max(1, int(gen_tps * _STEP_S))
        while emitted < gen_tokens:
            n = 1 if emitted == 0 else min(chunk, gen_tokens - emitted)
            self._wait(clock, n / gen_tps, should_stop)
            for _ in range(n):
                on_token()
            emitted += n
        eval_s = gen_tokens / gen_tps

        return GenerationResult(
            answer=answer,
            reasoning=None,
            prompt_tokens=prompt_tokens,
            gen_tokens=gen_tokens,
            load_ms=round(load_s * 1000, 3),
            prompt_eval_ms=round(prompt_s * 1000, 3),
            eval_ms=round(eval_s * 1000, 3),
            total_ms=round((load_s + prompt_s + eval_s) * 1000, 3),
        )

    # ---- helpers ---------------------------------------------------------

    @staticmethod
    def _wait(clock: Clock, seconds: float, should_stop: ShouldStop) -> None:
        remaining = seconds
        while remaining > 1e-12:
            step = min(_STEP_S, remaining)
            clock.sleep(step)
            remaining -= step
            reason = should_stop()
            if reason:
                raise StopRequested(reason)

    @staticmethod
    def _answer_key(req: GenerationRequest) -> str:
        relevant = {k: req.params.get(k) for k in ("temperature", "top_p", "max_tokens")}
        return json.dumps(
            [req.model, req.prompt_id, req.prompt, req.system, relevant], sort_keys=True
        )

    @staticmethod
    def _answer(req: GenerationRequest, profile: SimProfile, key: str) -> str:
        temperature = float(req.params.get("temperature", OLLAMA_DEFAULT_TEMPERATURE))
        difficulty = DIFFICULTY.get(req.prompt_id)
        if difficulty is None:
            difficulty = 0.3 + 0.6 * _rng("difficulty", req.prompt_id).random()
        if temperature == 0:
            # Greedy decoding: the most likely answer, the same for every seed.
            rng = _rng(key)
            correct = profile.skill >= difficulty
        else:
            rng = _rng(key, req.params.get("seed"))
            p_correct = 1 / (1 + math.exp(-12 * (profile.skill - difficulty)))
            correct = rng.random() < p_correct * (1 - 0.3 * min(temperature, 2.0))
        known = KNOWN_ANSWERS.get(req.prompt_id)
        if known is not None:
            variants = known[0] if correct else known[1]
            return variants[0] if temperature == 0 else rng.choice(variants)
        words = [rng.choice(_FILLER) for _ in range(rng.randint(15, 60))]
        return f"[simulated answer from {req.model}] " + " ".join(words) + "."
