"""Deterministic simulator and simulated monitor (`execution-modes`, `resource-monitoring`)."""

from dataclasses import dataclass, field
from typing import Any

import pytest

from mrp.backends.base import GenerationRequest, GenerationResult, InferenceError, StopRequested
from mrp.backends.simulated import CATALOGUE, KNOWN_ANSWERS, SimulatedBackend, SimulatedMachine
from mrp.clock import VirtualClock
from mrp.monitoring.base import Sample, summarize
from mrp.monitoring.simulated import SimulatedMonitor

PARAMS = {"temperature": 0.0, "seed": 42, "max_tokens": 256, "num_ctx": 4096}


def req(
    model: str = "sim/small-8b", prompt_id: str = "arithmetic", attempt: int = 1, **params: Any
) -> GenerationRequest:
    return GenerationRequest(
        model=model,
        prompt_id=prompt_id,
        prompt="What is 17 * 23? Answer with the number only.",
        system="You are a precise assistant.",
        params={**PARAMS, **params},
        attempt=attempt,
    )


@dataclass
class Outcome:
    result: GenerationResult
    samples: list[tuple[float, Sample]]
    first_token_at: float | None
    ended_at: float
    tokens: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


class Sim:
    """One simulated machine with its clock, backend and monitor."""

    def __init__(self, speed: float = 0.0) -> None:
        self.machine = SimulatedMachine()
        self.backend = SimulatedBackend(self.machine)
        self.monitor = SimulatedMonitor(self.machine)
        self.clock = VirtualClock(speed=speed)

    def run(self, request: GenerationRequest, timeout: float | None = None) -> Outcome:
        start = self.clock.now()
        samples: list[tuple[float, Sample]] = []
        first: list[float] = []
        count = [0]

        def on_token() -> None:
            if not first:
                first.append(self.clock.now() - start)
            count[0] += 1

        def should_stop() -> str | None:
            if timeout is not None and self.clock.now() - start >= timeout:
                return "timeout"
            return None

        ticker = self.clock.start_ticker(
            0.5, lambda t: samples.append((t - start, self.monitor.sample()))
        )
        try:
            result = self.backend.generate(
                request, clock=self.clock, on_token=on_token, should_stop=should_stop
            )
        finally:
            ticker.stop()
        return Outcome(
            result, samples, first[0] if first else None, self.clock.now() - start, count[0]
        )


def test_same_run_in_two_machines_is_identical() -> None:
    a, b = Sim().run(req()), Sim().run(req())
    assert a.result == b.result
    assert a.samples == b.samples
    assert a.first_token_at == b.first_token_at
    assert a.ended_at == b.ended_at


def test_speed_does_not_change_results() -> None:
    fast, slow = Sim(speed=0).run(req()), Sim(speed=0.001).run(req())
    assert fast.result == slow.result
    assert fast.samples == slow.samples


def test_temperature_zero_repetitions_agree() -> None:
    sim = Sim()
    answers = {sim.run(req(seed=s)).result.answer for s in (42, 43, 44)}
    assert len(answers) == 1


def test_high_temperature_answers_vary() -> None:
    sim = Sim()
    answers = {sim.run(req(temperature=1.2, seed=s)).result.answer for s in range(42, 62)}
    assert len(answers) > 1


def test_first_run_is_cold_and_next_is_warm() -> None:
    sim = Sim()
    cold, warm = sim.run(req()), sim.run(req(seed=43))
    assert cold.result.load_ms is not None and cold.result.load_ms >= 1000
    assert warm.result.load_ms is not None and warm.result.load_ms < 1000


def test_switching_model_reloads() -> None:
    sim = Sim()
    sim.run(req("sim/small-8b"))
    sim.run(req("sim/medium-24b"))
    again = sim.run(req("sim/small-8b"))
    assert again.result.load_ms is not None and again.result.load_ms >= 1000


def test_metrics_are_consistent() -> None:
    out = Sim().run(req(prompt_id="summary"))
    r = out.result
    assert r.gen_tokens == out.tokens
    assert r.prompt_tokens and r.prompt_tokens > 8
    assert r.eval_ms and r.eval_ms > 0
    assert out.first_token_at is not None and out.first_token_at < out.ended_at


def test_offloaded_model_is_slower_and_uses_host_memory() -> None:
    q1, q4 = Sim(), Sim()
    a = q1.run(req("sim/moe-35b-q1", prompt_id="summary"))
    b = q4.run(req("sim/moe-35b-q4", prompt_id="summary"))
    assert q1.machine.offload_share == 0
    assert q4.machine.offload_share > 0
    tps = lambda r: r.gen_tokens / (r.eval_ms / 1000)  # noqa: E731
    assert tps(b.result) < tps(a.result)
    assert max(s.ram_mb for _, s in b.samples if s.ram_mb) > max(
        s.ram_mb for _, s in a.samples if s.ram_mb
    )
    assert max(s.cpu_util for _, s in b.samples if s.cpu_util) > max(
        s.cpu_util for _, s in a.samples if s.cpu_util
    )


def test_too_large_model_is_out_of_memory() -> None:
    with pytest.raises(InferenceError) as info:
        Sim().run(req("sim/huge-120b"))
    assert info.value.error_type == "out_of_memory"


def test_unknown_model() -> None:
    with pytest.raises(InferenceError) as info:
        Sim().run(req("sim/missing"))
    assert info.value.error_type == "model_not_found"


def test_flaky_model_fails_first_attempt_only() -> None:
    sim = Sim()
    with pytest.raises(InferenceError) as info:
        sim.run(req("sim/flaky-8b", attempt=1))
    assert info.value.error_type == "backend_unavailable"
    assert sim.run(req("sim/flaky-8b", attempt=2)).result.answer


def test_stalled_model_times_out_on_the_virtual_clock() -> None:
    sim = Sim()
    with pytest.raises(StopRequested) as info:
        sim.run(req("sim/stalled-8b"), timeout=10)
    assert info.value.reason == "timeout"
    assert 10 <= sim.clock.now() < 10.3


def test_catalogue_profiles() -> None:
    small, medium = CATALOGUE["sim/small-8b"], CATALOGUE["sim/medium-24b"]
    assert medium.skill > small.skill and medium.gen_tps < small.gen_tps
    assert CATALOGUE["sim/moe-35b-q1"].skill < CATALOGUE["sim/moe-35b-q4"].skill


def test_temperature_zero_passes_are_nested_by_skill() -> None:
    """At temperature 0 a more capable model passes every prompt a weaker one passes."""
    prompts = ["fact", "arithmetic", "date-extraction", "json-format", "time-reasoning"]

    def passed(model: str) -> set[str]:
        sim = Sim()
        return {
            p for p in prompts
            if sim.run(req(model, prompt_id=p)).result.answer
            == KNOWN_ANSWERS[p][0][0]
        }  # fmt: skip

    q1, small, medium, q4 = (
        passed(m) for m in ("sim/moe-35b-q1", "sim/small-8b", "sim/medium-24b", "sim/moe-35b-q4")
    )
    assert q1 < small < medium < q4
    assert q4 == set(prompts)


def test_accuracy_shows_in_answers() -> None:
    """Across many seeds at temperature 0.7, the larger dense model passes more often."""

    def passes(model: str) -> int:
        sim = Sim()
        return sum(
            "391" in sim.run(req(model, temperature=0.7, seed=s)).result.answer for s in range(60)
        )

    assert passes("sim/medium-24b") > passes("sim/small-8b")


# ---- simulated monitor ---------------------------------------------------------------


def test_samples_have_increasing_offsets_and_cover_the_run() -> None:
    out = Sim().run(req(prompt_id="summary"))
    offsets = [t for t, _ in out.samples]
    assert offsets == sorted(offsets)
    assert len(offsets) >= int(out.ended_at / 0.5) - 1


def test_peak_gpu_memory_reflects_model_size() -> None:
    small = summarize([s for _, s in Sim().run(req("sim/small-8b")).samples])
    medium = summarize([s for _, s in Sim().run(req("sim/medium-24b")).samples])
    assert small.gpu_mem_peak_mb is not None and medium.gpu_mem_peak_mb is not None
    assert 1024 + 5 * 1024 <= small.gpu_mem_peak_mb <= 1024 + 5 * 1024 + 300
    assert medium.gpu_mem_peak_mb > small.gpu_mem_peak_mb


def test_offloaded_model_fills_the_gpu() -> None:
    q4 = summarize([s for _, s in Sim().run(req("sim/moe-35b-q4")).samples])
    assert q4.gpu_mem_peak_mb is not None
    assert 24 * 1024 - 300 <= q4.gpu_mem_peak_mb <= 24 * 1024  # full, never above the card


def test_monitor_info() -> None:
    info = SimulatedMonitor(SimulatedMachine()).info()
    assert info["gpu_mem_total_mb"] == 24 * 1024
