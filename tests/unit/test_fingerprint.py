"""Environment fingerprint, drift and the preflight check (`reproducibility`, `execution-modes`)."""

import copy
from pathlib import Path
from types import SimpleNamespace

import httpx

from mrp import doctor, fingerprint
from mrp.backends.ollama import OllamaBackend
from mrp.backends.simulated import SimulatedBackend, SimulatedMachine
from mrp.config import Settings
from mrp.monitoring.simulated import SimulatedMonitor
from mrp.monitoring.system import SystemMonitor
from mrp.repository import Repository
from mrp.spec import load_experiment
from tests.conftest import demo_worker, submit
from tests.unit.test_system_monitor import FakeNvml

FIXTURES = Path(__file__).parent.parent / "fixtures" / "ollama"
REAL_MODELS = [
    "mistral-small3.2",
    "gpt-oss:20b",
    "hf.co/KarLexAI/Qwen4-35B-A3B-GGUF:IQ1_M",
    "qwen4:35b-a3b-q4_K_M",
]


def recorded_ollama(missing: bool = False) -> OllamaBackend:
    def handler(r: httpx.Request) -> httpx.Response:
        if r.url.path == "/api/tags" and missing:
            return httpx.Response(200, json={"models": []})
        name = {"/api/tags": "tags.json", "/api/ps": "ps.json", "/api/version": "version.json"}
        return httpx.Response(200, content=(FIXTURES / name[r.url.path]).read_text())

    return OllamaBackend("http://ollama.test", transport=httpx.MockTransport(handler))


def real_fingerprint() -> dict[str, object]:
    return fingerprint.capture(
        mode="real",
        models=REAL_MODELS,
        backend=recorded_ollama(),
        monitor=SystemMonitor(nvml=FakeNvml()),  # type: ignore[arg-type]
        server_url="http://ollama.test",
    )


def test_real_fingerprint() -> None:
    fp = real_fingerprint()
    assert fp["server"] == {"url": "http://ollama.test", "server": "ollama", "version": "0.40.22"}
    models = fp["models"]
    assert isinstance(models, dict) and len(models) == 4
    assert all(m["installed"] and len(m["digest"]) == 64 for m in models.values())
    hw = fp["hardware"]
    assert isinstance(hw, dict)
    assert hw["gpu_name"] == "NVIDIA GeForce RTX 4090" and hw["gpu_driver"] == "595.112.07"
    assert fp["platform"]["version"] == "0.1.0"  # type: ignore[index]


def test_tag_and_reported_quantization_are_both_kept() -> None:
    qwen = real_fingerprint()["models"]["hf.co/KarLexAI/Qwen4-35B-A3B-GGUF:IQ1_M"]  # type: ignore[index]
    assert qwen["tag"] == "hf.co/KarLexAI/Qwen4-35B-A3B-GGUF:IQ1_M"
    assert qwen["quantization"] == "IQ2_M"
    assert qwen["runner"] == "ggml"


def test_changed_digest_is_drift() -> None:
    old = real_fingerprint()
    new = copy.deepcopy(old)
    new["models"]["mistral-small3.2"]["digest"] = "f" * 64  # type: ignore[index]
    (item,) = fingerprint.drift(old, new)
    assert item.field == "digest of mistral-small3.2"
    assert item.old.startswith("5a408ab5") and item.new == "f" * 64


def test_unchanged_environment_has_no_drift() -> None:
    old = real_fingerprint()
    new = copy.deepcopy(old)
    new["captured_at"] = "later"
    new["os"] = "another kernel"
    assert fingerprint.drift(old, new) == []


def test_models_used_by_only_one_execution_are_not_drift() -> None:
    old = real_fingerprint()
    new = copy.deepcopy(old)
    del new["models"]["gpt-oss:20b"]  # type: ignore[attr-defined]
    assert fingerprint.drift(old, new) == []


def test_removed_model_is_drift() -> None:
    old = real_fingerprint()
    new = copy.deepcopy(old)
    new["models"]["gpt-oss:20b"] = {"tag": "gpt-oss:20b", "installed": False}  # type: ignore[index]
    (item,) = fingerprint.drift(old, new)
    assert item.field == "digest of gpt-oss:20b" and item.new == "not installed"


def test_server_and_driver_drift() -> None:
    old = real_fingerprint()
    new = copy.deepcopy(old)
    new["server"]["version"] = "0.41.0"  # type: ignore[index]
    new["hardware"]["gpu_driver"] = "600.1"  # type: ignore[index]
    assert {d.field for d in fingerprint.drift(old, new)} == {"server version", "GPU driver"}


def test_demo_fingerprint_is_stored_when_the_experiment_starts(
    db_path: Path, repo: Repository
) -> None:
    exp_id = submit(repo, Path("examples/demo/temperature-sweep.yaml").read_text())
    assert repo.fingerprint(exp_id) is None
    demo_worker(db_path).run(exit_when_idle=True)
    fp = repo.fingerprint(exp_id)
    assert fp is not None and fp["mode"] == "demo"
    assert fp["server"]["server"] == "simulator" and fp["server"]["version"]
    assert fp["hardware"]["gpu_name"] == "Simulated GPU (24 GB)"
    assert fp["models"]["sim/small-8b"]["quantization"] == "Q4_K_M"


def settings(tmp_path: Path, mode: str) -> Settings:
    return Settings.from_env({"MRP_MODE": mode, "MRP_DATA_DIR": str(tmp_path)})


def test_doctor_missing_model_fails(tmp_path: Path, repo: Repository) -> None:
    spec = load_experiment(Path("examples/real/model-comparison.yaml").read_text())
    checks = doctor.run_checks(
        settings(tmp_path, "real"),
        repo,
        recorded_ollama(missing=True),
        SystemMonitor(nvml=FakeNvml()),  # type: ignore[arg-type]
        spec,
    )
    failed = [c for c in checks if c.status == doctor.FAIL]
    assert len(failed) == 4
    assert "ollama pull qwen4:35b-a3b-q4_K_M" in failed[-1].detail
    assert doctor.exit_code(checks) == 1


def test_doctor_without_nvml_warns_and_passes(tmp_path: Path, repo: Repository) -> None:
    spec = load_experiment(Path("examples/real/model-comparison.yaml").read_text())
    checks = doctor.run_checks(
        settings(tmp_path, "real"),
        repo,
        recorded_ollama(),
        SystemMonitor(nvml=FakeNvml(fail_init=True)),  # type: ignore[arg-type]
        spec,
    )
    gpu = next(c for c in checks if c.name == "gpu")
    assert gpu.status == doctor.WARN and "unavailable" in gpu.detail
    loaded = next(c for c in checks if c.name == "loaded")
    assert loaded.status == doctor.WARN and "mistral-small3.2:latest" in loaded.detail
    assert doctor.exit_code(checks) == 0


def test_doctor_server_down_fails(tmp_path: Path, repo: Repository) -> None:
    def refuse(r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=r)

    backend = OllamaBackend("http://ollama.test", transport=httpx.MockTransport(refuse))
    checks = doctor.run_checks(
        settings(tmp_path, "real"),
        repo,
        backend,
        SimpleNamespace(gpu_available=False, info=dict),  # type: ignore[arg-type]
    )
    assert next(c for c in checks if c.name == "server").status == doctor.FAIL
    assert doctor.exit_code(checks) == 1


def test_doctor_demo(tmp_path: Path, repo: Repository) -> None:
    machine = SimulatedMachine()
    spec = load_experiment(Path("examples/demo/failure-investigation.yaml").read_text())
    checks = doctor.run_checks(
        settings(tmp_path, "demo"),
        repo,
        SimulatedBackend(machine),
        SimulatedMonitor(machine),
        spec,
    )
    assert doctor.exit_code(checks) == 0
    assert [c.status for c in checks if c.name == "model"].count(doctor.WARN) == 1
