"""REST API and health check through `TestClient` (demo mode)."""

import csv
import io
from pathlib import Path

from fastapi.testclient import TestClient

from mrp.config import Settings
from tests.conftest import drain

EXAMPLE = Path("examples/demo/model-comparison.yaml").read_text()
FAILURES = Path("examples/demo/failure-investigation.yaml").read_text()


def post_yaml(client: TestClient, text: str) -> dict:  # type: ignore[type-arg]
    r = client.post("/api/experiments", content=text, headers={"Content-Type": "application/yaml"})
    assert r.status_code == 201, r.text
    return r.json()  # type: ignore[no-any-return]


def test_submit_yaml_returns_201(client: TestClient) -> None:
    body = post_yaml(client, EXAMPLE)
    assert body["id"] == 1 and body["run_count"] == 72 and len(body["config_hash"]) == 64
    exp = client.get("/api/experiments/1").json()
    assert exp["status"] == "queued" and exp["run_counts"] == {"queued": 72}


def test_submit_json(client: TestClient) -> None:
    data = {
        "name": "json-submit",
        "models": ["sim/small-8b"],
        "prompts": [{"id": "fact", "text": "Capital of Australia?"}],
    }
    r = client.post("/api/experiments", json=data)
    assert r.status_code == 201 and r.json()["run_count"] == 1


def test_bad_yaml_gives_422_with_field_paths(client: TestClient) -> None:
    bad = EXAMPLE.replace("repetitions: 3", "repetitions: 0").replace(
        "temperature: 0", "temperature: -1"
    )
    r = client.post("/api/experiments", content=bad, headers={"Content-Type": "application/yaml"})
    assert r.status_code == 422
    paths = {e["path"] for e in r.json()["detail"]}
    assert paths == {"repetitions", "parameters.temperature"}
    assert all(e["line"] for e in r.json()["detail"])
    assert client.get("/api/experiments").json() == []


def test_malformed_yaml_gives_422(client: TestClient) -> None:
    r = client.post(
        "/api/experiments", content="name: [unclosed", headers={"Content-Type": "text/plain"}
    )
    assert r.status_code == 422 and r.json()["detail"][0]["line"]


def test_unknown_experiment_and_run_give_404(client: TestClient) -> None:
    assert client.get("/api/experiments/99").status_code == 404
    assert client.get("/api/runs/99").status_code == 404
    assert client.post("/api/experiments/99/cancel").status_code == 404


def test_list_filters(client: TestClient, demo_settings: Settings) -> None:
    post_yaml(client, EXAMPLE)
    post_yaml(client, FAILURES)
    drain(demo_settings)
    assert [e["id"] for e in client.get("/api/experiments").json()] == [2, 1]
    failed = client.get("/api/experiments", params={"status": "partially_failed"}).json()
    assert [e["name"] for e in failed] == ["failure-investigation"]
    assert [e["id"] for e in client.get("/api/experiments", params={"q": "comparison"}).json()] == [
        1
    ]
    assert client.get("/api/experiments", params={"status": "nope"}).status_code == 422


def test_cancel_finished_experiment_gives_409(client: TestClient, demo_settings: Settings) -> None:
    post_yaml(client, EXAMPLE)
    drain(demo_settings)
    r = client.post("/api/experiments/1/cancel")
    assert r.status_code == 409
    assert client.get("/api/experiments/1").json()["status"] == "succeeded"


def test_cancel_queued_experiment(client: TestClient) -> None:
    post_yaml(client, EXAMPLE)
    r = client.post("/api/experiments/1/cancel")
    assert r.status_code == 200
    assert r.json() == {"id": 1, "cancelled_queued_runs": 72, "status": "cancelled"}


def test_rerun_and_detail(client: TestClient, demo_settings: Settings) -> None:
    post_yaml(client, EXAMPLE)
    r = client.post("/api/experiments/1/rerun")
    assert r.status_code == 201 and r.json()["parent_id"] == 1
    drain(demo_settings)
    original = client.get("/api/experiments/1").json()
    assert original["reruns"] == [2] and original["fingerprint"]["mode"] == "demo"
    assert len(original["summary"]) == 4 and original["config"]["repetitions"] == 3
    rerun = client.get("/api/experiments/2").json()
    assert rerun["parent_id"] == 1 and rerun["config_hash"] == original["config_hash"]
    assert rerun["reproducibility"]["agreement"]["identical"] == 72


def test_runs_export_json_and_csv(client: TestClient, demo_settings: Settings) -> None:
    post_yaml(client, EXAMPLE)
    drain(demo_settings)
    runs = client.get("/api/experiments/1/runs", params={"format": "json"}).json()
    assert isinstance(runs, list) and len(runs) == 72 and runs[0]["mode"] == "demo"
    r = client.get("/api/experiments/1/runs", params={"format": "csv"})
    assert r.headers["content-type"].startswith("text/csv")
    rows = list(csv.DictReader(io.StringIO(r.text)))
    assert len(rows) == 72 and rows[0]["mode"] == "demo"
    assert client.get("/api/experiments/1/runs", params={"format": "xml"}).status_code == 422


def test_run_detail(client: TestClient, demo_settings: Settings) -> None:
    post_yaml(client, FAILURES)
    drain(demo_settings)
    run = client.get("/api/runs/1").json()
    assert run["model"] == "sim/flaky-8b" and run["attempt"] == 2
    assert run["samples"] and run["samples"][0]["baseline"] == 1
    assert [e["kind"] for e in run["events"]][:3] == ["run.queued", "run.running", "run.retry"]


def test_compare(client: TestClient, demo_settings: Settings) -> None:
    post_yaml(client, EXAMPLE)
    client.post("/api/experiments/1/rerun")
    drain(demo_settings)
    body = client.get("/api/compare", params={"ids": "1,2"}).json()
    assert body["same_config"] and body["config_diff"] == []
    assert body["agreements"][1]["identical"] == 72
    assert client.get("/api/compare", params=[("ids", "1"), ("ids", "2")]).status_code == 200


def test_compare_with_five_ids_gives_422(client: TestClient) -> None:
    for _ in range(5):
        post_yaml(client, EXAMPLE)
    assert client.get("/api/compare", params={"ids": "1,2,3,4,5"}).status_code == 422
    assert client.get("/api/compare", params={"ids": "1"}).status_code == 422


def test_failures_after_the_failure_experiment(client: TestClient, demo_settings: Settings) -> None:
    post_yaml(client, FAILURES)
    drain(demo_settings)
    groups = {(g["error_type"], g["model"]): g for g in client.get("/api/failures").json()}
    assert set(groups) == {
        ("out_of_memory", "sim/huge-120b"),
        ("model_not_found", "sim/missing"),
        ("timeout", "sim/stalled-8b"),
    }
    g = groups[("timeout", "sim/stalled-8b")]
    assert g["count"] == 2 and g["latest_run_id"] and g["first_at"] <= g["last_at"]


def test_health(client: TestClient, demo_settings: Settings) -> None:
    post_yaml(client, EXAMPLE)
    body = client.get("/healthz").json()
    assert body["status"] == "ok" and body["database"] == "ok" and body["mode"] == "demo"
    assert body["queue"] == {"queued": 72, "running": 0}
    assert body["worker_online"] is False and body["workers"] == []
    assert body["backend"]["available"] is True and body["backend"]["server"] == "simulator"


def test_background_worker_in_the_server(demo_settings: Settings) -> None:
    from mrp.api import create_app

    with TestClient(create_app(demo_settings, start_worker=True)) as c:
        post_yaml(c, FAILURES)
        import time

        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if c.get("/api/experiments/1").json()["status"] == "partially_failed":
                break
            time.sleep(0.05)
        assert c.get("/api/experiments/1").json()["status"] == "partially_failed"
        health = c.get("/healthz").json()
        assert health["worker_online"] is True and len(health["workers"]) == 1
