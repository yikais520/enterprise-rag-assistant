"""Check trace comparisons, MLflow payloads and offline recovery."""

import json
from pathlib import Path

import httpx
import pytest
import respx

from enterprise_rag_assistant.eval_cli import main
from enterprise_rag_assistant.tracking import publish

URI = "http://127.0.0.1:5000"
API = URI + "/api/2.0/mlflow/"


def test_only_the_snippet_length_changes(capsys: pytest.CaptureFixture[str]) -> None:
    args = ["--case", "GOLD-005", "--json"]
    assert main(args) == 0
    baseline = json.loads(capsys.readouterr().out)
    assert main([*args, "--full-snippets"]) == 0
    full = json.loads(capsys.readouterr().out)
    assert baseline["dev_fingerprint"] == full["dev_fingerprint"]
    for report in (baseline, full):
        score = report["scores"][0]
        assert score["phrases_in_evidence"] == score["policy_phrases"] == 3
        assert score["recall_at_k"] == 1
    assert baseline["summary"]["phrases_in_answer"] == 0
    assert full["summary"]["phrases_in_answer"] == 3


@respx.mock
def test_mlflow_upload_and_replay_after_outage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    # Use the repository fixtures without writing run files into the checkout.
    (tmp_path / "data").symlink_to(Path(__file__).resolve().parents[1] / "data")
    lookup = respx.get(API + "experiments/get-by-name").mock(
        side_effect=[
            httpx.ConnectError("unreachable"),
            httpx.Response(404, json={"error_code": "RESOURCE_DOES_NOT_EXIST"}),
        ]
    )
    respx.post(API + "experiments/create").respond(200, json={"experiment_id": "3"})
    create = respx.post(API + "runs/create").respond(
        200, json={"run": {"info": {"run_id": "r1"}}}
    )
    batch = respx.post(API + "runs/log-batch").respond(200, json={})
    update = respx.post(API + "runs/update").respond(200, json={})
    assert main(["--case", "GOLD-005", "--mlflow", URI]) == 1
    (path,) = Path("artifacts/runs").glob("*.json")
    original = path.read_bytes()
    assert publish(path, URI) == 0
    assert path.read_bytes() == original
    assert lookup.call_count == 2
    assert json.loads(create.calls[0].request.content)["experiment_id"] == "3"
    body = json.loads(batch.calls[0].request.content)
    assert body["run_id"] == "r1"
    metrics = {item["key"]: item["value"] for item in body["metrics"]}
    assert metrics["phrases_in_evidence"] == 3
    assert metrics["phrases_in_answer"] == 0
    assert "faithfulness" not in metrics
    assert json.loads(update.calls[0].request.content)["status"] == "FINISHED"


@respx.mock
def test_failed_batch_marks_run_failed(tmp_path: Path) -> None:
    respx.get(API + "experiments/get-by-name").respond(
        200, json={"experiment": {"experiment_id": "3"}}
    )
    respx.post(API + "runs/create").respond(
        200, json={"run": {"info": {"run_id": "r2"}}}
    )
    batch = respx.post(API + "runs/log-batch").respond(500)
    update = respx.post(API + "runs/update").respond(200, json={})
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            {
                "started_ms": 1,
                "ended_ms": 2,
                "model": "test",
                "case": "all-dev",
                "snippets": "full",
                "fallback_cases": [],
                "summary": {"faithfulness": None, "relevance": 0},
                "grades": [{"reason": "local-only"}],
            }
        )
    )
    assert publish(path, URI) == 1
    assert b"local-only" not in batch.calls[0].request.content
    assert b"faithfulness" not in batch.calls[0].request.content
    assert b"relevance" in batch.calls[0].request.content
    assert json.loads(update.calls[0].request.content)["status"] == "FAILED"
