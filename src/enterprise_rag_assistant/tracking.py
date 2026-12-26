"""Log a saved development evaluation to the MLflow Tracking REST API."""

import argparse
import json
import sys
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx

EXPERIMENT = "enterprise-rag-dev"
DEFAULT_URI = "http://127.0.0.1:5000"


def save_report(report: dict[str, Any]) -> Path:
    """Save before publishing so a tracking outage never requires another LLM run."""
    directory = Path("artifacts/runs")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{report['started_ms']}-{uuid4().hex[:8]}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path


def _experiment(client: httpx.Client) -> str:
    lookup = client.get(
        "experiments/get-by-name", params={"experiment_name": EXPERIMENT}
    )
    if (
        lookup.status_code == 404
        and lookup.json().get("error_code") == "RESOURCE_DOES_NOT_EXIST"
    ):
        created = client.post("experiments/create", json={"name": EXPERIMENT})
        created.raise_for_status()
        return str(created.json()["experiment_id"])
    lookup.raise_for_status()
    return str(lookup.json()["experiment"]["experiment_id"])


def log_run(report: dict[str, Any], uri: str) -> str:
    """Publish parameters and metrics only, excluding answers and judge prose."""
    keys = (
        "dataset",
        "split",
        "model",
        "account_retry_model",
        "judge_model",
        "rubric",
        "k",
        "snippets",
        "case",
        "retriever",
        "dev_fingerprint",
    )
    params = [
        {"key": key, "value": str(report[key])}
        for key in keys
        if report.get(key) is not None
    ]
    values = dict(report["summary"])
    values["fallback_count"] = len(report["fallback_cases"])
    timestamp = report["ended_ms"]
    metrics = [
        {"key": key, "value": float(value), "timestamp": timestamp, "step": 0}
        for key, value in values.items()
        if isinstance(value, (int, float))
    ]
    name = f"{report['case']} / {report['model']} / {report['snippets']}"
    with httpx.Client(
        base_url=uri.rstrip("/") + "/api/2.0/mlflow/", timeout=10
    ) as client:
        created = client.post(
            "runs/create",
            json={
                "experiment_id": _experiment(client),
                "start_time": report["started_ms"],
                "run_name": name,
            },
        )
        created.raise_for_status()
        run_id = str(created.json()["run"]["info"]["run_id"])
        update = {"run_id": run_id, "end_time": timestamp}
        try:
            client.post(
                "runs/log-batch",
                json={
                    "run_id": run_id,
                    "params": params,
                    "metrics": metrics,
                },
            ).raise_for_status()
            status = "FAILED" if values.get("cases_with_judge_errors") else "FINISHED"
            client.post(
                "runs/update", json={**update, "status": status}
            ).raise_for_status()
        except httpx.HTTPError:
            with suppress(httpx.HTTPError):
                client.post("runs/update", json={**update, "status": "FAILED"})
            raise
    return run_id


def publish(path: Path, uri: str) -> int:
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        run_id = log_run(report, uri)
    except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError) as exc:
        sys.stderr.write(
            f"MLflow upload failed ({type(exc).__name__}). Report: {path}\n"
        )
        return 1
    sys.stderr.write(f"MLflow run {run_id} from {path}\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--mlflow", default=DEFAULT_URI)
    args = parser.parse_args(argv)
    for path in args.reports:
        if publish(path, args.mlflow):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
