"""Exercise the exit status used by GitHub Actions without a provider or secrets."""

import json

import pytest

from enterprise_rag_assistant import eval_cli
from enterprise_rag_assistant.agent import BoundedEnterpriseAgent
from enterprise_rag_assistant.answer_judge import AnswerGrade
from enterprise_rag_assistant.eval_gate import grade_extracts


def run_gate(capsys, expected):
    assert eval_cli.main(["--gate", "--json"]) == expected
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["gate"]["passed"] == (expected == 0)
    for failure in report["gate"]["failures"]:
        assert failure in captured.err
    return report


def test_offline_gate_reports_coverage_and_excludes_refusals(capsys):
    report = run_gate(capsys, 0)
    assert report["rubric"] == "offline-extracts-v1"
    assert report["summary"]["checkable_answers"] == 35
    assert report["summary"]["no_claims"] == 3
    assert report["summary"]["faithfulness"] == 1
    assert report["summary"]["account_scope_cases"] == 8


@pytest.mark.parametrize("recall,exit_status", [(0.77, 1), (0.80, 0)])
def test_half_price_cannot_override_the_floor(monkeypatch, capsys, recall, exit_status):
    original = eval_cli.summarize_traces

    def cheaper(scores):
        return {
            **original(scores),
            "mean_recall_at_k": recall,
            "mean_agent_cost_usd": 0.011,
        }

    monkeypatch.setattr(eval_cli, "summarize_traces", cheaper)
    report = run_gate(capsys, exit_status)
    if exit_status:
        assert "Recall@3 77.00% below 80%" in report["gate"]["failures"]


def test_critical_miss_blocks_even_if_other_retrieval_improves(monkeypatch, capsys):
    original = eval_cli.score_trace

    def exchanged(case, *args, **kwargs):
        score = original(case, *args, **kwargs)
        if case.case_id in {"GOLD-030", "GOLD-032"}:
            found = int(case.case_id == "GOLD-032")
            return score.model_copy(
                update={"recall_at_k": float(found), "anchors_found": found}
            )
        return score

    monkeypatch.setattr(eval_cli, "score_trace", exchanged)
    report = run_gate(capsys, 1)
    assert report["summary"]["mean_recall_at_k"] > 0.80
    assert any("GOLD-030" in error for error in report["gate"]["failures"])


def test_invented_answer_line_blocks_even_when_retrieval_passes(monkeypatch, capsys):
    original = BoundedEnterpriseAgent.run

    def invented(self, question):
        response = original(self, question)
        if "ACCT-1002 today" in question:
            return response.model_copy(
                update={"answer": response.answer + "\nApproved for $500."}
            )
        return response

    monkeypatch.setattr(BoundedEnterpriseAgent, "run", invented)
    report = run_gate(capsys, 1)
    assert report["summary"]["faithfulness"] == pytest.approx(34 / 35)
    assert "GOLD-030 unsupported claim" in report["gate"]["failures"]


def test_missing_grade_cannot_shrink_the_denominator_silently(monkeypatch, capsys):
    def missing(case, response):
        if case.case_id == "GOLD-005":
            return AnswerGrade(case_id=case.case_id)
        return grade_extracts(case, response)

    monkeypatch.setattr(eval_cli, "grade_extracts", missing)
    report = run_gate(capsys, 1)
    assert report["summary"]["faithfulness"] == 1
    assert "GOLD-005 missing or failed grade" in report["gate"]["failures"]


@pytest.mark.parametrize(
    "args", [["--case", "GOLD-005"], ["--k", "5"], ["--live-agent"]]
)
def test_gate_refuses_incomparable_runs(args):
    with pytest.raises(SystemExit) as exc:
        eval_cli.main(["--gate", *args])
    assert exc.value.code == 2
