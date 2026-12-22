"""Exercise both grading requests with synthetic responses and no network."""

import json

import httpx
import pytest
import respx

from enterprise_rag_assistant.answer_judge import (
    AnswerGrade,
    SupportGrade,
    summarize_grades,
)
from enterprise_rag_assistant.eval_cli import main

ENDPOINT = "https://judge.example/v1beta/models/grader:generateContent"


def reply(grade: dict[str, object], finish: str = "STOP") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "finishReason": finish,
                    "content": {"parts": [{"text": json.dumps(grade)}]},
                }
            ]
        },
    )


@pytest.fixture
def judge_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_GEMINI_API_KEY", "fake-test-key")
    monkeypatch.setenv("RAG_GEMINI_API_BASE_URL", "https://judge.example/v1beta")


ARGS = ["--live-judge", "--judge-model", "grader", "--case", "GOLD-005", "--json"]


@respx.mock
def test_supported_but_incomplete(
    judge_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    route = respx.post(ENDPOINT).mock(
        side_effect=[
            reply({"verdict": "supported", "reason": "Extracts match the policy."}),
            reply({"relevant": False, "complete": False, "reason": "No thresholds."}),
        ]
    )
    assert main(ARGS) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["model"] == "offline-rule-agent-v1"
    assert report["judge_model"] == "grader"
    assert report["summary"]["faithfulness"] == 1.0
    assert report["summary"]["completeness"] == 0.0
    assert report["summary"]["mean_recall_at_k"] == 1.0
    assert route.call_count == 2
    prompts = []
    for call in route.calls:
        body = json.loads(call.request.content)
        assert "tools" not in body
        assert body["generationConfig"]["responseJsonSchema"]["type"] == "object"
        prompts.append(json.loads(body["contents"][0]["parts"][0]["text"]))
    evidence, task = prompts
    assert set(evidence) == {"question", "answer", "evidence"}
    assert "90 calendar days" in json.dumps(evidence["evidence"])
    assert "90 calendar days" not in evidence["answer"]
    assert "evidence" not in task
    assert "90 calendar days" in task["grading_key"]["reference_answer"]


@pytest.mark.parametrize(
    "invalid",
    [
        reply({"verdict": "supported", "reason": "cut off"}, "MAX_TOKENS"),
        reply({"verdict": "maybe", "reason": "invalid"}),
        httpx.Response(403, text="private provider error"),
    ],
)
@respx.mock
def test_bad_grade_does_not_turn_into_a_score(
    judge_env: None, capsys: pytest.CaptureFixture[str], invalid: httpx.Response
) -> None:
    respx.post(ENDPOINT).mock(
        side_effect=[
            invalid,
            reply({"relevant": True, "complete": False, "reason": "Partial."}),
        ]
    )
    assert main(ARGS) == 1
    output = capsys.readouterr().out
    assert "private provider error" not in output
    summary = json.loads(output)["summary"]
    assert summary["cases_with_judge_errors"] == 1
    assert summary["faithfulness"] is None
    assert summary["relevance"] == 1.0


def test_no_claims_is_not_a_faithfulness_pass() -> None:
    grades = [
        AnswerGrade(case_id="a", support=SupportGrade(verdict="no_claims", reason="Q")),
        AnswerGrade(
            case_id="b", support=SupportGrade(verdict="unsupported", reason="X")
        ),
    ]
    assert summarize_grades(grades[:1])["faithfulness"] is None
    assert summarize_grades(grades)["faithfulness"] == 0
    assert summarize_grades(grades)["checkable_answers"] == 1


@respx.mock
def test_agent_outage_has_no_verifiable_fallback_passages(
    judge_env: None, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_LLM_MODEL", "writer")
    respx.post("https://judge.example/v1beta/models/writer:generateContent").mock(
        return_value=httpx.Response(403)
    )
    route = respx.post(ENDPOINT).mock(
        return_value=reply(
            {"relevant": False, "complete": False, "reason": "No thresholds."}
        )
    )
    assert main([*ARGS, "--live-agent"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert route.call_count == 1
    assert report["fallback_cases"] == ["GOLD-005"]
    assert report["summary"]["faithfulness"] is None
    assert report["grades"][0]["errors"] == ["SupportGrade: missing fallback evidence"]


def test_calibration_requires_blind_labels(capsys: pytest.CaptureFixture[str]) -> None:
    from enterprise_rag_assistant.judge_calibration import main as calibrate

    assert calibrate([]) == 0
    output = capsys.readouterr().out
    assert "45 days or more" in output and "over 45 days" in output
    assert "Judge:" not in output and "literal phrases" not in output
    with pytest.raises(SystemExit, match="2"):
        calibrate(["--live-judge"])
    with pytest.raises(SystemExit, match="2"):
        calibrate(["--labels", "YYY", "Y!", "NNN"])


@respx.mock
def test_calibration_keeps_labels_private_and_counts_errors(
    judge_env: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from enterprise_rag_assistant.judge_calibration import main as calibrate

    monkeypatch.setenv("RAG_LLM_MODEL", "grader")
    route = respx.post(ENDPOINT).mock(
        side_effect=[
            reply({"verdict": "supported", "reason": "Supported."}),
            reply({"relevant": True, "complete": False, "reason": "Partial."}),
            reply({"verdict": "supported", "reason": "Misread threshold."}),
            reply({"relevant": True, "complete": True, "reason": "False pass."}),
            httpx.Response(403),
            reply({"relevant": False, "complete": True, "reason": "False failure."}),
        ]
    )
    assert calibrate(["--labels", "YYN", "NYN", "YYY", "--live-judge"]) == 1
    output = capsys.readouterr().out
    assert (
        "support: 1/2 agree, 1 false passes, 0 false failures, 0 no claims, 1 missing"
        in output
    )
    assert "relevance: 2/3 agree, 0 false passes, 1 false failures" in output
    assert "completeness: 2/3 agree, 1 false passes" in output
    assert output.count("literal phrases: 2/3") == 2
    assert route.call_count == 6
    prompts = [
        json.loads(json.loads(call.request.content)["contents"][0]["parts"][0]["text"])
        for call in route.calls
    ]
    assert prompts[0]["evidence"] == prompts[2]["evidence"] == prompts[4]["evidence"]
    assert len({p["answer"] for p in prompts}) == 3
    for i, prompt in enumerate(prompts):
        assert set(prompt) == {
            "question",
            "answer",
            "grading_key" if i % 2 else "evidence",
        }
