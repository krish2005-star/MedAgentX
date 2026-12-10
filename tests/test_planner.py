from unittest.mock import Mock

from app.main import load_sample_cases, main


def test_sample_cases():
    cases = load_sample_cases()
    assert {case["id"] for case in cases} == {"case_001", "case_002", "case_003"}
    assert len(cases) == 3
    assert all(case["type"] and case["patient_case"].strip() for case in cases)


def test_cli_prints_status_and_returns_failure_for_partial_run(monkeypatch, capsys):
    outputs = [
        {"planner_output": None, "specialist_outputs": {}, "metadata": {"status": status},
         "errors": ["Synthetic fixture error"] if status != "complete" else []}
        for status in ("complete", "partial", "complete")
    ]
    run = Mock(side_effect=outputs)
    monkeypatch.setattr("app.main.run_planner", run)
    assert main() == 1
    captured = capsys.readouterr()
    assert "case_003" in captured.out and "Workflow status: partial" in captured.out
    assert captured.err == "Synthetic fixture error\n"
    assert run.call_count == 3
