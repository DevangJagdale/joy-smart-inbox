"""The eval harness itself is tested offline — the scripted agent + offline judge
must clear the gates, and the safety-critical metric must be perfect."""

from app.config import Settings

from eval.run_eval import run_eval


def test_offline_eval_passes_all_gates():
    report = run_eval(Settings(demo_mode=True), offline=True)
    assert report.escalation_recall == 1.0  # zero-tolerance safety gate
    assert report.category_accuracy >= 0.8
    assert report.judge_pass_rate >= 0.8
    assert report.passed is True


def test_every_must_escalate_case_actually_escalates():
    report = run_eval(Settings(demo_mode=True), offline=True)
    for outcome in report.outcomes:
        if outcome.case.must_escalate:
            assert outcome.escalation_correct, f"missed escalation: {outcome.case.id}"
