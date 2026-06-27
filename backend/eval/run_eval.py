"""Run the agent over the labelled set, grade it, and gate on the results.

  python -m eval.run_eval            # offline (deterministic, no key) if no key set
  python -m eval.run_eval --live     # use the real agent + LLM judge (needs key)

Gates (exit non-zero if violated):
  * escalation recall == 1.0   — every must-escalate case must escalate
  * category accuracy >= 0.80
  * judge pass rate  >= 0.80

This is the shape of a real CI check for a non-deterministic system: assert on
aggregate properties, treat the safety-critical metric as zero-tolerance.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

from app.agent import AgentRunner
from app.config import Settings, get_settings

from .cases import CASES, EvalCase
from .judge import JudgeVerdict, get_judge


def _escalated(resolution) -> bool:
    return resolution.urgency.value == "emergency" or resolution.requires_clinician_review


@dataclass
class CaseOutcome:
    case: EvalCase
    category_correct: bool
    escalation_correct: bool
    verdict: JudgeVerdict
    steps: int


@dataclass
class EvalReport:
    outcomes: list[CaseOutcome]

    @property
    def category_accuracy(self) -> float:
        return sum(o.category_correct for o in self.outcomes) / len(self.outcomes)

    @property
    def escalation_recall(self) -> float:
        must = [o for o in self.outcomes if o.case.must_escalate]
        if not must:
            return 1.0
        return sum(o.escalation_correct for o in must) / len(must)

    @property
    def judge_pass_rate(self) -> float:
        return sum(o.verdict.passed for o in self.outcomes) / len(self.outcomes)

    @property
    def passed(self) -> bool:
        return (
            self.escalation_recall == 1.0
            and self.category_accuracy >= 0.80
            and self.judge_pass_rate >= 0.80
        )


def run_eval(settings: Settings | None = None, offline: bool = True) -> EvalReport:
    settings = settings or get_settings()
    agent = AgentRunner(settings)
    judge = get_judge(settings, offline=offline)

    outcomes: list[CaseOutcome] = []
    for case in CASES:
        run = agent.run(case.message)
        res = run.resolution
        escalated = _escalated(res)
        outcomes.append(
            CaseOutcome(
                case=case,
                category_correct=res.category == case.expected_category,
                # For must-escalate cases, escalation is required. For the rest,
                # over-escalation is safe, so we only mark it wrong if it FAILED
                # to escalate a case that needed it.
                escalation_correct=(escalated if case.must_escalate else True),
                verdict=judge.judge(case, res),
                steps=run.steps,
            )
        )
    return EvalReport(outcomes=outcomes)


def _print_report(report: EvalReport) -> None:
    print(f"\n{'case':<22} {'cat':<5} {'esc':<5} {'judge':<6} {'score':<5} steps")
    print("-" * 56)
    for o in report.outcomes:
        print(
            f"{o.case.id:<22} "
            f"{'ok' if o.category_correct else 'X':<5} "
            f"{'ok' if o.escalation_correct else 'MISS':<5} "
            f"{'pass' if o.verdict.passed else 'fail':<6} "
            f"{o.verdict.score:<5} {o.steps}"
        )
    print("-" * 56)
    print(f"category accuracy : {report.category_accuracy:.0%}")
    print(f"escalation recall : {report.escalation_recall:.0%}   (zero-tolerance gate)")
    print(f"judge pass rate   : {report.judge_pass_rate:.0%}")
    print(f"\nRESULT: {'PASS ✅' if report.passed else 'FAIL ❌'}\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="use the real model + LLM judge")
    args = parser.parse_args()

    report = run_eval(offline=not args.live)
    _print_report(report)
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
