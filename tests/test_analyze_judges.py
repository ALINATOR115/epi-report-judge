import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("analyze_judges", Path(__file__).parents[1] / "scripts" / "analyze_judges.py")
aj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aj)


def report(score, issues=(), evaluated=True):
    return {
        "scores": {"numeric": {"score": score, "evaluated": evaluated}},
        "all_issues": [{"criterion": "numeric", "section": s, "severity": "error", "message": m} for s, m in issues],
    }


def test_new_issue_only_in_corrupted_section_counts():
    clean = report(0.9, [("a", "old")])
    copy = report(0.9, [("a", "old"), ("b", "new")])
    assert aj.compare(clean, copy, "a")[0]["caught"] is False
    assert aj.compare(clean, copy, "b")[0]["caught"] is True


def test_score_drop_counts_and_failed_judge_does_not():
    assert aj.compare(report(0.9), report(0.8), "a")[0]["caught"] is True
    row = aj.compare(report(0.9), report(0.0, evaluated=False), "a")[0]
    assert row["failed"] and not row["caught"]
