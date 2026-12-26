import json

from epijudge import llm_review as lr

BULLETIN = {"sections": {"current_situation": {"text": "Прогноз заболеваемости гриппом на 4 недели."},
                         "shap_interpretation": {"text": "Температура вызвана сезоном."}}}


class FakeLLM:
    def __init__(self, errors):
        self.errors = errors

    def chat(self, messages, **kw):
        return {"content": json.dumps({"errors": self.errors}, ensure_ascii=False)}


def test_only_grounded_quotes_are_kept():
    llm = FakeLLM([{"code": "Г12", "quote": "заболеваемости гриппом", "explanation": "грипп и ОРВИ"},
                   {"code": "Г7", "quote": "этой фразы нет в тексте", "explanation": "-"}])
    found, dropped = lr.review_section(llm, "current_situation", BULLETIN["sections"]["current_situation"]["text"], {})
    assert [e["code"] for e in found] == ["Г12"] and dropped == 1


def test_codes_outside_semantic_set_are_ignored():
    llm = FakeLLM([{"code": "Г3", "quote": "заболеваемости гриппом", "explanation": "-"}])
    assert lr.review_section(llm, "current_situation", "Прогноз заболеваемости гриппом", {})[0] == []


def test_eval_report_has_constant_scores_and_family_criteria():
    rep = lr.as_eval_report([{"code": "Г6", "section": "shap_interpretation", "quote": "Температура вызвана", "explanation": ""}], 0)
    assert rep["all_issues"][0]["criterion"] == "shap"
    assert all(s["score"] == 1.0 for s in rep["scores"].values()) and "shap" in rep["scores"]


def test_judge_grounds_against_rendered_report():
    md = lr.to_markdown(BULLETIN)
    llm = FakeLLM([{"code": "Г7", "section": "shap_interpretation", "quote": "Температура вызвана сезоном", "explanation": "-"}])
    found, dropped = lr.judge_report(llm, md, {}, "")
    assert len(found) == 1 and dropped == 0
