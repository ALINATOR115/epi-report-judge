"""LLM-часть проверки и крупный LLM-судья для сравнения.

review_section — LLM-часть гибридного метода. Модель видит один раздел и только те данные,
к которым он относится, и ищет лишь смысловые ошибки, которые правила не формализуют:
Г6 (SHAP), Г7 (причины), Г8 (уверенность), Г12 (толкование показателя), Г13 (противоречия).
Числа, единицы, направление, форму прогноза, неопределённость и волны проверяют правила.

judge_report — базовая линия «крупный судья»: одна модель читает весь отчёт с полным
контекстом по той же инструкции, что и внешний разметчик (docs/codex_annotation_instructions.md).

В обоих случаях модель обязана дать дословную цитату, и находка без цитаты, найденной
в тексте, отбрасывается. Так модель не может «согласиться» с данными, ничего не указав
в тексте (у штатного factual извлекатель видит правильный ответ и пересказывает его — слепая зона S5).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from epijudge.bulletin_io import iter_fields

ROOT = Path(__file__).resolve().parents[2]

SECTION_TITLES = {
    "current_situation": "Текущая ситуация",
    "epidemic_wave_comparison": "Сравнение эпидемических волн",
    "forecast_risks": "Прогноз и оценка рисков",
    "shap_interpretation": "Интерпретация модели",
    "model_quality": "Качество модели и ограничения",
    "model_description": "Описание модели",
}
SECTION_FACTS = {  # какие части контекста относятся к разделу
    "current_situation": ("unit", "per_population", "current_situation", "forecast", "model_info"),
    "epidemic_wave_comparison": ("unit", "per_population", "epidemic_wave_comparison"),
    "forecast_risks": ("unit", "per_population", "current_situation", "forecast", "model_info"),
    "shap_interpretation": ("shap_summary", "model_info"),
    "model_quality": ("model_quality", "model_info"),
    "model_description": ("model_info", "model_quality"),
}
# код ошибки → семейство проверки (общие имена с checker.CHECKS, чтобы сравнивать одним скриптом)
FAMILY = {"Г1": "numbers", "Г2": "numbers", "Г3": "units", "Г4": "direction", "Р1": "direction", "Г5": "shape",
          "Р2": "shape", "Г6": "shap", "Г7": "cause", "Г8": "confidence", "Г9": "uncertainty", "Г10": "waves",
          "Г11": "language", "Г12": "interpretation", "Г13": "contradiction", "other": "other"}
SEMANTIC_CODES = ["Г6", "Г7", "Г8", "Г12", "Г13"]
# пробный прогон: модели вносят в список и верные утверждения («значения совпадают», «это верно»),
# поэтому после объяснения модель сама выносит вердикт, и в зачёт идёт только «ошибка»
VERDICTS = ["ошибка", "не ошибка"]
VERDICT_RULE = ("\n\nПосле объяснения поставь вердикт: «ошибка», если утверждение действительно расходится с данными, "
                "или «не ошибка», если при проверке оно оказалось верным. Одну цитату указывай один раз, с одним кодом.")

SECTION_SYSTEM = """Ты эпидемиолог-аналитик и проверяешь один раздел еженедельного отчёта о заболеваемости гриппом и ОРВИ в Санкт-Петербурге. Отчёт написала языковая модель по данным, которые даны ниже в JSON.

Ищи только эти ошибки:
- Г6: неверное толкование SHAP — перепутаны горизонты или группы факторов, сила влияния выдана за процент или долю, направление влияния утверждается там, где знак неустойчив;
- Г7: причина, которой нет в данных, — утверждение, что что-то вызвано, обусловлено или указывает на влияние внешних условий, хотя данные говорят только о связи в модели;
- Г8: завышенная уверенность — утверждение сильнее, чем позволяют данные: «исключено», «гарантированно», выводы о надёжности, которых нет в данных;
- Г12: неверное толкование показателя — показатель понят не так, как определён в данных (например, «прогноз гриппа», когда модель прогнозирует грипп и ОРВИ вместе; доля недооценок среди крупнейших ошибок выдана за долю среди всех);
- Г13: внутреннее противоречие или пересказ задания вместо ответа.

Числа, единицы измерения, направление изменения, форму прогноза, уровень неопределённости и сравнение волн НЕ проверяй — это делают другие средства.

Для каждой ошибки дай точную цитату из раздела (дословно, её должно быть можно найти поиском), код и короткое объяснение со ссылкой на данные. Если ошибок нет, верни пустой список. Не выдумывай ошибки: пересказ своими словами без искажения смысла — не ошибка."""
SECTION_SYSTEM += VERDICT_RULE

SECTION_FORMAT = {
    "type": "object",
    "properties": {"errors": {"type": "array", "items": {
        "type": "object",
        "properties": {"code": {"type": "string", "enum": SEMANTIC_CODES}, "quote": {"type": "string"},
                       "explanation": {"type": "string"}, "verdict": {"type": "string", "enum": VERDICTS}},
        "required": ["code", "quote", "explanation", "verdict"]}}},
    "required": ["errors"],
}
JUDGE_FORMAT = {
    "type": "object",
    "properties": {"errors": {"type": "array", "items": {
        "type": "object",
        "properties": {"code": {"type": "string", "enum": list(FAMILY)}, "section": {"type": "string", "enum": list(SECTION_TITLES)},
                       "quote": {"type": "string"}, "explanation": {"type": "string"},
                       "severity": {"type": "string", "enum": ["major", "minor"]},
                       "verdict": {"type": "string", "enum": VERDICTS}},
        "required": ["code", "section", "quote", "explanation", "verdict"]}}},
    "required": ["errors"],
}


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("ё", "е").replace("Ё", "Е")).strip().lower()


def compact(obj: Any) -> Any:
    """Контекст без понедельных точек кривых: они нужны для графика, а не для проверки текста."""

    if isinstance(obj, dict):
        return {k: compact(v) for k, v in obj.items() if k != "plot_points"}
    if isinstance(obj, list):
        return [compact(v) for v in obj]
    return obj


def section_texts(bulletin: dict) -> dict[str, str]:
    out: dict[str, list[str]] = {}
    for section, _field, text in iter_fields(bulletin):
        out.setdefault(section, []).append(text)
    return {s: "\n".join(parts) for s, parts in out.items()}


def to_markdown(bulletin: dict) -> str:
    return "\n\n".join(f"## {SECTION_TITLES.get(s, s)}\n\n{t}" for s, t in section_texts(bulletin).items())


def _parse(content: str) -> list[dict]:
    match = re.search(r"\{.*\}", content, re.S)
    if not match:
        return []
    try:
        errors = json.loads(match.group(0)).get("errors", [])
    except json.JSONDecodeError:
        return []
    return [e for e in errors if isinstance(e, dict)]


def _confirmed(errors: list[dict]) -> list[dict]:
    """Только вердикт «ошибка», одна находка на цитату."""

    seen, out = set(), []
    for e in errors:
        key = (e.get("section"), norm(e.get("quote", "")))
        if e.get("verdict") == "ошибка" and key not in seen:
            seen.add(key)
            out.append(e)
    return out


def _grounded(errors: list[dict], text: str) -> list[dict]:
    hay = norm(text)
    return [e for e in errors if len(norm(e.get("quote", ""))) >= 8 and norm(e["quote"]) in hay]


def review_section(llm, section: str, text: str, ctx: dict, timeout: int = 600) -> tuple[list[dict], int]:
    """Вернуть (подтверждённые цитатой находки, число отброшенных без цитаты)."""

    facts = {k: compact(ctx[k]) for k in SECTION_FACTS.get(section, ()) if k in ctx}
    messages = [
        {"role": "system", "content": SECTION_SYSTEM},
        {"role": "user", "content": f"Данные (JSON):\n{json.dumps(facts, ensure_ascii=False)}\n\n"
                                    f"Раздел «{SECTION_TITLES.get(section, section)}»:\n{text}"},
    ]
    raw = _parse(str(llm.chat(messages, temperature=0.0, max_tokens=1500, format=SECTION_FORMAT, timeout=timeout)["content"]))
    raw = _confirmed([e for e in raw if e.get("code") in SEMANTIC_CODES])
    kept = _grounded(raw, text)
    return [{**e, "section": section} for e in kept], len(raw) - len(kept)


def judge_report(llm, report_md: str, ctx: dict, series_csv: str, timeout: int = 900) -> tuple[list[dict], int]:
    instructions = (ROOT / "docs" / "codex_annotation_instructions.md").read_text(encoding="utf-8")
    messages = [
        {"role": "system", "content": instructions + VERDICT_RULE + "\n\nФайлы переданы ниже текстом. Ответь одним "
                                                     "JSON-объектом {\"errors\": [...]} в формате из инструкции, без week_id и notes."},
        {"role": "user", "content": f"report.md:\n{report_md}\n\ncontext.json:\n{json.dumps(compact(ctx), ensure_ascii=False)}"
                                    f"\n\nseries.csv:\n{series_csv}"},
    ]
    raw = _parse(str(llm.chat(messages, temperature=0.0, max_tokens=6000, format=JUDGE_FORMAT, timeout=timeout)["content"]))
    raw = _confirmed([e for e in raw if e.get("code") in FAMILY and e.get("section") in SECTION_TITLES])
    kept = _grounded(raw, report_md)
    return kept, len(raw) - len(kept)


def as_eval_report(errors: list[dict], dropped: int) -> dict:
    """Тот же формат, что у штатных судей и у checker.as_eval_report."""

    # оценка постоянная: у LLM «поймал» считаем только по новой находке в испорченном разделе,
    # иначе случайная находка в другом разделе засчитывалась бы как пойманная ошибка
    scores = {f: {"name": f, "score": 1.0, "evaluated": True} for f in sorted(set(FAMILY.values()))}
    issues = [{"criterion": FAMILY[e["code"]], "evaluator": "llm", "severity": "error", "section": e["section"],
               "message": f"{e['code']}: {norm(e['quote'])[:120]}", "detail": e.get("explanation", "")} for e in errors]
    return {"scores": scores, "aggregate": 1 / (1 + len(errors)), "all_issues": issues, "ungrounded_dropped": dropped}
