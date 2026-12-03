"""Работа с отчётом AI4Epi (bulletin JSON) как с набором текстовых полей.

Отчёт AI4Epi хранит текст в bulletin["sections"][section_id][field] —
например, sections["forecast_risks"]["uncertainty_text"]. Генератор ошибок и
наш метод работают на уровне таких полей: «раздел + поле» — адрес ошибки.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Iterator

# Поля разделов по умолчанию (ai4epi/core/sections.py, build_default_registry)
SECTION_FIELDS: dict[str, list[str]] = {
    "current_situation": ["paragraph_situation", "paragraph_forecast_brief"],
    "epidemic_wave_comparison": ["comparison_text"],
    "age_group_season_overview": ["overview_text"],
    "forecast_risks": ["point_forecast_text", "uncertainty_text", "risk_assessment"],
    "shap_interpretation": ["short_term_factors", "long_term_factors", "overall_insight"],
    "model_quality": ["quality_summary", "limitations_text"],
    "model_description": ["description_text"],
}


def load_bulletin(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_bulletin(bulletin: dict[str, Any], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(bulletin, ensure_ascii=False, indent=2), encoding="utf-8")


def iter_fields(bulletin: dict[str, Any]) -> Iterator[tuple[str, str, str]]:
    """Пройти по всем текстовым полям: (section_id, field, text)."""

    for section_id, content in bulletin.get("sections", {}).items():
        if not isinstance(content, dict):
            continue
        for field, value in content.items():
            if isinstance(value, str) and value.strip():
                yield section_id, field, value


def get_field(bulletin: dict[str, Any], section_id: str, field: str) -> str | None:
    value = bulletin.get("sections", {}).get(section_id, {}).get(field)
    return value if isinstance(value, str) else None


def with_field(bulletin: dict[str, Any], section_id: str, field: str, text: str) -> dict[str, Any]:
    """Копия отчёта с заменённым полем; исходный отчёт не меняется."""

    out = copy.deepcopy(bulletin)
    out["sections"][section_id][field] = text
    out.get("traces_by_section", {}).pop(section_id, None)  # следы генерации к копии не относятся
    return out


# ---------- сборка отчёта из PDF статьи (для отладки и корпуса настоящих ошибок) ----------

_PDF_SECTIONS = {
    "Текущая ситуация": ("current_situation", None),
    "Сравнение трёх последних эпидемических волн": ("epidemic_wave_comparison", None),
    "Прогноз и оценка рисков": (
        "forecast_risks",
        {"Точечный прогноз": "point_forecast_text", "Неопределённость прогноза": "uncertainty_text", "Оценка рисков": "risk_assessment"},
    ),
    "Интерпретация модели (SHAP)": (
        "shap_interpretation",
        {"Краткосрочные факторы (1 неделя)": "short_term_factors", "Долгосрочные факторы (4 недели)": "long_term_factors", "Общий вывод": "overall_insight"},
    ),
    "Качество модели и ограничения": (
        "model_quality",
        {"Качество на тестовой выборке": "quality_summary", "Ограничения модели": "limitations_text"},
    ),
    "Описание модели": ("model_description", None),
}


def _drop_captions(text: str) -> str:
    """Убрать подписи к рисункам: строка «Рис. N.» и её перенос до пустой строки или заголовка."""

    kept: list[str] = []
    in_caption = False
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("Рис."):
            in_caption = True
            continue
        if in_caption and stripped and not re.match(r"\d\.\s", stripped):
            continue
        in_caption = False
        kept.append(line)
    return "\n".join(kept)


def bulletin_from_pdf_text(text: str) -> dict[str, Any]:
    """Восстановить структуру bulletin из текста PDF-отчёта AI4Epi.

    Подписи к рисункам и таблицы (их рисует код) отбрасываются: остаётся
    только текст, написанный моделью. Разбиение текущей ситуации на два
    абзаца приблизительное — по фразе о прогнозе.
    """

    text = _drop_captions(text)
    flat = re.sub(r"[ \t]*\n[ \t]*", " ", text)
    heads = list(re.finditer(r"\s(\d)\.\s(" + "|".join(map(re.escape, _PDF_SECTIONS)) + r")", flat))
    sections: dict[str, dict[str, str]] = {}
    for i, head in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(flat)
        nxt = re.search(r"\s\d\.\s[А-ЯЁ]", flat[head.end():end])
        body = flat[head.end(): head.end() + nxt.start()] if nxt else flat[head.end():end]
        body = re.sub(r"Рис\.\s*\d+\.[^.]*\.(\s*Показаны[^.]*\.)?", " ", body)
        body = re.split(r"\s(?:Горизонт MAE|Горизонт Дата|Группа Случаи)", body)[0]
        section_id, subfields = _PDF_SECTIONS[head.group(2)]
        if subfields is None:
            if section_id == "current_situation":
                parts = re.split(r"(?=Прогноз на (?:четыре|4)|Прогноз на ближайш)", body.strip(), maxsplit=1)
                sections[section_id] = {
                    "paragraph_situation": parts[0].strip(),
                    "paragraph_forecast_brief": parts[1].strip() if len(parts) > 1 else "",
                }
            else:
                field = SECTION_FIELDS[section_id][0]
                sections[section_id] = {field: body.strip()}
            continue
        pattern = "(" + "|".join(map(re.escape, subfields)) + ")"
        chunks = re.split(pattern, body)
        content: dict[str, str] = {}
        for title, chunk in zip(chunks[1::2], chunks[2::2]):
            content[subfields[title]] = chunk.strip()
        sections[section_id] = content

    week = re.search(r"за (\d+) неделю (\d{4})", flat)
    return {
        "metadata": {
            "iso_week": int(week.group(1)) if week else None,
            "iso_year": int(week.group(2)) if week else None,
            "source": "paper_pdf",
        },
        "sections": sections,
    }
