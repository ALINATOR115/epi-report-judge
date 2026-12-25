"""Тесты генератора ошибок на маленьком искусственном отчёте."""

from __future__ import annotations

import pytest

from epijudge.bulletin_io import get_field
from epijudge.corruption import ERROR_TYPES, corrupt, corrupt_all

CTX = {
    "current_situation": {"current_value": 2.639, "previous_value": 2.446, "semantic": {"direction_code": "increase"}},
    "forecast": {
        "horizons": [
            {"horizon_weeks": 1, "point_forecast": 1.66},
            {"horizon_weeks": 2, "point_forecast": 1.2},
            {"horizon_weeks": 3, "point_forecast": 1.125},
            {"horizon_weeks": 4, "point_forecast": 1.805},
        ],
        "semantic": {"shape_code": "fall_then_rise"},
    },
}

BULLETIN = {
    "metadata": {"iso_week": 16, "iso_year": 2026},
    "sections": {
        "current_situation": {
            "paragraph_situation": "Заболеваемость составила 2,639 на 10 тыс. населения, что на 7,9% выше уровня предыдущей недели. За четыре недели наблюдается рост с колебаниями.",
            "paragraph_forecast_brief": "Прогноз предполагает временное снижение с последующим ростом: до 1,1 на 3-й неделе и 1,8 на 4-й.",
        },
        "epidemic_wave_comparison": {
            "comparison_text": "Пик последней волны (34,8) ниже пика сезона 2023–2024 и выше пика сезона 2024–2025.",
        },
        "forecast_risks": {
            "point_forecast_text": "Ожидается снижение до 1,66 через неделю и 1,125 на третьей неделе, затем рост до 1,805.",
            "uncertainty_text": "Прогнозный интервал характеризуется очень высокой неопределённостью.",
            "risk_assessment": "Риск оценивается как умеренный.",
        },
        "shap_interpretation": {
            "short_term_factors": "Доминируют лаговые признаки.",
            "long_term_factors": "Доминируют сезонные признаки.",
            "overall_insight": "На коротком горизонте важны лаговые признаки, на длинном — сезонные.",
        },
        "model_quality": {"quality_summary": "MAE 2.788, R² 0.692.", "limitations_text": "Ошибки выше в декабре."},
        "model_description": {"description_text": "Градиентный бустинг, калибровка с 2011 года."},
    },
}


def changed_fields(original: dict, corrupted: dict) -> list[tuple[str, str]]:
    out = []
    for section, content in original["sections"].items():
        for field, text in content.items():
            if corrupted["sections"][section][field] != text:
                out.append((section, field))
    return out


@pytest.mark.parametrize("error_type", list(ERROR_TYPES))
def test_each_type_changes_exactly_the_labelled_field(error_type):
    result = corrupt(BULLETIN, CTX, error_type, seed=3)
    assert result is not None, f"{error_type} неприменим к тестовому отчёту"
    assert changed_fields(BULLETIN, result.bulletin) == [(result.label.section, result.label.field)]
    assert result.label.original != result.label.corrupted


def test_original_is_not_mutated():
    before = get_field(BULLETIN, "current_situation", "paragraph_situation")
    corrupt_all(BULLETIN, CTX, seed=1)
    assert get_field(BULLETIN, "current_situation", "paragraph_situation") == before


def test_generation_is_reproducible():
    a = [r.label for r in corrupt_all(BULLETIN, CTX, seed=7)]
    b = [r.label for r in corrupt_all(BULLETIN, CTX, seed=7)]
    assert a == b


def test_number_substitution_keeps_format_and_changes_value():
    result = corrupt(BULLETIN, CTX, "number_substitution", seed=0)
    old, new = result.label.original, result.label.corrupted
    assert ("," in old) == ("," in new)
    assert old.replace(",", ".").count(".") == new.replace(",", ".").count(".")
    assert abs(float(new.replace(",", ".")) / float(old.replace(",", ".")) - 1) >= 0.15


def test_unit_error_targets_unit_phrase():
    result = corrupt(BULLETIN, CTX, "unit_error", seed=0)
    assert "10 тыс" in result.label.original
    assert "1 тыс" in result.label.corrupted


def test_forecast_shape_contradicts_context():
    result = corrupt(BULLETIN, CTX, "forecast_shape", seed=0)
    assert result.label.corrupted == "монотонный рост"


def test_uncertainty_downgrade_keeps_grammar():
    result = corrupt(BULLETIN, CTX, "uncertainty_downgrade", seed=0)
    assert result.label.corrupted == "умеренной"


def test_neutral_format_is_control_and_same_value():
    result = corrupt(BULLETIN, CTX, "neutral_format", seed=0)
    assert result.label.error_class == "control"
    assert float(result.label.original.replace(",", ".")) == float(result.label.corrupted.replace(",", "."))


def test_integer_in_text_is_not_a_fractional_value():
    bulletin = {"sections": {"forecast_risks": {"point_forecast_text": "Рост на горизонте 3 недель до 14,48."}}}
    ctx = {"forecast": {"horizons": [{"horizon_weeks": 3, "point_forecast": 2.79}, {"horizon_weeks": 4, "point_forecast": 14.48}]}}
    result = corrupt(bulletin, ctx, "number_substitution", seed=0)
    assert result.label.original == "14,48"


def test_type_not_applicable_returns_none():
    empty = {"sections": {"model_description": {"description_text": "Текст без чисел."}}}
    assert corrupt(empty, CTX, "wave_comparison_flip") is None
