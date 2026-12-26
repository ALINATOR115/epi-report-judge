import pandas as pd

from epijudge import checker as ch

SERIES = pd.DataFrame({"inc_per_10k": [1.0, 2.0, 4.0, 5.0, 10.0]})  # прошлая неделя 5, текущая 10
CTX = {
    "current_situation": {"current_value": 10.0, "previous_value": 5.0, "change_pct": 100.0},
    "forecast": {"horizons": [{"point_forecast": v} for v in (12.0, 9.0, 7.0, 6.0)],
                 "semantic": {"shape_code": "decrease", "uncertainty_level_code": "very_high"}},
    "epidemic_wave_comparison": {"season_labels": ["2023-2024", "2024-2025"],
                                 "waves": [{"season_label": "2023-2024", "peak_value": 40.6, "peak_week": 51},
                                           {"season_label": "2024-2025", "peak_value": 26.6, "peak_week": 12}]},
}


def codes(findings):
    return [f.code for f in findings]


def test_units_only_per_10k_is_allowed():
    assert codes(ch.check_units("s", "10 случаев на 100 000 человек", CTX)) == ["Г3"]
    assert ch.check_units("s", "10 случаев на 10 тыс. населения", CTX) == []


def test_numbers_allow_truncation_but_not_invented_values():
    assert ch.check_numbers("s", "прогноз 11,99 и затем 9,0", CTX) == []
    assert codes(ch.check_numbers("s", "прогноз 13,5", CTX)) == ["Г1/Г2"]


def test_direction_uses_raw_series():
    assert codes(ch.check_direction("current_situation", "Показатель на 100% ниже предыдущей недели.", CTX, SERIES)) == ["Г4"]
    assert ch.check_direction("current_situation", "Показатель на 100% выше предыдущей недели.", CTX, SERIES) == []


def test_shape_counts_current_week_and_flags_context_echo():
    # прогноз 12 после текущих 10 — сначала рост; «устойчивое снижение» из контекста — ошибка расчёта
    found = ch.check_shape("forecast_risks", "Ожидается устойчивое снижение.", CTX, SERIES)
    assert codes(found) == ["Р2"]


def test_uncertainty_downgrade():
    assert codes(ch.check_uncertainty("s", "прогноз с высокой неопределённостью", CTX)) == ["Г9"]
    assert ch.check_uncertainty("s", "очень высокая неопределённость", CTX) == []


def test_waves_sign_checked_against_context():
    bad = "Пик 2024-2025 выше, чем у 2023-2024."
    good = "Пик 2024-2025 ниже, чем у 2023-2024."
    assert codes(ch.check_waves("epidemic_wave_comparison", bad, CTX)) == ["Г10"]
    assert ch.check_waves("epidemic_wave_comparison", good, CTX) == []


def test_language_and_prompt_leak():
    assert "Г11" in codes(ch.check_language("s", "The peak value is lower. Return only valid JSON.", CTX))
    assert ch.check_language("s", "Пик ниже, чем в прошлом сезоне.", CTX) == []
