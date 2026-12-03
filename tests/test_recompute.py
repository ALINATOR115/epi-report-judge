"""Тесты независимого пересчёта."""

from __future__ import annotations

import pandas as pd

from epijudge.recompute import audit_context, relative_change_pct, shape_code


def series(values):
    dates = pd.date_range("2025-01-06", periods=len(values), freq="7D")
    return pd.DataFrame({"datetime": dates, "inc_per_10k": values})


def ctx_for(s, change_pct, point, shape):
    return {
        "origin": {"origin_date": str(s["datetime"].iloc[-1].date())},
        "current_situation": {"change_pct": change_pct},
        "forecast": {"horizons": [{"point_forecast": v} for v in point], "semantic": {"shape_code": shape}},
    }


def test_relative_change_from_zero_is_undefined():
    assert relative_change_pct(1.9, 0.0) is None
    assert relative_change_pct(0.0, 0.0) == 0.0
    assert round(relative_change_pct(2.639, 2.446), 1) == 7.9


def test_shape_codes():
    assert shape_code([3.0, 2.0, 1.0, 1.5]) == "fall_then_rise"
    assert shape_code([1.0, 1.2, 1.5]) == "increase"
    assert shape_code([1.0, 1.01, 1.02]) == "stable"


def test_percent_from_zero_detected():
    s = series([0.5, 0.0, 1.9])
    findings = audit_context(ctx_for(s, 100.0, [2.0, 2.2, 2.5, 2.8], "increase"), s)
    assert [f.error_type for f in findings] == ["percent_from_zero"]


def test_shape_without_current_detected():
    # Текущее 3.0, прогноз 1.0→1.6 растёт сам по себе, но от текущей недели сначала падение
    s = series([2.5, 2.8, 3.0])
    findings = audit_context(ctx_for(s, 7.1, [1.0, 1.2, 1.4, 1.6], "increase"), s)
    assert [f.error_type for f in findings] == ["shape_without_current"]
    assert findings[0].recomputed_value == "fall_then_rise"


def test_clean_context_has_no_findings():
    s = series([2.0, 2.4, 2.6])
    assert audit_context(ctx_for(s, 8.3, [2.8, 3.0, 3.3, 3.6], "increase"), s) == []
