"""Независимый пересчёт выводов AI4Epi по исходному ряду: ошибки промежуточных расчётов.

Штатный судья фактов сверяет текст с контекстом (GlobalContext). Если ошибка
уже сидит в контексте, текст, честно её пересказавший, получит «подтверждено».
Поэтому здесь мы не вызываем код AI4Epi, а заново считаем те же величины
по исходному недельному ряду и сравниваем с контекстом.

Найденные типы (см. docs/02_error_taxonomy.md, класс «Расчёт»):
  C1 percent_from_zero      — изменение за неделю от нулевой базы записано как ±100%;
  C2 shape_without_current  — форма прогноза посчитана без текущей недели.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import pandas as pd

FLAT_THRESHOLD_PCT = 5.0  # тот же порог, что в AI4Epi (ContextBuildConfig), чтобы сравнение было честным


@dataclass(frozen=True)
class CalcFinding:
    error_type: str
    context_path: str
    system_value: Any
    recomputed_value: Any
    explanation: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def relative_change_pct(current: float, previous: float) -> float | None:
    """Относительное изменение; None, если база нулевая и изменение не определено."""

    if previous == 0:
        return None if current != 0 else 0.0
    return 100.0 * (current - previous) / abs(previous)


def step_directions(values: Sequence[float], threshold_pct: float = FLAT_THRESHOLD_PCT) -> list[str]:
    """Направление каждого шага: increase / decrease / stable / undefined (шаг от нуля вверх)."""

    out = []
    for prev, curr in zip(values[:-1], values[1:]):
        change = relative_change_pct(curr, prev)
        if change is None:
            out.append("increase")  # от нуля вверх — рост, хотя процент не определён
        elif change >= threshold_pct:
            out.append("increase")
        elif change <= -threshold_pct:
            out.append("decrease")
        else:
            out.append("stable")
    return out


def shape_code(values: Sequence[float], threshold_pct: float = FLAT_THRESHOLD_PCT) -> str:
    """Форма траектории в тех же кодах, что у AI4Epi: increase, decrease, fall_then_rise, ..."""

    moves = [d for d in step_directions(values, threshold_pct) if d != "stable"]
    if not moves:
        return "stable"
    if all(m == "increase" for m in moves):
        return "increase"
    if all(m == "decrease" for m in moves):
        return "decrease"
    compressed: list[str] = []
    for move in moves:
        if not compressed or compressed[-1] != move:
            compressed.append(move)
    if compressed == ["increase", "decrease"]:
        return "rise_then_fall"
    if compressed == ["decrease", "increase"]:
        return "fall_then_rise"
    return "mixed"


def audit_context(ctx: dict[str, Any], series: pd.DataFrame) -> list[CalcFinding]:
    """Сверить контекст недели с исходным рядом (колонки datetime, inc_per_10k)."""

    findings: list[CalcFinding] = []
    origin = pd.Timestamp(ctx["origin"]["origin_date"])
    history = series[series["datetime"] <= origin].sort_values("datetime")
    current = float(history["inc_per_10k"].iloc[-1])
    previous = float(history["inc_per_10k"].iloc[-2])

    # C1: изменение за неделю от нулевой базы
    system_change = ctx.get("current_situation", {}).get("change_pct")
    true_change = relative_change_pct(current, previous)
    if true_change is None and system_change is not None:
        findings.append(CalcFinding(
            "percent_from_zero", "current_situation.change_pct", system_change, None,
            f"На прошлой неделе было 0, сейчас {current:.3f}: относительное изменение не определено, "
            f"а система записала {system_change:+g}%. Текст «вырос на {abs(system_change):g}%» будет ложным.",
        ))

    # C2: форма прогноза с учётом текущей недели
    point = [h["point_forecast"] for h in ctx.get("forecast", {}).get("horizons", [])]
    system_shape = ctx.get("forecast", {}).get("semantic", {}).get("shape_code")
    if point and system_shape:
        with_current = shape_code([round(current, 3), *point])
        if with_current != system_shape:
            findings.append(CalcFinding(
                "shape_without_current", "forecast.semantic.shape_code", system_shape, with_current,
                f"Форма посчитана только по прогнозу {point}; если начать с текущего значения "
                f"{current:.3f}, траектория — {with_current}, а не {system_shape}.",
            ))
    return findings
