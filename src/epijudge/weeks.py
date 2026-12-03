"""Отбор недель для набора отчётов.

В статье об AI4Epi взяты 32 случайные недели. Мы отбираем недели
стратифицированно — по фазам эпидсезона, — чтобы в наборе гарантированно
были разные ситуации: межсезонье, подъём, пик, спад и края сезона,
где на прошлой неделе был ноль (там срабатывает ошибка «процент от нуля»).
"""

from __future__ import annotations

import pandas as pd

from epijudge.data import season_label

# (название фазы, сторона от пика, доля от пика)
PHASE_TARGETS: list[tuple[str, str, float]] = [
    ("early_low", "before", 0.10),
    ("rise_mid", "before", 0.50),
    ("rise_late", "before", 0.80),
    ("peak", "peak", 1.00),
    ("decline_early", "after", 0.70),
    ("decline_mid", "after", 0.35),
    ("tail_low", "after", 0.10),
]

SEASON_FIRST_WEEK = 40
SEASON_LAST_WEEK = 18


def _season_window(df: pd.DataFrame, season: str) -> pd.DataFrame:
    """Недели сезона с 40-й по 18-ю следующего года."""

    in_season = df["season"].eq(season) & (
        (df["iso_week"] >= SEASON_FIRST_WEEK) | (df["iso_week"] <= SEASON_LAST_WEEK)
    )
    return df[in_season]


def select_weeks(df: pd.DataFrame, seasons: list[str], extra_dates: list[str] | None = None) -> pd.DataFrame:
    """Вернуть таблицу отобранных недель с фазой сезона и признаком нулевой прошлой недели."""

    data = df.copy()
    data["season"] = [season_label(y, w) for y, w in zip(data["iso_year"], data["iso_week"])]
    data["prev_value"] = data["inc_per_10k"].shift(1)

    rows: list[dict] = []
    for season in seasons:
        win = _season_window(data, season)
        win = win[win["inc_per_10k"] > 0]  # отчёт по неделе с нулевой заболеваемостью малоинформативен
        if win.empty:
            continue
        peak_idx = win["inc_per_10k"].idxmax()
        peak_value = float(win.loc[peak_idx, "inc_per_10k"])
        used: set[int] = set()
        for phase, side, share in PHASE_TARGETS:
            if side == "peak":
                candidates = win.loc[[peak_idx]]
            elif side == "before":
                candidates = win[win.index < peak_idx]
            else:
                candidates = win[win.index > peak_idx]
            candidates = candidates[~candidates.index.isin(used)]
            if candidates.empty:
                continue
            idx = (candidates["inc_per_10k"] - share * peak_value).abs().idxmin()
            used.add(idx)
            rows.append({"idx": idx, "season": season, "phase": phase})

        # Край сезона с нулём на прошлой неделе — ровно там система считает «+100% от нуля».
        zero_prev = win[(win["prev_value"] <= 0) & (~win.index.isin(used))]
        if not zero_prev.empty:
            idx = zero_prev.index[-1]
            used.add(idx)
            rows.append({"idx": idx, "season": season, "phase": "after_zero_week"})

    for date in extra_dates or []:
        match = data.index[data["datetime"] == pd.Timestamp(date)]
        if len(match) and match[0] not in {row["idx"] for row in rows}:
            rows.append({"idx": match[0], "season": data.loc[match[0], "season"], "phase": "paper_example"})

    out = pd.DataFrame(rows)
    out = out.join(data[["datetime", "iso_year", "iso_week", "inc_per_10k", "prev_value"]], on="idx")
    out["origin_date"] = out["datetime"].dt.date.astype(str)
    out["week_id"] = [f"{y}-W{w:02d}" for y, w in zip(out["iso_year"], out["iso_week"])]
    out["prev_is_zero"] = out["prev_value"] <= 0
    cols = ["week_id", "origin_date", "season", "phase", "inc_per_10k", "prev_value", "prev_is_zero"]
    return out.sort_values("origin_date")[cols].reset_index(drop=True)
