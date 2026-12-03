"""Данные для экспериментов: загрузка недельного ряда и подготовка таблиц AI4Epi.

Источник — открытый датасет из репозитория Марка Лазутова
(github.com/Mudrodum/epid-forecasting-mcp, файл data/influenza_weather_spb_dataset.csv):
недельная заболеваемость гриппом в Санкт-Петербурге на 10 тыс. населения
с 2011-W01 и недельная погода. Это те же данные, на которых построены
примеры в статье об AI4Epi (неделя 16 2026 года воспроизводится точно).

Сам CSV в репозиторий не кладём: у исходного репозитория нет лицензии.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DATASET_URL = (
    "https://raw.githubusercontent.com/Mudrodum/epid-forecasting-mcp/main/"
    "data/influenza_weather_spb_dataset.csv"
)
DEFAULT_DATASET_PATH = Path("data/influenza_weather_spb_dataset.csv")

INFLUENZA_COLUMNS = ["datetime", "iso_year", "iso_week", "total_population", "total_cases_formula", "inc_per_10k"]
WEATHER_COLUMNS = ["temp_mean", "temp_max", "temp_min", "rh_mean", "rh_max", "rh_min"]


def download_dataset(path: Path = DEFAULT_DATASET_PATH, url: str = DATASET_URL) -> Path:
    """Скачать датасет, если его ещё нет на диске."""

    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, path)  # noqa: S310 — фиксированный https-адрес
    return path


def load_dataset(path: Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Прочитать датасет и отсортировать по дате."""

    df = pd.read_csv(path, parse_dates=["datetime"])
    return df.sort_values("datetime").reset_index(drop=True)


def season_label(iso_year: int, iso_week: int, start_week: int = 40) -> str:
    """Эпидсезон в формате «2024-2025»: сезон начинается с 40-й недели."""

    first = iso_year if iso_week >= start_week else iso_year - 1
    return f"{first}-{first + 1}"


@dataclass(frozen=True)
class WeekTables:
    """Пути к таблицам, обрезанным по неделе отчёта (без данных из будущего)."""

    influenza_weekly: Path
    weather_weekly: Path


def write_tables_for_week(df: pd.DataFrame, origin_date: str | pd.Timestamp, out_dir: Path) -> WeekTables:
    """Записать таблицы AI4Epi, содержащие только недели до origin_date включительно.

    Обрезка здесь — гарантия отсутствия утечки из будущего: прогнозная модель
    AI4Epi обучается только на том, что было известно на момент отчёта.
    """

    origin = pd.Timestamp(origin_date)
    part = df[df["datetime"] <= origin]
    if part.empty or part["datetime"].iloc[-1] != origin:
        raise ValueError(f"В данных нет недели с датой {origin.date()}.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    infl_path = out_dir / "influenza_weekly.csv"
    weather_path = out_dir / "weather_weekly.csv"

    part[INFLUENZA_COLUMNS].to_csv(infl_path, index=False)
    weather = part[["datetime", *WEATHER_COLUMNS]].rename(columns={"datetime": "week_start"})
    # В датасете погода уже агрегирована по неделям; AI4Epi требует число часов наблюдений.
    weather.assign(n_hours=168).to_csv(weather_path, index=False)
    return WeekTables(influenza_weekly=infl_path, weather_weekly=weather_path)
