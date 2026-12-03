"""Скачать датасет и отобрать недели для набора отчётов.

Пример:
    python scripts/select_weeks.py --out data/weeks.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

from epijudge.data import DEFAULT_DATASET_PATH, download_dataset, load_dataset
from epijudge.weeks import select_weeks

DEFAULT_SEASONS = ["2023-2024", "2024-2025", "2025-2026"]
PAPER_WEEK = "2026-04-13"  # неделя 16 2026 года — пример из статьи об AI4Epi


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--seasons", nargs="+", default=DEFAULT_SEASONS)
    parser.add_argument("--out", type=Path, default=Path("data/weeks.csv"))
    args = parser.parse_args()

    df = load_dataset(download_dataset(args.dataset))
    weeks = select_weeks(df, args.seasons, extra_dates=[PAPER_WEEK])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    weeks.to_csv(args.out, index=False)
    print(weeks.to_string(index=False))
    print(f"\nОтобрано недель: {len(weeks)} → {args.out}")


if __name__ == "__main__":
    main()
