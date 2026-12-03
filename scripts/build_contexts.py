"""Посчитать числовую часть AI4Epi (прогноз, SHAP, волны, контекст) для каждой недели.

Языковая модель здесь не нужна: на выходе для каждой недели появляется
runs/<week_id>/analysis/context_relevant.json. Одна неделя считается ~1,5 мин.

Пример:
    python scripts/build_contexts.py --weeks data/weeks.csv --runs runs
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from epijudge.data import DEFAULT_DATASET_PATH, load_dataset, write_tables_for_week


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--weeks", type=Path, default=Path("data/weeks.csv"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--force", action="store_true", help="Пересчитать уже готовые недели.")
    args = parser.parse_args()

    df = load_dataset(args.dataset)
    weeks = pd.read_csv(args.weeks)
    for row in weeks.itertuples():
        run_dir = args.runs / row.week_id
        context = run_dir / "analysis" / "context_relevant.json"
        if context.exists() and not args.force:
            print(f"[skip] {row.week_id}")
            continue
        tables = write_tables_for_week(df, row.origin_date, run_dir / "inputs")
        started = time.time()
        cmd = [
            "ai4epi", "run-analysis-tables",
            "--influenza-weekly", str(tables.influenza_weekly),
            "--weather-weekly", str(tables.weather_weekly),
            "--output-dir", str(run_dir / "analysis"),
            "--no-age-group",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        status = "ok" if result.returncode == 0 and context.exists() else "FAIL"
        print(f"[{status}] {row.week_id} ({row.phase}) за {time.time() - started:.0f} с", flush=True)
        if status == "FAIL":
            print(result.stderr[-2000:], file=sys.stderr)


if __name__ == "__main__":
    main()
