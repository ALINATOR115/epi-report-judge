"""Собрать пакет для разметки чистых отчётов «псевдо-эпидемиологом» (Codex).

Для каждой недели с готовым отчётом кладёт в <out>/weeks/<неделя>/:
    report.md    — текст отчёта;
    context.json — контекст, по которому отчёт писался (context_relevant.json);
    series.csv   — исходный ряд заболеваемости за 16 недель до даты отчёта включительно.
Инструкция для разметчика — docs/codex_annotation_instructions.md, копируется как INSTRUCTIONS.md.

Пример:
    python scripts/build_codex_package.py --out codex_annotation
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from epijudge.data import load_dataset

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--generator", default="qwen3_4b")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "influenza_weather_spb_dataset.csv")
    parser.add_argument("--out", type=Path, default=Path("codex_annotation"))
    parser.add_argument("--history-weeks", type=int, default=16)
    args = parser.parse_args()

    df = load_dataset(args.dataset)
    weeks = []
    for bdir in sorted(args.runs.glob(f"*/bulletin_{args.generator}")):
        report = bdir / "bulletin_base.md"
        if not (report.exists() and (bdir / "corrupted").is_dir()):
            continue  # упавшая генерация
        week = bdir.parent
        dst = args.out / "weeks" / week.name
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy(report, dst / "report.md")
        shutil.copy(week / "analysis" / "context_relevant.json", dst / "context.json")
        origin = pd.Timestamp(pd.read_json(week / "analysis" / "context_relevant.json", typ="series")["origin"]["origin_date"])
        hist = df[df["datetime"] <= origin].tail(args.history_weeks)  # только то, что было известно на дату отчёта
        hist[["datetime", "iso_year", "iso_week", "inc_per_10k"]].to_csv(dst / "series.csv", index=False)
        weeks.append(week.name)

    (args.out / "annotations").mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "docs" / "codex_annotation_instructions.md", args.out / "INSTRUCTIONS.md")
    print(f"Недель: {len(weeks)} → {args.out}")


if __name__ == "__main__":
    main()
