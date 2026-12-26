"""Этап 5: прогнать гибридную проверку по чистым отчётам и испорченным копиям.

Оценки пишутся в eval_hybrid/<метка>.json в том же формате, что у штатных судей,
поэтому их можно сравнить тем же скриптом:
    python scripts/run_checker.py
    python scripts/analyze_judges.py --evals eval_gemma3_12b_numeric-factual eval_hybrid
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from epijudge.bulletin_io import load_bulletin
from epijudge.checker import as_eval_report, check_bulletin
from epijudge.data import load_dataset

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--generator", default="qwen3_4b")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "influenza_weather_spb_dataset.csv")
    args = parser.parse_args()

    df = load_dataset(args.dataset)
    n = 0
    for bdir in sorted(args.runs.glob(f"*/bulletin_{args.generator}")):
        if not (bdir / "corrupted").is_dir():
            continue  # упавшая генерация
        ctx = json.loads((bdir.parent / "analysis" / "context_relevant.json").read_text(encoding="utf-8"))
        series = df[df["datetime"] <= pd.Timestamp(ctx["origin"]["origin_date"])]
        for path in [bdir / "bulletin_base.json", *sorted((bdir / "corrupted").glob("*.json"))]:
            label = "clean" if path.name == "bulletin_base.json" else path.stem
            report = as_eval_report(check_bulletin(load_bulletin(path), ctx, series))
            out = bdir / "eval_hybrid" / f"{label}.json"
            out.parent.mkdir(exist_ok=True)
            out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            n += 1
    print(f"Проверено отчётов: {n}")


if __name__ == "__main__":
    main()
