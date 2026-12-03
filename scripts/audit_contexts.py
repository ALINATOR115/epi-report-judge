"""Найти ошибки промежуточных расчётов во всех посчитанных контекстах.

Пример:
    python scripts/audit_contexts.py --runs runs --out data/calc_errors.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from epijudge.data import DEFAULT_DATASET_PATH, load_dataset
from epijudge.recompute import audit_context


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("data/calc_errors.csv"))
    args = parser.parse_args()

    series = load_dataset(args.dataset)
    rows = []
    contexts = sorted(args.runs.glob("*/analysis/context_relevant.json"))
    for path in contexts:
        ctx = json.loads(path.read_text(encoding="utf-8"))
        week = path.parent.parent.name
        for finding in audit_context(ctx, series):
            rows.append({"week_id": week, **finding.as_dict()})
    df = pd.DataFrame(rows, columns=["week_id", "error_type", "context_path", "system_value", "recomputed_value", "explanation"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Контекстов: {len(contexts)}; недель с ошибками расчёта: {df['week_id'].nunique()}")
    if not df.empty:
        print(df[["week_id", "error_type", "system_value", "recomputed_value"]].to_string(index=False))


if __name__ == "__main__":
    main()
