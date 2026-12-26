"""Этап 4: сколько внесённых ошибок поймал каждый штатный судья.

Копия считается пойманной судьёй, если по сравнению с чистым отчётом той же недели
(а) его оценка упала или (б) у него появилось новое замечание (error/warn) именно
в испорченном разделе. Контрольная правка neutral_format показывает долю ложных тревог.

Пример:
    python scripts/analyze_judges.py --evals eval_gemma3_12b_numeric-factual eval_gemma3_12b
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from epijudge.evals import load_eval
from epijudge.split import weeks_of


def issue_keys(report: dict, criterion: str, section: str) -> set[str]:
    return {
        i["message"]
        for i in report["all_issues"]
        if i.get("criterion") == criterion and i.get("section") == section and i.get("severity") in ("error", "warn")
    }


def compare(clean: dict, copy: dict, section: str) -> list[dict]:
    rows = []
    for name, score in copy["scores"].items():
        base = clean["scores"].get(name)
        if base is None:
            continue
        failed = not (score["evaluated"] and base["evaluated"])  # судья упал — копию не засчитываем ни в какую сторону
        drop = not failed and score["score"] < base["score"] - 1e-6
        new_issue = not failed and bool(issue_keys(copy, name, section) - issue_keys(clean, name, section))
        rows.append({"judge": name, "failed": failed, "score_drop": drop, "new_issue": new_issue, "caught": drop or new_issue})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--manifest", type=Path, default=Path("data/corruption_manifest.jsonl"))
    parser.add_argument("--evals", nargs="+", required=True,
                        help="Папки с оценками, например eval_gemma3_12b; «a+b» — объединение находок.")
    parser.add_argument("--weeks", default="all", help="all, dev или test.")
    parser.add_argument("--out", type=Path, default=Path("data/stage4_detection.csv"))
    args = parser.parse_args()

    allowed = weeks_of(args.weeks)
    records = []
    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        m = json.loads(line)
        if allowed is not None and m["week_id"] not in allowed:
            continue
        bdir = args.runs / m["week_id"] / f"bulletin_{m['generator']}"
        for ev in args.evals:
            clean, copy = load_eval(bdir, ev, "clean"), load_eval(bdir, ev, m["error_type"])
            if clean is None or copy is None:
                continue
            for row in compare(clean, copy, m["section"]):
                records.append({"evals": ev, "week_id": m["week_id"], "error_type": m["error_type"], "section": m["section"], **row})

    df = pd.DataFrame(records)
    if df.empty:
        raise SystemExit("Нет пар «чистый отчёт — копия» с готовыми оценками.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    ok = df[~df["failed"]]
    # поймана хоть одним судьёй из набора
    any_judge = ok.groupby(["evals", "error_type", "week_id"])["caught"].any().groupby(["evals", "error_type"]).agg(["sum", "count"])
    per_judge = ok.pivot_table(index=["evals", "error_type"], columns="judge", values="caught", aggfunc="sum")
    table = per_judge.join(any_judge.rename(columns={"sum": "any", "count": "n"}))
    pd.set_option("display.width", 200)
    print(table.to_string())
    print(f"\nСбоев судей (не засчитано): {int(df['failed'].sum())} из {len(df)}")
    print(f"Таблица по копиям: {args.out}")


if __name__ == "__main__":
    main()
