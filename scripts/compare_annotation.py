"""Этап 6: сравнить находки на чистых отчётах с независимой разметкой (GPT-6 Astra).

Единица сравнения — (неделя, раздел, семейство проверки): разметка считается найденной, если
оценщик отметил в том же разделе той же недели ошибку того же семейства. Точность — доля находок
оценщика, для которых в разметке есть ошибка того же семейства в том же разделе.
    python scripts/compare_annotation.py --annotations data/annotations --evals eval_hybrid eval_hybrid+eval_section_gemma3_12b --weeks test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from epijudge.evals import load_eval
from epijudge.llm_review import FAMILY
from epijudge.split import weeks_of


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--annotations", type=Path, default=Path("data/annotations"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--generator", default="qwen3_4b")
    p.add_argument("--evals", nargs="+", default=["eval_hybrid"])
    p.add_argument("--weeks", default="all")
    args = p.parse_args()

    allowed = weeks_of(args.weeks)
    gold = set()
    for f in sorted(args.annotations.glob("*.json")):
        week = f.stem
        if allowed is None or week in allowed:
            gold |= {(week, e["section"], FAMILY[e["code"]]) for e in json.loads(f.read_text(encoding="utf-8"))["errors"]}
    weeks = {g[0] for g in gold}
    print(f"Недель: {len(weeks)}; размеченных пар (раздел, семейство): {len(gold)}")

    rows = []
    for spec in args.evals:
        found = set()
        for week in weeks:
            rep = load_eval(args.runs / week / f"bulletin_{args.generator}", spec, "clean")
            if rep is None:
                raise SystemExit(f"Нет оценки {spec} для {week}")
            found |= {(week, i["section"], i["criterion"]) for i in rep["all_issues"] if i.get("section")}
        for fam in sorted({g[2] for g in gold} | {f[2] for f in found}) + ["ВСЕГО"]:
            g = gold if fam == "ВСЕГО" else {x for x in gold if x[2] == fam}
            h = found if fam == "ВСЕГО" else {x for x in found if x[2] == fam}
            rows.append({"evals": spec, "family": fam, "gold": len(g), "found": len(h), "tp": len(g & h),
                         "recall": len(g & h) / len(g) if g else None, "precision": len(g & h) / len(h) if h else None})
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
