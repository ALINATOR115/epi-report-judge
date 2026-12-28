"""Этап 6: абляция правил гибридного метода.

Варианты: все правила; без каждой проверки по очереди; «контексту верим» (без пересчёта по исходному ряду).
Для каждого — сколько внесённых ошибок поймано (копии) и полнота/точность по независимой разметке (чистые отчёты).
    python scripts/ablation.py --weeks test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from epijudge.bulletin_io import load_bulletin
from epijudge.checker import CHECKS, check_bulletin
from epijudge.data import load_dataset
from epijudge.llm_review import FAMILY
from epijudge.split import weeks_of

ROOT = Path(__file__).resolve().parents[1]


def keys(findings, week):
    return {(week, f.section, f.check, f.code, f.quote) for f in findings}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--manifest", type=Path, default=Path("data/corruption_manifest.jsonl"))
    p.add_argument("--annotations", type=Path, default=Path("data/annotations"))
    p.add_argument("--dataset", type=Path, default=ROOT / "data" / "influenza_weather_spb_dataset.csv")
    p.add_argument("--weeks", default="test")
    p.add_argument("--out", type=Path, default=None, help="Сохранить таблицу в CSV.")
    args = p.parse_args()

    allowed = weeks_of(args.weeks)
    df = load_dataset(args.dataset)
    manifest = [json.loads(l) for l in args.manifest.read_text(encoding="utf-8").splitlines()]
    manifest = [m for m in manifest if (allowed is None or m["week_id"] in allowed) and m["error_type"] != "neutral_format"]
    weeks = sorted({m["week_id"] for m in manifest})
    data = {}
    for w in weeks:
        bdir = args.runs / w / "bulletin_qwen3_4b"
        ctx = json.loads((args.runs / w / "analysis" / "context_relevant.json").read_text(encoding="utf-8"))
        data[w] = (bdir, ctx, df[df["datetime"] <= pd.Timestamp(ctx["origin"]["origin_date"])])
    gold = set()
    for w in weeks:
        for e in json.loads((args.annotations / f"{w}.json").read_text(encoding="utf-8"))["errors"]:
            if FAMILY[e["code"]] in CHECKS:
                gold.add((w, e["section"], FAMILY[e["code"]]))

    variants = [("все правила", {}), ("контексту верим (без пересчёта по ряду)", {"trust_context": True})]
    variants += [(f"без {c}", {"skip": frozenset({c})}) for c in CHECKS]
    rows = []
    for name, kw in variants:
        caught = 0
        clean_found = {}
        for w in weeks:
            bdir, ctx, series = data[w]
            clean_found[w] = check_bulletin(load_bulletin(bdir / "bulletin_base.json"), ctx, series, **kw)
        for m in manifest:
            bdir, ctx, series = data[m["week_id"]]
            copy = check_bulletin(load_bulletin(bdir / "corrupted" / f"{m['error_type']}.json"), ctx, series, **kw)
            new = keys(copy, m["week_id"]) - keys(clean_found[m["week_id"]], m["week_id"])
            caught += any(k[1] == m["section"] for k in new)
        found = {(w, f.section, f.check) for w, fs in clean_found.items() for f in fs}
        tp = len(found & gold)
        rows.append({"вариант": name, "копии: поймано": f"{caught}/{len(manifest)}",
                     "разметка: полнота": tp / len(gold), "разметка: точность": tp / len(found) if found else float("nan"),
                     "находок в чистых": len(found)})
    table = pd.DataFrame(rows)
    print(f"Недели: {args.weeks} ({len(weeks)}), размеченных пар в семействах правил: {len(gold)}")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    if args.out:
        table.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
