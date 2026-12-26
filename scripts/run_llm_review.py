"""Этап 6: LLM-часть гибридного метода (--mode section) и крупный LLM-судья (--mode judge).

Оценки пишутся в eval_<mode>_<модель>/<метка>.json в формате штатных судей. Готовые пропускаются.
    python scripts/run_llm_review.py --mode section --model gemma3:12b --shard 0/3
    python scripts/run_llm_review.py --mode judge --model gemma3:27b --weeks test --limit 1
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from ai4epi.generation.narrator import make_chat_backend
from epijudge.bulletin_io import load_bulletin
from epijudge.data import load_dataset
from epijudge.llm_review import as_eval_report, judge_report, review_section, section_texts, to_markdown
from epijudge.split import weeks_of

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["section", "judge"], required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--generator", default="qwen3_4b")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "influenza_weather_spb_dataset.csv")
    parser.add_argument("--model", default="gemma3:12b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--timeout-sec", type=int, default=900)
    parser.add_argument("--weeks", default="all", help="all, dev или test (см. epijudge.split).")
    parser.add_argument("--labels", nargs="+", default=None)
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    llm = make_chat_backend("ollama", model=args.model, base_url=args.base_url, default_timeout=args.timeout_sec)
    tag = f"eval_{args.mode}_{args.model.replace(':', '_').replace('/', '_')}"
    df = load_dataset(args.dataset)
    allowed = weeks_of(args.weeks)

    jobs = []
    for bdir in sorted(args.runs.glob(f"*/bulletin_{args.generator}")):
        if not (bdir / "corrupted").is_dir() or (allowed is not None and bdir.parent.name not in allowed):
            continue
        for path in [bdir / "bulletin_base.json", *sorted((bdir / "corrupted").glob("*.json"))]:
            label = "clean" if path.name == "bulletin_base.json" else path.stem
            if (args.labels is None or label in args.labels) and not (bdir / tag / f"{label}.json").exists():
                jobs.append((bdir, path, label))
    i, n = map(int, args.shard.split("/"))
    jobs = jobs[i::n][: args.limit]
    print(f"К оценке: {len(jobs)}; {tag}", flush=True)

    started = time.monotonic()
    for k, (bdir, path, label) in enumerate(jobs, 1):
        t0 = time.monotonic()
        ctx = json.loads((bdir.parent / "analysis" / "context_relevant.json").read_text(encoding="utf-8"))
        bulletin = load_bulletin(path)
        if args.mode == "section":
            errors, dropped = [], 0
            for section, text in section_texts(bulletin).items():
                found, lost = review_section(llm, section, text, ctx, timeout=args.timeout_sec)
                errors += found
                dropped += lost
        else:
            series = df[df["datetime"] <= pd.Timestamp(ctx["origin"]["origin_date"])].tail(16)
            csv = series[["datetime", "iso_year", "iso_week", "inc_per_10k"]].to_csv(index=False)
            errors, dropped = judge_report(llm, to_markdown(bulletin), ctx, csv, timeout=args.timeout_sec)
        out = bdir / tag / f"{label}.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(as_eval_report(errors, dropped), ensure_ascii=False, indent=2), encoding="utf-8")
        eta = (time.monotonic() - started) / k * (len(jobs) - k) / 60
        print(f"[{k}/{len(jobs)}] {bdir.parent.name} {label}: находок {len(errors)}, без цитаты {dropped}, "
              f"{time.monotonic() - t0:.0f} с; осталось ~{eta:.0f} мин", flush=True)


if __name__ == "__main__":
    main()
