"""Этап 4: прогнать штатных судей AI4Epi по чистым отчётам и испорченным копиям.

Для каждой недели runs/<неделя>/bulletin_<генератор>/ оцениваются
bulletin_base.json (метка clean) и все corrupted/<тип>.json. Отчёт судьи
сохраняется в eval_<модель>/<метка>.json рядом с отчётом. Уже готовые
оценки пропускаются, поэтому прерванный прогон можно просто запустить снова.

Примеры:
    python scripts/run_judges.py --model gemma3:12b --limit 1    # замер времени на одном отчёте
    python scripts/run_judges.py --model gemma3:12b               # весь набор
    python scripts/run_judges.py --no-llm                         # только детерминированный numeric
    python scripts/run_judges.py --evaluators numeric factual --shard 0/3   # первый из трёх параллельных процессов
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from ai4epi.generation.narrator import make_chat_backend
from ai4epi.quality.evaluation import EvalConfig, evaluate_bulletin_from_files, save_eval_report


def iter_jobs(runs: Path, generator: str):
    for bdir in sorted(runs.glob(f"*/bulletin_{generator}")):
        clean = bdir / "bulletin_base.json"
        if not (clean.exists() and (bdir / "corrupted").is_dir()):
            continue  # упавшая генерация: копий нет, оценивать нечего
        ctx = bdir.parent / "analysis" / "context_relevant.json"
        yield bdir, ctx, clean, "clean"
        for path in sorted((bdir / "corrupted").glob("*.json")):
            yield bdir, ctx, path, path.stem


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--generator", default="qwen3_4b")
    parser.add_argument("--model", default="gemma3:12b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--timeout-sec", type=int, default=600)
    parser.add_argument("--evaluators", nargs="+", default=None, help="По умолчанию — штатный набор AI4Epi.")
    parser.add_argument("--no-llm", action="store_true", help="Без LLM: работает только numeric.")
    parser.add_argument("--limit", type=int, default=None, help="Оценить не больше N отчётов (для замера).")
    parser.add_argument("--force", action="store_true", help="Пересчитать уже готовые оценки.")
    parser.add_argument("--labels", nargs="+", default=None, help="Оценивать только эти метки (clean, unit_error, ...).")
    parser.add_argument("--shard", default="0/1", help="i/n: взять каждый n-й отчёт, начиная с i — для параллельных процессов.")
    args = parser.parse_args()

    llm = None if args.no_llm else make_chat_backend("ollama", model=args.model, base_url=args.base_url, default_timeout=args.timeout_sec)
    config = EvalConfig(llm=llm, request_timeout_sec=args.timeout_sec)
    if args.evaluators:
        config = config.model_copy(update={"enabled_evaluators": tuple(args.evaluators)})
    tag = "nollm" if args.no_llm else args.model.replace(":", "_").replace("/", "_")
    if args.evaluators:
        tag += "_" + "-".join(args.evaluators)  # другой набор судей — другая папка, чтобы оценки не смешивались
    shard_i, shard_n = map(int, args.shard.split("/"))

    jobs = [j for j in iter_jobs(args.runs, args.generator) if args.labels is None or j[3] in args.labels]
    jobs = jobs[shard_i::shard_n]
    todo = [j for j in jobs if args.force or not (j[0] / f"eval_{tag}" / f"{j[3]}.json").exists()]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"Всего отчётов: {len(jobs)}; к оценке: {len(todo)}; судья: {tag}", flush=True)

    started = time.monotonic()
    for i, (bdir, ctx, bulletin, label) in enumerate(todo, 1):
        t0 = time.monotonic()
        report = evaluate_bulletin_from_files(context_path=ctx, bulletin_path=bulletin, config=config)
        save_eval_report(report, bdir / f"eval_{tag}" / f"{label}.json")
        took = time.monotonic() - t0
        eta_min = (time.monotonic() - started) / i * (len(todo) - i) / 60
        print(f"[{i}/{len(todo)}] {bdir.parent.name} {label}: {report.aggregate:.3f} за {took:.0f} с; осталось ~{eta_min:.0f} мин", flush=True)


if __name__ == "__main__":
    main()
