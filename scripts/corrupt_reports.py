"""Сделать из готовых отчётов набор копий с размеченными ошибками.

Для каждого отчёта runs/<неделя>/bulletin_<модель>/bulletin_base.json
создаётся по одной копии на каждый применимый тип ошибки:
    runs/<неделя>/bulletin_<модель>/corrupted/<тип>.json
и общая разметка data/corruption_manifest.jsonl: одна строка = одна копия
(неделя, модель, тип, раздел, поле, было → стало).

Пример:
    python scripts/corrupt_reports.py --runs runs --seed 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from epijudge.bulletin_io import load_bulletin, save_bulletin
from epijudge.corruption import corrupt_all


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--bulletin-name", default="bulletin_base.json")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--manifest", type=Path, default=Path("data/corruption_manifest.jsonl"))
    args = parser.parse_args()

    rows = []
    skipped = []
    for bulletin_path in sorted(args.runs.glob(f"*/bulletin_*/{args.bulletin_name}")):
        week_dir = bulletin_path.parent.parent
        run_report = bulletin_path.parent / "pipeline_run.json"
        if run_report.exists():
            status = json.loads(run_report.read_text(encoding="utf-8")).get("status")
            if status == "failed":  # неполный отчёт (раздел не сгенерирован) в набор не берём
                skipped.append(week_dir.name)
                continue
        ctx = json.loads((week_dir / "analysis" / "context_relevant.json").read_text(encoding="utf-8"))
        bulletin = load_bulletin(bulletin_path)
        seed = f"{week_dir.name}:{args.seed}"  # свой, но воспроизводимый выбор для каждой недели
        out_dir = bulletin_path.parent / "corrupted"
        for result in corrupt_all(bulletin, ctx, seed=seed):
            path = out_dir / f"{result.label.error_type}.json"
            save_bulletin(result.bulletin, path)
            rows.append({
                "week_id": week_dir.name,
                "generator": bulletin_path.parent.name.removeprefix("bulletin_"),
                "clean_bulletin": str(bulletin_path),
                "corrupted_bulletin": str(path),
                **result.label.as_dict(),
            })

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    n_reports = len({r["clean_bulletin"] for r in rows})
    print(f"Отчётов: {n_reports}; испорченных копий: {len(rows)} → {args.manifest}")
    if skipped:
        print(f"Пропущены недели с упавшей генерацией: {', '.join(skipped)}")


if __name__ == "__main__":
    main()
