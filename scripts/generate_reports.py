"""Сгенерировать тексты отчётов AI4Epi для всех недель (запускать там, где есть Ollama).

Для каждой недели из data/weeks.csv:
  1) если контекста ещё нет — считает его (как scripts/build_contexts.py);
  2) создаёт конфиг AI4Epi с выбранной моделью-рассказчиком;
  3) запускает генерацию текста. Оценку судьями здесь НЕ запускаем —
     это отдельный этап (этап 4).

Неделя пропускается, если отчёт по ней уже сгенерирован успешно. Упавшие
недели (status = failed в pipeline_run.json) запускаются заново, поэтому
скрипт можно прерывать и запускать снова.

Раздел о сравнении волн у компактных моделей получается длинным: при штатном
лимите 900 токенов JSON обрывается и раздел падает (на qwen3:4b — 17 недель
из 25). Поэтому лимит этого раздела поднят (--wave-max-tokens). При
температуре 0 это не меняет ответы, которые и так укладывались в лимит.

Пример (Windows PowerShell):
    python scripts/generate_reports.py --model qwen3:4b
    python scripts/generate_reports.py --model qwen3.5:9b --run-editor
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import pandas as pd

from epijudge.data import DEFAULT_DATASET_PATH, download_dataset, load_dataset, write_tables_for_week

WAVE_SECTION = "epidemic_wave_comparison"


def run(cmd: list[str], env: dict[str, str]) -> subprocess.CompletedProcess:
    # AI4Epi пишет вывод в UTF-8; без явной кодировки Windows читает его как cp1251 и падает
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, check=False)


def write_registry(path: Path, wave_max_tokens: int) -> Path:
    """Штатный реестр разделов AI4Epi с увеличенным лимитом токенов для раздела о волнах."""

    from ai4epi.core.sections import SectionRegistry, default_section_registry, save_section_registry

    data = default_section_registry().to_public_dict()
    for section in data["sections"]:
        if section["section_id"] == WAVE_SECTION:
            section["max_tokens"] = int(wave_max_tokens)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_section_registry(SectionRegistry.model_validate(data), path)
    return path


def run_status(out_dir: Path) -> tuple[str | None, str]:
    """Статус прошлого запуска недели: (ok | partial | failed | None, причина ошибки)."""

    report = out_dir / "pipeline_run.json"
    if not report.exists():
        return None, ""
    data = json.loads(report.read_text(encoding="utf-8"))
    return data.get("status"), (data.get("error_message") or "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3:4b", help="Модель-рассказчик в Ollama (в статье лучшая — qwen3.5:9b).")
    parser.add_argument("--run-editor", action="store_true", help="Включить проход редактора (вдвое дольше).")
    parser.add_argument("--weeks", type=Path, default=Path("data/weeks.csv"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--limit", type=int, default=None, help="Сколько недель обработать за запуск.")
    parser.add_argument("--timeout-sec", type=int, default=900, help="Таймаут одного запроса к модели.")
    parser.add_argument("--wave-max-tokens", type=int, default=2000, help="Лимит токенов раздела о волнах (в AI4Epi 900).")
    args = parser.parse_args()

    # Системный прокси не должен перехватывать запросы к локальной Ollama; вывод AI4Epi — в UTF-8
    env = {**os.environ, "NO_PROXY": "localhost,127.0.0.1", "no_proxy": "localhost,127.0.0.1", "PYTHONUTF8": "1"}
    model_tag = args.model.replace(":", "_").replace(".", "p")
    registry = write_registry(args.runs / f"registry_wave{args.wave_max_tokens}.json", args.wave_max_tokens)
    weeks = pd.read_csv(args.weeks)
    df = None
    done = 0
    summary: dict[str, int] = {"ok": 0, "failed": 0, "skip": 0}

    for row in weeks.itertuples():
        if args.limit is not None and done >= args.limit:
            break
        run_dir = args.runs / row.week_id
        context = run_dir / "analysis" / "context_relevant.json"
        out_dir = run_dir / f"bulletin_{model_tag}"
        status, _ = run_status(out_dir)
        if status in {"ok", "partial"} and (out_dir / "bulletin_base.json").exists():
            print(f"[skip] {row.week_id}: отчёт уже есть")
            summary["skip"] += 1
            continue

        started = time.time()
        if not context.exists():
            df = df if df is not None else load_dataset(download_dataset(args.dataset))
            tables = write_tables_for_week(df, row.origin_date, run_dir / "inputs")
            res = run(["ai4epi", "run-analysis-tables", "--influenza-weekly", str(tables.influenza_weekly),
                       "--weather-weekly", str(tables.weather_weekly), "--output-dir", str(run_dir / "analysis"),
                       "--no-age-group"], env)
            if res.returncode != 0:
                print(f"[FAIL] {row.week_id}: контекст не посчитан\n{res.stderr[-1500:]}")
                continue

        config = run_dir / f"config_{model_tag}.json"
        init = ["ai4epi", "init-config", "--context", str(context.resolve()), "--model", args.model,
                "--output-dir", str(out_dir.resolve()), "--config-out", str(config)]
        if args.run_editor:
            init.append("--run-editor")
        res = run(init, env)
        if res.returncode != 0:
            print(f"[FAIL] {row.week_id}: конфиг не создан\n{res.stderr[-1500:]}")
            continue
        # На процессоре без видеокарты одна секция может писаться дольше 3 минут
        cfg = json.loads(config.read_text(encoding="utf-8"))
        cfg["llm"]["narrator"]["timeout_sec"] = args.timeout_sec
        cfg["registry_path"] = str(registry.resolve())
        config.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

        run(["ai4epi", "generate-bulletin", "--config", str(config)], env)
        status, error = run_status(out_dir)
        ok = status in {"ok", "partial"} and (out_dir / "bulletin_base.json").exists()
        minutes = (time.time() - started) / 60
        print(f"[{'ok' if ok else 'FAIL'}] {row.week_id} ({row.phase}) за {minutes:.1f} мин", flush=True)
        if not ok:
            print(f"    причина: {error[:300] or 'pipeline_run.json не создан'}")
        summary["ok" if ok else "failed"] += 1
        done += 1

    print(f"\nИтог: ok {summary['ok']}, пропущено {summary['skip']}, упало {summary['failed']}")


if __name__ == "__main__":
    main()
