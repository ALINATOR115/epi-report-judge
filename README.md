# epi-report-judge

**Валидация автоматической оценки качества в агентных системах эпидемиологической отчётности.**
НИР, магистратура ИТМО «Искусственный интеллект и поведенческая экономика». Научный руководитель — В. Н. Леоненко.

Система [AI4Epi](https://github.com/vnleonenko/AI_Epidemiologist) пишет еженедельные отчёты о гриппе и ОРВИ в Санкт-Петербурге с помощью компактных языковых моделей и оценивает их собственными LLM-судьями. Этот репозиторий отвечает на два вопроса:

1. **Можно ли доверять баллу штатных судей?** В отчёты вносятся ошибки известных типов, и измеряется, какие из них судьи замечают; отдельно — сравнение с независимой разметкой естественных ошибок.
2. **Как проверять лучше?** Гибридный метод: правила сверяют текст с контекстом и пересчитывают сам контекст по исходному ряду, а LLM ищет только смысловые ошибки и обязана подтвердить каждую дословной цитатой.

## Результаты

Все цифры — на 11 проверочных неделях, не участвовавших в настройке метода (`epijudge.split`).

**Внесённые ошибки** (113 копий, 11 типов):

| Оценщик | Поймано | Ложные тревоги на контроле |
|---|---|---|
| Штатные судьи AI4Epi (numeric + factual, gemma3:12b) | 7 (6%) | 0 из 11 |
| Гибридный метод: только правила | 108 (96%) | 0 из 11 |
| **Гибридный метод: правила + LLM (gemma3:12b)** | **110 (97%)** | 2 из 11 |
| Крупный судья: gemma3:27b читает отчёт целиком | 77 (68%) | 2 из 11 |

**Естественные ошибки** в чистых отчётах qwen3:4b (разметка GPT-6 Astra, 402 ошибки в 23 отчётах; здесь — 51 раздел с ошибками из 66):

| Оценщик | Точность | Полнота |
|---|---|---|
| Все штатные судьи | 0,77 | 1,00 — отмечают все разделы подряд |
| Штатные numeric + factual | 0,91 | 0,41 |
| Только правила | 1,00 | 0,43 |
| **Правила + LLM** | **0,95** | **0,71** |
| Крупный судья gemma3:27b | 1,00 | 0,53 |

Главные выводы:

- Штатный слой AI4Epi почти не ловит ошибок: числа проверяются по присутствию, LLM-извлекателю показывают правильный ответ, раздел сравнения волн не проверяется.
- Гибридный метод на модели gemma3:12b находит больше ошибок, чем gemma3:27b, вдвое большая модель с той же инструкцией: дело в устройстве проверки, а не в размере модели.
- Пересчёт по исходному ряду даёт четверть находок правил на естественных ошибках: это ошибки расчёта в самом AI4Epi (процент от нулевой недели, форма прогноза без текущей недели, сдвиг недели пика без перехода через год), которые не видит ни один судья, доверяющий контексту.

Подробности и ограничения — в `docs/04`–`06`.

## Курсовая по машинному обучению

**«Можно ли доверять LLM-судье: сравнение способов проверки эпидемиологических отчётов»** — ноутбук [`coursework/coursework.ipynb`](coursework/coursework.ipynb): постановка задачи, данные, гипотезы, базовое решение (штатные судьи AI4Epi), сравнение с правилами, гибридным методом и крупным судьёй gemma3:27b, абляция, выводы и ограничения. Графики — в `coursework/figures/`.

Ноутбук читает только таблицы из `results/` и запускается сверху вниз без GPU:

```bash
pip install -e ".[coursework]"
cd coursework && jupyter nbconvert --to notebook --execute coursework.ipynb
```

## Документы

| Этап плана | Документ |
|---|---|
| 2. Анализ предметной области | [Слепые зоны оценочного слоя AI4Epi](docs/01_evaluation_layer_analysis.md) · [Классификация ошибок](docs/02_error_taxonomy.md) · [Обзор литературы](docs/03_literature_review.md) |
| 3. Экспериментальная база | 25 недель трёх сезонов, контексты AI4Epi, отчёты qwen3:4b, генератор 11 типов ошибок + контроль, пересчёт по исходному ряду; [инструкция для разметчика](docs/codex_annotation_instructions.md) |
| 4. Базовая оценка штатных судей | [docs/04_baseline_judges.md](docs/04_baseline_judges.md) |
| 5. Гибридный метод | [docs/05_hybrid_method.md](docs/05_hybrid_method.md) |
| 6. Сравнение и абляция | [docs/06_comparison.md](docs/06_comparison.md) |

## Структура

```
src/epijudge/
  data.py              загрузка ряда, обрезка по дате отчёта (без данных из будущего)
  weeks.py             стратифицированный отбор недель по фазам сезона
  bulletin_io.py       отчёт AI4Epi как набор полей
  corruption/          генератор ошибок известных типов
  recompute.py         независимый пересчёт по исходному ряду (ошибки расчёта)
  checker.py           правила гибридного метода (10 проверок)
  llm_review.py        LLM-часть метода и крупный судья; находки только с дословной цитатой
  evals.py, split.py   чтение оценок, деление недель на dev/test
scripts/
  select_weeks.py, build_contexts.py, generate_reports.py, corrupt_reports.py, audit_contexts.py   этап 3
  run_judges.py, analyze_judges.py                                                                этап 4
  run_checker.py                                                                                  этап 5
  build_codex_package.py, run_llm_review.py, compare_annotation.py, ablation.py                   этап 6
results/
  annotations/         разметка естественных ошибок (GPT-6 Astra), 23 недели
  corruption_manifest.jsonl  какая ошибка куда внесена
  stage*_*.csv, *.txt  таблицы результатов этапов 4–6
tests/                 40 тестов
```

## Воспроизведение

Нужны Python 3.11+ и [Ollama](https://ollama.com). Правила гибридного метода работают без GPU; генерация и LLM-судьи — на GPU (прогоны этапов 4 и 6 делались на RunPod: RTX 4090 и L40S, ~$6 в сумме).

```bash
# 1. AI4Epi ставится отдельно: его код не копируется в этот репозиторий
git clone https://github.com/vnleonenko/AI_Epidemiologist.git
pip install -e ./AI_Epidemiologist
pip install -e ".[test]" && pytest

# 2. Данные уже лежат в data/influenza_weather_spb_dataset.csv: еженедельная заболеваемость гриппом
#    и ОРВИ в Санкт-Петербурге на 10 тыс. населения и погода, 2011–2026
#    (источник — github.com/Mudrodum/epid-forecasting-mcp, выкладывается с разрешения лаборатории)

# 3. Экспериментальная база (этап 3)
python scripts/select_weeks.py && python scripts/build_contexts.py && python scripts/audit_contexts.py
ollama pull qwen3:4b && python scripts/generate_reports.py --model qwen3:4b
python scripts/corrupt_reports.py

# 4. Штатные судьи (этап 4)
ollama pull gemma3:12b
python scripts/run_judges.py --model gemma3:12b --evaluators numeric factual
python scripts/run_judges.py --model gemma3:12b --labels clean prompt_leak neutral_format

# 5. Гибридный метод: правила (этап 5) и LLM-часть, крупный судья (этап 6)
python scripts/run_checker.py
python scripts/run_llm_review.py --mode section --model gemma3:12b
ollama pull gemma3:27b && python scripts/run_llm_review.py --mode judge --model gemma3:27b --weeks test

# 6. Сравнение
python scripts/analyze_judges.py --weeks test --evals eval_gemma3_12b_numeric-factual eval_hybrid \
    eval_hybrid+eval_section_gemma3_12b eval_judge_gemma3_27b
python scripts/compare_annotation.py --annotations results/annotations --weeks test \
    --evals eval_hybrid eval_hybrid+eval_section_gemma3_12b eval_judge_gemma3_27b
python scripts/ablation.py --manifest results/corruption_manifest.jsonl --annotations results/annotations --weeks test
```
