# epi-report-judge

**Валидация автоматической оценки качества в агентных системах эпидемиологической отчётности.**
НИР, магистратура ИТМО «Искусственный интеллект и поведенческая экономика». Научный руководитель — В. Н. Леоненко.

Система [AI4Epi](https://github.com/vnleonenko/AI_Epidemiologist) пишет еженедельные отчёты о гриппе и ОРВИ с помощью компактных языковых моделей и оценивает их собственными LLM-судьями. Этот репозиторий проверяет, можно ли доверять баллу судей: в отчёты вносятся ошибки известных типов, и измеряется, какие из них судьи замечают. Затем разрабатывается метод, который проверяет утверждения отчёта по исходным данным.

## Статус

| Этап плана | Что сделано |
|---|---|
| 2. Анализ предметной области | [Анализ оценочного слоя](docs/01_evaluation_layer_analysis.md), [классификация ошибок](docs/02_error_taxonomy.md), [обзор литературы](docs/03_literature_review.md) |
| 3. Экспериментальная база | отбор 25 недель трёх сезонов, расчёт контекстов, скрипт генерации отчётов, генератор 11 типов ошибок + контроль, детектор ошибок расчёта, корпус настоящих ошибок из 30 отчётов статьи |
| 4–7 | впереди |

## Структура

```
src/epijudge/
  data.py              загрузка ряда, обрезка по неделе отчёта (без данных из будущего)
  weeks.py             стратифицированный отбор недель по фазам сезона
  bulletin_io.py       отчёт AI4Epi как набор полей; сборка отчёта из PDF статьи
  corruption/          генератор ошибок известных типов
  recompute.py         независимый пересчёт по исходному ряду (ошибки класса «Расчёт»)
scripts/
  select_weeks.py      → data/weeks.csv
  build_contexts.py    числовая часть AI4Epi для каждой недели (без LLM)
  generate_reports.py  тексты отчётов через Ollama (запускать на машине с моделью)
  corrupt_reports.py   испорченные копии + разметка data/corruption_manifest.jsonl
  audit_contexts.py    ошибки промежуточных расчётов → data/calc_errors.csv
  scan_paper_reports.py поиск настоящих ошибок в отчётах из экспериментов статьи
docs/                  материалы этапа 2
tests/                 тесты генератора и пересчёта
```

## Воспроизведение

Нужны Python 3.11+ и [Ollama](https://ollama.com) для генерации текста.

```bash
# 1. AI4Epi ставится отдельно: его код не копируется в этот репозиторий (лицензия автора)
git clone https://github.com/vnleonenko/AI_Epidemiologist.git
pip install -e ./AI_Epidemiologist

# 2. Этот пакет
pip install -e ".[test]"
pytest

# 3. Данные и недели (датасет скачивается из github.com/Mudrodum/epid-forecasting-mcp)
python scripts/select_weeks.py
python scripts/build_contexts.py          # ~2 мин на неделю, без LLM
python scripts/audit_contexts.py          # ошибки расчёта

# 4. Тексты отчётов (долго: ~10–20 мин на неделю на CPU)
ollama pull qwen3:4b
python scripts/generate_reports.py --model qwen3:4b

# 5. Испорченные копии
python scripts/corrupt_reports.py
```

Отчёты статьи для корпуса настоящих ошибок: `results.zip` из [Mudrodum/multiagent-dss-epidemic](https://github.com/Mudrodum/multiagent-dss-epidemic), распаковать PDF в `paper_reports/`, затем `python scripts/scan_paper_reports.py`.

## Данные и лицензии

Данные, сгенерированные отчёты и PDF в репозиторий не кладутся (`.gitignore`): у исходных репозиториев AI4Epi и датасета нет открытой лицензии, публикация согласуется с научным руководителем. Скрипты скачивают всё из исходных источников.
