# Этап 2. Обзор литературы: автоматическая оценка текстов LLM

Цель обзора — понять, какие подходы к проверке сгенерированного текста существуют, какие из них брать в сравнение на этапе 6 и что из них переносится в наш метод. Каждая работа проверена по первоисточнику (arXiv / ACL Anthology / NeurIPS).

## 1. Объект исследования

**Lazutov, Leonenko (2026). Agent-Based Epidemiological Inference with Compact Language Models for Decision-Support Surveillance Reporting.** epiDAMIK @ KDD 2026. Описание AI4Epi: структурированный контекст, рассказчики по разделам, редактор, судьи. Оценка на 32 неделях и 6 компактных моделях; лучший результат у qwen3.5:9b с редактором, общий балл 91,00. Авторы сами называют оценки судей диагностическими и указывают, что формальной экспертной проверки ещё нет. **Роль:** отправная точка; наша работа проверяет именно этих судей.

**Martinson et al. (2026). Prospective multi-pathogen disease forecasting using autonomous LLM-guided tree search.** arXiv:2605.16238 (Google). LLM пишет и улучшает код прогнозных моделей гриппа, COVID-19 и RSV; судья в цикле следит, чтобы код соответствовал эпидемиологической теории. **Роль:** мотивация. Это другая задача (код прогноза, а не текст отчёта), но та же проблема: без проверки судья даёт ложное ощущение соответствия.

## 2. LLM как судья

**Zheng et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.** NeurIPS 2023 Datasets & Benchmarks. Базовая работа о подходе LLM-as-a-judge. Сильный судья (GPT-4) совпадает с людьми более чем в 80% случаев, но у судей есть смещения: позиция ответа, многословность, предпочтение своих ответов, слабые рассуждения. **Роль:** обоснование, почему судьям нельзя верить без проверки.

**Liu et al. (2023). G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment.** EMNLP 2023. Судья получает критерии, сам строит цепочку шагов оценки и заполняет форму с баллом; лучшая корреляция с людьми на суммаризации и диалогах. Авторы отмечают, что LLM-судьи склонны завышать оценки текстам, написанным LLM. **Роль:** образец «целостного» LLM-судьи; в сравнении на этапе 6 — вариант «LLM-судья на более крупной модели».

**Panickssery, Bowman, Feng (2024). LLM Evaluators Recognize and Favor Their Own Generations.** NeurIPS 2024. Модель-судья ставит своим текстам оценки выше, чем чужим, при равном качестве по мнению людей, и сила этого смещения связана со способностью узнавать свой текст. **Роль:** объясняет, почему в нашем первом прогоне (qwen3:4b и пишет, и судит) нужно было разделить модели. В экспериментах этапов 4–6 рассказчик и судья — разные модели.

**Gu et al. (2024). A Survey on LLM-as-a-Judge.** arXiv:2411.15594. Обзор, на который ссылается статья об AI4Epi. **Роль:** общая рамка для введения препринта.

## 3. Проверка фактов по отдельным утверждениям

**Min et al. (2023). FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation.** EMNLP 2023. Текст разбивается на атомарные факты (одно утверждение — одна единица информации), каждый проверяется по источнику знаний; балл — доля подтверждённых. **Роль:** главный кандидат для сравнения («проверка по отдельным утверждениям в духе FActScore» в плане). Источник знаний у нас — контекст AI4Epi и исходный ряд вместо Википедии.

**Wei et al. (2024). Long-form factuality in large language models (SAFE).** NeurIPS 2024. Развивает идею FActScore: LLM-агент разбивает ответ на факты и проверяет каждый поиском в Google; предложена мера F1@K, учитывающая и точность, и полноту. **Роль:** идея учитывать не только долю верных утверждений, но и полноту — пересекается с «пропуском ключевого факта».

**Tang, Laban, Durrett (2024). MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents.** EMNLP 2024. Маленькая модель (770M) проверяет утверждения по документу-основанию на уровне GPT-4 и в 400 раз дешевле; обучена на синтетических трудных ошибках. Авторы подчёркивают, что проверка должна ловить тонкие ошибки при низкой доле ложных тревог. **Роль:** наш случай — тоже проверка по документу-основанию (контексту). Аргумент, что для такой задачи не нужна большая модель; кандидат в сравнение, если найдётся вариант для русского языка.

**Chern et al. (2023). FacTool: Factuality Detection in Generative AI — A Tool Augmented Framework.** arXiv:2307.13528. Пять шагов: извлечь утверждения, сформулировать запросы, вызвать инструменты (поиск, интерпретатор Python и др.), собрать свидетельства, вынести вердикт. Для математических задач вычисления проверяются выполнением кода. **Роль:** **самая близкая работа к нашему методу**: утверждения проверяются инструментами, в том числе кодом. Наше отличие — проверка идёт по исходному временному ряду, а не по поиску, и ловит ошибки, уже заложенные в контекст системы (класс Р).

**Manakul, Liusie, Gales (2023). SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection.** EMNLP 2023. Без внешних данных: модель генерирует несколько ответов, и утверждения, которые не повторяются между ними, считаются вероятными галлюцинациями. **Роль:** альтернатива без источника знаний. У нас источник есть (контекст), поэтому метод скорее для сравнения и как контраст: согласованность ответов не ловит систематическую ошибку, например неверную единицу, если модель повторяет её каждый раз.

## 4. Проверка самих судей через внесённые ошибки

**Doddapaneni et al. (2024). Finding Blind Spots in Evaluator LLMs with Interpretable Checklists (FBI).** EMNLP 2024, Outstanding Paper. В ответы LLM вносятся целенаправленные искажения по четырём способностям, включая фактическую точность: 2400 искажённых ответов, 22 типа. Проверяется, снижает ли судья оценку. Кроме того, есть «нейтральные» правки, при которых оценка меняться не должна. Судьи пропускают значительную долю искажений; оценка по эталону работает лучше, чем без него. **Роль:** **методологический образец этапов 3–4**: генератор ошибок известных типов, контрольные нейтральные правки (`neutral_format`), доля найденных ошибок по типам.

## 5. Что берём в работу

| Идея | Откуда | Где у нас |
|---|---|---|
| Внесённые ошибки известных типов + нейтральные правки | FBI | генератор, этапы 3–4 |
| Разбор текста на атомарные утверждения | FActScore, SAFE | метод, этап 5 |
| Проверка утверждений инструментом/кодом | FacTool | метод, этап 5: числа, единицы, направления — кодом по ряду |
| Разделение модели-рассказчика и модели-судьи | Zheng; Panickssery | все эксперименты |
| Низкая доля ложных тревог как требование | MiniCheck | метрика на чистых отчётах и контрольных правках |
| Сравнение с целостным LLM-судьёй | G-Eval | этап 6: «LLM-судья на более крупной модели» |

## Источники

- Lazutov M., Leonenko V. Agent-Based Epidemiological Inference with Compact Language Models for Decision-Support Surveillance Reporting // epiDAMIK @ KDD 2026. Файл в проекте.
- Martinson S. et al. Prospective multi-pathogen disease forecasting using autonomous LLM-guided tree search. arXiv:2605.16238, 2026. https://arxiv.org/abs/2605.16238
- Zheng L. et al. Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena // NeurIPS 2023. https://arxiv.org/abs/2306.05685
- Liu Y. et al. G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment // EMNLP 2023. https://aclanthology.org/2023.emnlp-main.153
- Panickssery A., Bowman S. R., Feng S. LLM Evaluators Recognize and Favor Their Own Generations // NeurIPS 2024. https://arxiv.org/abs/2404.13076
- Gu J. et al. A Survey on LLM-as-a-Judge. arXiv:2411.15594, 2024.
- Min S. et al. FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation // EMNLP 2023. https://aclanthology.org/2023.emnlp-main.741
- Wei J. et al. Long-form factuality in large language models // NeurIPS 2024. https://arxiv.org/abs/2403.18802
- Tang L., Laban P., Durrett G. MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents // EMNLP 2024. https://aclanthology.org/2024.emnlp-main.499
- Chern I. et al. FacTool: Factuality Detection in Generative AI — A Tool Augmented Framework for Multi-Task and Multi-Domain Scenarios. arXiv:2307.13528, 2023. https://arxiv.org/abs/2307.13528
- Manakul P., Liusie A., Gales M. SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models // EMNLP 2023. https://aclanthology.org/2023.emnlp-main.557
- Doddapaneni S. et al. Finding Blind Spots in Evaluator LLMs with Interpretable Checklists // EMNLP 2024. https://aclanthology.org/2024.emnlp-main.911
