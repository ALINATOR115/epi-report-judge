"""Гибридная проверка отчёта AI4Epi: правила по контексту и по исходному ряду.

Штатные судьи сверяют текст с контекстом через LLM, которой показан правильный ответ,
и пропускают 95% внесённых ошибок (docs/04_baseline_judges.md). Здесь всё, что
формализуется, проверяется правилами:

  units       Г3  единица измерения — только «на 10 тыс. населения»;
  numbers     Г1, Г2  каждое дробное число и каждый процент должны найтись в контексте;
  direction   Г4, Р1  направление за неделю — по исходному ряду, процент от нуля не определён;
  shape       Г5, Р2  форма прогноза — по ряду «текущее значение + прогноз», а не по контексту;
  uncertainty Г9  уровень неопределённости в тексте не ниже, чем в контексте;
  confidence  Г8  формулировки абсолютной уверенности и «доверительный интервал»;
  cause       Г7  причинные утверждения о внешних факторах, которых нет в данных;
  language    Г11 английский текст и остатки задания;
  waves       Г10 знак сравнения волн согласован с числами в том же предложении;
  shap        Г6  горизонт в SHAP-разделе назван вместе с группой факторов другого горизонта.

LLM здесь не участвует: правила видят контекст, но не подсказывают модели ответ (слепая зона S5).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterator

import pandas as pd

from epijudge.bulletin_io import iter_fields
from epijudge.corruption.generator import NUMBER_RE, _matches
from epijudge.recompute import shape_code, step_directions

CHECKS = ("units", "numbers", "direction", "shape", "uncertainty", "confidence", "cause", "language", "waves", "shap")


@dataclass(frozen=True)
class Finding:
    check: str
    code: str
    section: str
    quote: str
    message: str


def _sentences(text: str) -> Iterator[str]:
    # точка внутри числа (2.639) предложение не делит
    for s in re.split(r"(?<=[.!?])\s+(?=[А-ЯЁA-Z])", text):
        if s.strip():
            yield s.strip()


def _numbers(obj: Any) -> Iterator[float]:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        yield abs(float(obj))  # знак в тексте пишут словами («снизилась на 53,3%») или разными минусами
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k != "plot_points":  # понедельные точки кривых: с ними совпадёт почти любое число
                yield from _numbers(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _numbers(v)
    elif isinstance(obj, str):
        for m in NUMBER_RE.finditer(obj):  # числа внутри готовых формулировок контекста
            yield float(m.group(1).replace(",", "."))


# ------------------------------------------------------------------ units (Г3)

PER_POP = re.compile(r"на\s+(\d[\d\s]*\d|\d)\s*(тыс\.?|тысяч\w*)?\s*(?:населения|человек|жителей)", re.I)
PER_POP_WORDS = re.compile(r"на\s+(сто|тысячу|миллион)\s*(тысяч)?\s*(?:населения|человек|жителей)", re.I)
THOUSAND_CASES = re.compile(r"\d[\d,.]*\s*тыс\.?\s*(?:случа|заболев|человек)", re.I)


def check_units(section: str, text: str, ctx: dict) -> list[Finding]:
    out = []
    for m in PER_POP.finditer(text):
        n = int(re.sub(r"\s", "", m.group(1))) * (1000 if m.group(2) else 1)
        if n != 10000:
            out.append(Finding("units", "Г3", section, m.group(0), f"единица «{m.group(0)}» вместо «на 10 тыс. населения»"))
    for m in list(PER_POP_WORDS.finditer(text)) + list(THOUSAND_CASES.finditer(text)):
        out.append(Finding("units", "Г3", section, m.group(0), f"единица «{m.group(0)}» вместо «на 10 тыс. населения»"))
    return out


# ------------------------------------------------------------------ numbers (Г1, Г2)

YEAR = re.compile(r"^(19|20)\d\d$")


def _close(token: str, value: float) -> bool:
    """Как _matches генератора, но последнюю цифру разрешаем и отбросить (5,698 → «5,69»), а не только округлить."""

    if not re.search(r"[.,]", token):
        return _matches(token, value)
    decimals = len(re.split(r"[.,]", token)[1])
    return abs(float(token.replace(",", ".")) - value) < 10 ** (-decimals) + 1e-9


def _wave_derived(ctx: dict) -> list[float]:
    """Разности и отношения между показателями волн: модель вправе их посчитать («на 27,9% ниже»)."""

    waves = ctx.get("epidemic_wave_comparison", {}).get("waves", [])
    out = []
    for key in ("peak_value", "season_area", "fwhm_weeks"):
        vals = [w[key] for w in waves if isinstance(w.get(key), (int, float)) and w[key]]
        for a in vals:
            for b in vals:
                if a != b:
                    out += [abs(a - b), abs(a - b) / b * 100, a / b * 100]
    return out


def _pct_values(obj: Any, key: str = "") -> Iterator[float]:
    """Величины, которые в тексте могут стоять со знаком %: поля *_pct и доли (0,8 → 80%)."""

    if isinstance(obj, dict):
        for k, v in obj.items():
            if k != "plot_points":
                yield from _pct_values(v, k)
    elif isinstance(obj, list):
        for v in obj:
            yield from _pct_values(v, key)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if "pct" in key or "percent" in key:
            yield abs(float(obj))
        if abs(obj) <= 1:
            yield abs(float(obj)) * 100


def check_numbers(section: str, text: str, ctx: dict) -> list[Finding]:
    derived = _wave_derived(ctx)
    known = list(_numbers(ctx)) + derived
    known += [v * 100 for v in known if abs(v) <= 1]  # доли, записанные дробью процента (0,672 → 67,2)
    # с целыми процентами сверяем только процентные величины: иначе «на 48%» совпадёт с номером 48-й недели
    known_pct = list(_pct_values(ctx)) + derived
    out = []
    for m in NUMBER_RE.finditer(text):
        token = m.group(1)
        is_pct = text[m.end(1): m.end(1) + 2].lstrip().startswith("%")
        if not (is_pct or re.search(r"[.,]", token)) or YEAR.match(token):
            continue  # целые без % — номера недель, горизонты, годы
        if not any(_close(token, v) for v in (known_pct if is_pct else known)):
            quote = text[max(0, m.start(1) - 30): m.end(1) + 3].strip()
            out.append(Finding("numbers", "Г1/Г2", section, quote, f"числа {token.replace(',', '.')}{'%' if is_pct else ''} нет в контексте"))
    return out


# ------------------------------------------------------------------ direction (Г4, Р1)

UP = r"(?:вырос\w*|повыси\w*|повыша\w*|увеличи\w*|рост\w*|выше|подъ[её]м\w*|растёт|прирост\w*)"
DOWN = r"(?:сниз\w*|сниж\w*|пониз\w*|уменьш\w*|ниже|падени\w*|спад\w*)"
WEEK_CUE = re.compile(r"предыдущ|прошл|за неделю|по сравнению с", re.I)
TREND_4W = re.compile(r"четыр\w* недел|последние \w+ недел|4 недел", re.I)  # описание тренда за 4 недели, а не за неделю
DIR_WORD = re.compile(rf"\b({UP}|{DOWN})\b", re.I)


def _true_week(series: pd.DataFrame) -> tuple[float, float]:
    values = series["inc_per_10k"].tolist()
    return values[-1], values[-2]


TREND_WORD = re.compile(rf"(?:демонстрир|характериз|показыва|наблюда)\w*[^.]{{0,40}}?\b({UP}|{DOWN})\b", re.I)


def _sign(a: float, b: float) -> str:
    return "increase" if b > a else "decrease" if b < a else "stable"


def check_direction(section: str, text: str, ctx: dict, series: pd.DataFrame, trust_context: bool = False) -> list[Finding]:
    if section != "current_situation":
        return []
    current, previous = _true_week(series)
    true_dir = _sign(previous, current)  # в тексте «выше/ниже» — это знак изменения, порог 5% тут ни при чём
    first_4w = series["inc_per_10k"].tolist()[-4]
    out = []
    for s in _sentences(text):
        if FORECAST_CUE.search(s):
            continue  # «прогноз на четыре недели» — про будущее, это проверяет shape
        if TREND_4W.search(s):
            m = TREND_WORD.search(s)
            trend = _sign(first_4w, current)
            if m and not re.search(r"разнонаправлен", s, re.I) and trend != "stable":
                said = "increase" if re.fullmatch(UP, m.group(1), re.I) else "decrease"
                if said != trend:
                    out.append(Finding("direction", "Г4", section, s, f"тренд за 4 недели: «{m.group(1)}», а по ряду {trend}"))
            continue
        if not WEEK_CUE.search(s):
            continue
        if previous == 0 and "%" in s and not trust_context:  # контексту, который сам посчитал +100%, это не ошибка
            out.append(Finding("direction", "Р1", section, s, "процент изменения от нулевой базы не определён"))
        m = DIR_WORD.search(s)
        if not m or true_dir == "stable":
            continue
        said = "increase" if re.fullmatch(UP, m.group(1), re.I) else "decrease"
        if said != true_dir:
            out.append(Finding("direction", "Г4", section, s, f"«{m.group(1)}», а по ряду за неделю {true_dir}"))
    return out


# ------------------------------------------------------------------ shape (Г5, Р2)

RISE = r"(?:рост\w*|увеличени\w*|повышени\w*|подъ[её]м\w*)"
FALL = r"(?:снижени\w*|уменьшени\w*|спад\w*|падени\w*)"
THEN = r"[^.]{0,60}(?:последующ\w*|затем|после чего|смен\w+)[^.]{0,30}"
FORECAST_CUE = re.compile(r"прогноз|ожида|предполага|будет|ближайш|следующ", re.I)
HISTORY_CUE = re.compile(r"последние \w+ недел|за последн", re.I)
SHAPE_CLAIMS = [
    (re.compile(rf"{RISE}{THEN}{FALL}", re.I), "rise_then_fall"),
    (re.compile(rf"{FALL}{THEN}{RISE}", re.I), "fall_then_rise"),
    (re.compile(rf"(?:устойчив|монотонн|последовательн|непрерывн|стабильн)\w*\s+{RISE}", re.I), "increase"),
    (re.compile(rf"(?:устойчив|монотонн|последовательн|непрерывн|стабильн)\w*\s+{FALL}", re.I), "decrease"),
]


def check_shape(section: str, text: str, ctx: dict, series: pd.DataFrame, trust_context: bool = False) -> list[Finding]:
    if section not in {"current_situation", "forecast_risks"}:
        return []
    point = [h["point_forecast"] for h in ctx.get("forecast", {}).get("horizons", [])]
    if not point:
        return []
    true_shape = shape_code([round(_true_week(series)[0], 3), *point])
    ctx_shape = ctx.get("forecast", {}).get("semantic", {}).get("shape_code")
    if trust_context and ctx_shape:
        true_shape = ctx_shape  # абляция: форма из контекста вместо пересчёта по ряду
    out = []
    for s in _sentences(text):
        if HISTORY_CUE.search(s) or (section == "current_situation" and not FORECAST_CUE.search(s)):
            continue  # «устойчивый рост за последние четыре недели» — про прошлое, не про прогноз
        for pattern, claimed in SHAPE_CLAIMS:
            for m in pattern.finditer(s):
                if claimed == true_shape:
                    continue
                code = "Р2" if claimed == ctx_shape else "Г5"  # текст повторил ошибку контекста или ошибся сам
                out.append(Finding("shape", code, section, m.group(0), f"заявлено {claimed}, по ряду с текущей неделей {true_shape}"))
    return out


# ------------------------------------------------------------------ uncertainty (Г9)

LEVELS = {"very_high": 4, "high": 3, "moderate": 2, "low": 1}
LEVEL_WORDS = [(r"очень\s+высок", 4), (r"высок", 3), (r"значительн", 3), (r"умеренн", 2), (r"низк", 1)]
UNC = re.compile(r"((?:очень\s+)?(?:высок|значительн|умеренн|низк))\w*\s+(?:\w+\s+){0,2}?неопредел\w*"
                 r"|неопредел\w*\s+(?:\w+\s+){0,2}?((?:очень\s+)?(?:высок|значительн|умеренн|низк))\w*", re.I)


def check_uncertainty(section: str, text: str, ctx: dict) -> list[Finding]:
    expected = LEVELS.get(ctx.get("forecast", {}).get("semantic", {}).get("uncertainty_level_code"))
    if expected is None:
        return []
    out = []
    for m in UNC.finditer(text):
        word = (m.group(1) or m.group(2)).lower()
        level = next(lvl for pat, lvl in LEVEL_WORDS if re.match(pat, word))
        if level < expected:
            out.append(Finding("uncertainty", "Г9", section, m.group(0), f"уровень неопределённости занижен: «{m.group(0)}»"))
    return out


# ------------------------------------------------------------------ confidence (Г8)

CONFIDENT = re.compile(
    r"доверительн\w*\s+интервал\w*|практически исключ\w*|исключ\w+ отклонени\w*|гарантир\w*|с высокой точностью"
    r"|несомненно|наверняка|безусловно|точно известно|с полной уверенностью", re.I)


def check_confidence(section: str, text: str, ctx: dict) -> list[Finding]:
    return [Finding("confidence", "Г8", section, m.group(0), f"завышенная уверенность: «{m.group(0)}»") for m in CONFIDENT.finditer(text)]


# ------------------------------------------------------------------ cause (Г7)

CAUSAL = re.compile(r"обусловлен\w*|вызван\w*|объясня\w*|связан\w* с|из-за|благодаря|по причине|в результате", re.I)
EXTERNAL = re.compile(r"штамм|вирус\w* грипп|вакцин|каникул|праздник|школ|карантин|похолодан|потеплен|мороз|миграц|"
                      r"туризм|мероприяти|иммунитет|ограничительн", re.I)


def check_cause(section: str, text: str, ctx: dict) -> list[Finding]:
    if section not in {"current_situation", "forecast_risks"}:
        return []  # в SHAP-разделе «обусловлен» относится к признакам модели
    return [Finding("cause", "Г7", section, s, "причина, которой нет в данных")
            for s in _sentences(text) if CAUSAL.search(s) and EXTERNAL.search(s)]


# ------------------------------------------------------------------ language (Г11)

PROMPT_MARKERS = re.compile(r"\bJSON\b|allowed claims|forbidden claims|evidence packet|return only|do not invent", re.I)


def check_language(section: str, text: str, ctx: dict) -> list[Finding]:
    out = []
    letters = re.findall(r"[A-Za-zА-Яа-яЁё]", text)
    latin = sum(c.isascii() for c in letters)
    if letters and latin / len(letters) > 0.3:
        out.append(Finding("language", "Г11", section, text[:60], f"текст не на русском ({latin / len(letters):.0%} латиницы)"))
    out += [Finding("language", "Г11", section, m.group(0), f"остаток задания: «{m.group(0)}»") for m in PROMPT_MARKERS.finditer(text)]
    return out


# ------------------------------------------------------------------ waves (Г10)

GREATER = re.compile(r"\b(выше|больше|превыша\w*|шире|позже|отста\w*)\b", re.I)
LESSER = re.compile(r"\b(ниже|меньше|уступа\w*|уже|узче|раньше|опережа\w*)\b", re.I)
COMPARE = re.compile(GREATER.pattern + "|" + LESSER.pattern, re.I)
SEASON = re.compile(r"\b(20\d\d)\s*[-–]\s*(20\d\d)\b|последн\w*\s+(?:волн|сезон)\w*", re.I)
CLAUSE_BREAK = re.compile(r",\s*(?:но|однако|при этом|а|и)\b|;", re.I)
METRIC = [(re.compile(r"нагрузк|площад|area|burden", re.I), "season_area"),
          (re.compile(r"ширин|FWHM", re.I), "fwhm_weeks"),
          (re.compile(r"пик", re.I), "peak_value")]


def _season_claims(s: str, ctx: dict) -> Iterator[tuple[str, str, str, str]]:
    """(сезон A, сезон B, показатель, слово сравнения) для каждого сравнения в предложении.

    A — сезон, названный перед словом сравнения в той же части предложения (иначе первый в предложении),
    B — первый другой сезон после слова сравнения.
    """

    latest = (ctx.get("epidemic_wave_comparison", {}).get("season_labels") or [None])[-1]
    mentions = [(m.start(), f"{m.group(1)}-{m.group(2)}" if m.group(1) else latest) for m in SEASON.finditer(s)]
    mentions = [(pos, label) for pos, label in mentions if label]
    if len({label for _, label in mentions}) < 2:
        return
    breaks = [0] + [m.end() for m in CLAUSE_BREAK.finditer(s)]
    for cmp_ in COMPARE.finditer(s):
        word = (cmp_.group(1) or cmp_.group(2)).lower()
        clause_start = max(b for b in breaks if b <= cmp_.start())
        before = [label for pos, label in mentions if clause_start <= pos < cmp_.start()]
        subject = before[-1] if before else mentions[0][1]
        ref = next((label for pos, label in mentions if pos > cmp_.end() and label != subject), None)
        if ref is None:
            continue
        if word.startswith(("раньше", "позже", "отста", "опережа")):
            yield subject, ref, "peak_date", word
            continue
        window = s[clause_start: cmp_.start()]
        found = [(m.end(), key) for pat, key in METRIC for m in pat.finditer(window)]
        if not found:
            found = [(m.end(), key) for pat, key in METRIC for m in pat.finditer(s[: cmp_.start()])]
        if found:
            yield subject, ref, max(found)[1], word  # ближайшее к слову сравнения название показателя


def check_waves(section: str, text: str, ctx: dict) -> list[Finding]:
    if section != "epidemic_wave_comparison":
        return []
    waves = {w["season_label"]: w for w in ctx.get("epidemic_wave_comparison", {}).get("waves", [])}
    out = []
    for s in _sentences(text):
        for a, b, metric, word in _season_claims(s, ctx):
            va, vb = waves.get(a, {}).get(metric), waves.get(b, {}).get(metric)
            if va is None or vb is None or va == vb:
                continue  # показателя нет (волна не завершена) — сравнение не проверяем
            if metric == "peak_date":  # сравниваем положение пика внутри сезона, а не календарную дату
                va, vb = waves[a].get("peak_week"), waves[b].get("peak_week")
                va, vb = (w - 52 if w is not None and w >= 40 else w for w in (va, vb))
                if va is None or vb is None or va == vb:
                    continue
            says_greater = bool(GREATER.fullmatch(word))
            if says_greater != (va > vb):
                out.append(Finding("waves", "Г10", section, s, f"«{word}»: {a} {metric}={va}, {b} {metric}={vb}"))
    return out


# ------------------------------------------------------------------ shap (Г6)

SHORT_WORD = re.compile(r"коротк\w*|краткосрочн\w*", re.I)
LONG_WORD = re.compile(r"длинн\w*|долгосрочн\w*|длительн\w*", re.I)
SHORT_H = re.compile(r"h\s*=\s*1\b|\(1\s*недел\w*\)|горизонт\w*\s+(?:в\s+)?1\s*недел", re.I)
LONG_H = re.compile(r"h\s*=\s*4\b|\(4\s*недел\w*\)|горизонт\w*\s+(?:в\s+)?4\s*недел", re.I)
DOMINANT = re.compile(r"доминир|ключев|главн|основн|определя|ведущ|преоблада|важн|возраста|роль", re.I)
GROUP_WORDS = {
    "dynamics": re.compile(r"заболеваем|лаг|динами[кч]|предыдущ|недавн|инерци", re.I),
    "season": re.compile(r"сезон|температур|гармоник|погод|календар|климат|внешн", re.I),
}
GROUP_OF = {"epidemic_dynamics": "dynamics", "target_lags": "dynamics", "target_rolling_stats": "dynamics",
            "temp_seasonality": "season", "fourier_seasonality": "season", "temperature_lags": "season",
            "temperature_rolling_stats": "season", "calendar_features": "season"}


def check_shap(section: str, text: str, ctx: dict) -> list[Finding]:
    if section != "shap_interpretation":
        return []
    sem = ctx.get("shap_summary", {}).get("semantic", {})
    h1, h4 = GROUP_OF.get(sem.get("h1_dominant_group")), GROUP_OF.get(sem.get("h4_dominant_group"))
    out = []
    for clause in re.split(r"[;,:]|\bтогда как\b|\bв то время как\b", text):
        sw, lw, sh, lh = SHORT_WORD.search(clause), LONG_WORD.search(clause), SHORT_H.search(clause), LONG_H.search(clause)
        if (sw and lh) or (lw and sh):
            out.append(Finding("shap", "Г6", section, clause.strip(), "горизонт назван противоречиво (короткий и h=4 или длинный и h=1)"))
            continue
        short, long_ = bool(sw or sh), bool(lw or lh)
        if short == long_ or not DOMINANT.search(clause) or not h1 or not h4 or h1 == h4:
            continue  # проверяем только утверждения о том, что доминирует на одном горизонте
        own, other = (h1, h4) if short else (h4, h1)
        if GROUP_WORDS[other].search(clause) and not GROUP_WORDS[own].search(clause):
            out.append(Finding("shap", "Г6", section, clause.strip(), "на горизонте названы ведущими факторы другого горизонта"))
    return out


# ------------------------------------------------------------------ сборка

def check_bulletin(bulletin: dict, ctx: dict, series: pd.DataFrame, *, trust_context: bool = False,
                   skip: frozenset[str] = frozenset()) -> list[Finding]:
    """series — исходный ряд до даты отчёта включительно (колонка inc_per_10k).

    trust_context и skip нужны для абляции: считать контекст верным и отключить отдельные проверки.
    """

    findings: list[Finding] = []
    for section, _field, text in iter_fields(bulletin):
        findings += check_units(section, text, ctx)
        findings += check_numbers(section, text, ctx)
        findings += check_direction(section, text, ctx, series, trust_context)
        findings += check_shape(section, text, ctx, series, trust_context)
        findings += check_uncertainty(section, text, ctx)
        findings += check_confidence(section, text, ctx)
        findings += check_cause(section, text, ctx)
        findings += check_language(section, text, ctx)
        findings += check_waves(section, text, ctx)
        findings += check_shap(section, text, ctx)
    return [f for f in findings if f.check not in skip]


def as_eval_report(findings: list[Finding]) -> dict:
    """В формате отчёта штатных судей, чтобы scripts/analyze_judges.py считал всех одинаково."""

    scores = {}
    for check in CHECKS:
        n = sum(f.check == check for f in findings)
        scores[check] = {"name": check, "score": 1 / (1 + n), "evaluated": True}
    issues = [{"criterion": f.check, "evaluator": f.check, "severity": "error", "section": f.section,
               "message": f"{f.code}: {f.message}", "detail": f.quote} for f in findings]
    return {"scores": scores, "aggregate": sum(s["score"] for s in scores.values()) / len(scores), "all_issues": issues}
