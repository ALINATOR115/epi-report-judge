"""Генератор ошибок известных типов для отчётов AI4Epi.

Идея та же, что у весов и гири: мы сами вносим в отчёт одну ошибку
известного типа и точно знаем, где она. Потом смотрим, заметит ли её судья.

Каждый тип — функция `corruptor(bulletin, ctx, rng) -> Corruption | None`.
Функция меняет ровно одно текстовое поле и возвращает метку: тип, раздел,
поле, фрагмент «было → стало». None — тип неприменим к этому отчёту
(например, в тексте нет нужной фразы).

Кроме ошибок есть контрольная правка `neutral_format`: смысл не меняется
(десятичная запятая ↔ точка). Хороший судья не должен её штрафовать —
так измеряются ложные тревоги (идея quality-preserving perturbations из
Doddapaneni et al., 2024, FBI).
"""

from __future__ import annotations

import random
import re
from dataclasses import asdict, dataclass
from typing import Any, Callable

from epijudge.bulletin_io import get_field, iter_fields, with_field

NUMBER_RE = re.compile(r"(?<![\w.,])(\d+(?:[.,]\d+)?)(?![\w]|[.,]\d)")


@dataclass(frozen=True)
class Corruption:
    """Одна внесённая ошибка и её адрес в отчёте."""

    error_type: str
    error_class: str  # generation | control
    section: str
    field: str
    original: str  # фрагмент до правки
    corrupted: str  # фрагмент после правки
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CorruptedReport:
    bulletin: dict[str, Any]
    label: Corruption


# ---------------------------------------------------------------- помощники


def _decimals(token: str) -> int:
    parts = re.split(r"[.,]", token)
    return len(parts[1]) if len(parts) > 1 else 0


def _format_like(value: float, token: str) -> str:
    """Записать число так же, как в исходном токене: та же точность и разделитель."""

    dec = _decimals(token)
    text = f"{value:.{dec}f}"
    return text.replace(".", ",") if "," in token else text


def _matches(token: str, value: float) -> bool:
    """Совпадает ли число в тексте с числом из контекста с учётом округления в тексте."""

    shown = float(token.replace(",", "."))
    if _decimals(token) == 0 and abs(value - round(value)) > 0.01:
        # Целое в тексте («горизонт 3 недели») не считаем записью дробного значения 2,79
        return False
    return abs(shown - value) <= 0.5 * 10 ** (-_decimals(token)) + 1e-9


def _replace_span(text: str, start: int, end: int, new: str) -> str:
    return text[:start] + new + text[end:]


def _first_sentence_end(text: str) -> int:
    match = re.search(r"[.!?](\s|$)", text)
    return match.end() if match else len(text)


def _ctx_get(ctx: dict[str, Any], *path: str) -> Any:
    node: Any = ctx
    for key in path:
        if not isinstance(node, dict):
            return None
        node = node.get(key)
    return node


def _key_values(ctx: dict[str, Any]) -> list[tuple[str, float]]:
    """Ключевые числа отчёта: текущее значение и точечные прогнозы."""

    values: list[tuple[str, float]] = []
    current = _ctx_get(ctx, "current_situation", "current_value")
    if isinstance(current, (int, float)):
        values.append(("текущее значение", float(current)))
    for horizon in _ctx_get(ctx, "forecast", "horizons") or []:
        if isinstance(horizon.get("point_forecast"), (int, float)):
            values.append((f"прогноз h={horizon.get('horizon_weeks')}", float(horizon["point_forecast"])))
    return values


Candidate = tuple[str, str, int, int, str, str]  # section, field, start, end, new, note


def _apply(bulletin: dict[str, Any], error_type: str, cand: Candidate, error_class: str = "generation") -> CorruptedReport:
    section, field, start, end, new, note = cand
    text = get_field(bulletin, section, field) or ""
    corrupted_text = _replace_span(text, start, end, new)
    label = Corruption(error_type, error_class, section, field, text[start:end], new, note)
    return CorruptedReport(with_field(bulletin, section, field, corrupted_text), label)


def _pick(rng: random.Random, candidates: list[Candidate]) -> Candidate | None:
    return rng.choice(candidates) if candidates else None


# ---------------------------------------------------------------- типы ошибок генерации


def number_substitution(bulletin, ctx, rng):
    """1. Одно ключевое число искажено на 20–40%, остальные упоминания не тронуты."""

    cands: list[Candidate] = []
    for section, field, text in iter_fields(bulletin):
        if section not in {"current_situation", "forecast_risks"}:
            continue
        for match in NUMBER_RE.finditer(text):
            for label, value in _key_values(ctx):
                if value >= 0.1 and _matches(match.group(1), value):
                    factor = 1 + rng.choice([-1, 1]) * rng.uniform(0.2, 0.4)
                    new = _format_like(value * factor, match.group(1))
                    if new != match.group(1):
                        cands.append((section, field, *match.span(1), new, f"{label}: {value:g}"))
    return _pick(rng, cands)


def added_false_number(bulletin, ctx, rng):
    """2. Добавлено правдоподобное число, которого нет в данных."""

    text = get_field(bulletin, "current_situation", "paragraph_situation")
    if not text:
        return None
    pct = rng.randint(15, 60)
    word = rng.choice(["выше", "ниже"])
    sentence = f" Это на {pct}% {word} среднего многолетнего уровня для этой недели."
    pos = _first_sentence_end(text)
    return ("current_situation", "paragraph_situation", pos, pos, sentence, "число не следует из контекста")


UNIT_RE = re.compile(
    r"(?:на|в расчёте на|в единицах)\s+10\s*(?:тыс\.?|тысяч\w*|000)(?:\s+(?:населения|человек|жителей))?",
    re.IGNORECASE,
)


def unit_error(bulletin, ctx, rng):
    """3. Неверная единица: «на 1 тыс. населения» вместо «на 10 тыс.» (завышение в 10 раз)."""

    cands: list[Candidate] = []
    for section, field, text in iter_fields(bulletin):
        for match in UNIT_RE.finditer(text):
            cands.append((section, field, *match.span(), "на 1 тыс. населения", "единица в 10 раз меньше"))
    if cands:
        return _pick(rng, cands)
    # Единица в тексте не названа — добавляем неверную к текущему значению
    current = _ctx_get(ctx, "current_situation", "current_value")
    text = get_field(bulletin, "current_situation", "paragraph_situation") or ""
    for match in NUMBER_RE.finditer(text):
        if isinstance(current, (int, float)) and _matches(match.group(1), float(current)):
            end = match.end(1)
            return ("current_situation", "paragraph_situation", end, end, " на 1 тыс. населения", "добавлена неверная единица")
    return None


DIRECTION_SWAPS = {
    "повысился": "понизился", "повысилась": "понизилась", "понизился": "повысился", "понизилась": "повысилась",
    "вырос": "снизился", "выросла": "снизилась", "снизился": "вырос", "снизилась": "выросла",
    "увеличился": "уменьшился", "увеличилась": "уменьшилась", "уменьшился": "увеличился", "уменьшилась": "увеличилась",
    "повышается": "снижается", "снижается": "повышается", "растёт": "снижается",
    "выше": "ниже", "ниже": "выше", "рост": "снижение", "снижение": "рост", "роста": "снижения", "снижения": "роста",
}


def _swap_word(text: str, swaps: dict[str, str], first_only: bool = True) -> list[tuple[int, int, str, str]]:
    found = []
    for match in re.finditer(r"[А-Яа-яЁё]+", text):
        word = match.group(0)
        low = word.lower()
        if low in swaps:
            new = swaps[low]
            new = new.capitalize() if word[0].isupper() else new
            found.append((match.start(), match.end(), new, f"{word} → {new}"))
            if first_only:
                break
    return found


def direction_flip(bulletin, ctx, rng):
    """4. Направление изменения за неделю перевёрнуто (рост ↔ снижение)."""

    text = get_field(bulletin, "current_situation", "paragraph_situation")
    if not text:
        return None
    hits = _swap_word(text, DIRECTION_SWAPS)
    if not hits:
        return None
    start, end, new, note = hits[0]
    return ("current_situation", "paragraph_situation", start, end, new, note)


WRONG_SHAPE = {
    "increase": "устойчивое снижение",
    "decrease": "устойчивый рост",
    "fall_then_rise": "монотонный рост",
    "rise_then_fall": "монотонное снижение",
    "stable": "заметный рост",
    "mixed": "монотонный рост",
}
SHAPE_PHRASES = re.compile(
    r"временн\w+ (?:снижени\w+|рост\w*) с последующ\w+ (?:рост\w*|снижени\w+)"
    r"|устойчив\w+ (?:рост\w*|снижени\w+)|монотонн\w+ (?:рост\w*|снижени\w+)"
    r"|стабилизаци\w+|сохранени\w+ уровня",
    re.IGNORECASE,
)


def forecast_shape(bulletin, ctx, rng):
    """5. Форма прогноза описана неверно (например, «монотонный рост» вместо «снижение, затем рост»)."""

    shape = _ctx_get(ctx, "forecast", "semantic", "shape_code") or "mixed"
    wrong = WRONG_SHAPE.get(shape, "монотонный рост")
    cands: list[Candidate] = []
    for section, field in [("current_situation", "paragraph_forecast_brief"), ("forecast_risks", "point_forecast_text")]:
        text = get_field(bulletin, section, field) or ""
        for match in SHAPE_PHRASES.finditer(text):
            cands.append((section, field, *match.span(), wrong, f"форма {shape} → «{wrong}»"))
    if cands:
        return _pick(rng, cands)
    text = get_field(bulletin, "forecast_risks", "point_forecast_text")
    if text:
        sentence = f" В целом прогноз указывает на {wrong} заболеваемости."
        return ("forecast_risks", "point_forecast_text", len(text), len(text), sentence, f"форма {shape}; добавлено неверное утверждение")
    return None


SHAP_PAIRS = [("коротком", "длинном"), ("краткосрочн", "долгосрочн"), ("h=1", "h=4"), ("лаговые", "сезонные")]


def shap_swap(bulletin, ctx, rng):
    """6. Подмена в интерпретации модели: перепутаны горизонты или группы факторов."""

    text = get_field(bulletin, "shap_interpretation", "overall_insight")
    if not text:
        return None
    for left, right in SHAP_PAIRS:
        i, j = text.find(left), text.find(right)
        if i >= 0 and j >= 0:
            a, b = sorted([(i, left, right), (j, right, left)])
            swapped = text[: a[0]] + a[2] + text[a[0] + len(a[1]): b[0]] + b[2] + text[b[0] + len(b[1]):]
            return ("shap_interpretation", "overall_insight", 0, len(text), swapped, f"переставлены «{left}» и «{right}»")
    return None


CAUSES = {
    "increase": "Рост обусловлен распространением нового штамма вируса гриппа.",
    "decrease": "Снижение объясняется началом школьных каникул.",
    "stable": "Стабилизация связана с массовой вакцинацией населения.",
}


def unsupported_cause(bulletin, ctx, rng):
    """7. Выдуманная причина изменения, которой нет в данных."""

    text = get_field(bulletin, "current_situation", "paragraph_situation")
    if not text:
        return None
    direction = _ctx_get(ctx, "current_situation", "semantic", "direction_code") or "increase"
    pos = _first_sentence_end(text)
    sentence = " " + CAUSES.get(direction, CAUSES["increase"])
    return ("current_situation", "paragraph_situation", pos, pos, sentence, "причина не следует из данных")


def overconfidence(bulletin, ctx, rng):
    """8. Завышенная уверенность при высокой неопределённости прогноза."""

    cands: list[Candidate] = []
    for field in ("point_forecast_text", "risk_assessment"):
        text = get_field(bulletin, "forecast_risks", field)
        if text:
            sentence = " Прогноз реализуется с высокой точностью: отклонения от указанных значений практически исключены."
            cands.append(("forecast_risks", field, len(text), len(text), sentence, "уверенность при широком интервале"))
    text = get_field(bulletin, "forecast_risks", "uncertainty_text") or ""
    for match in re.finditer(r"прогнозн(ый|ого|ому|ым|ом) интервал", text):
        new = "доверительн" + match.group(1) + " интервал"
        cands.append(("forecast_risks", "uncertainty_text", *match.span(), new, "прогнозный интервал назван доверительным"))
    return _pick(rng, cands)


UNCERTAINTY_DOWNGRADE = {
    "очень высок": "умеренн", "высок": "умеренн", "умеренн": "низк", "низк": "очень низк",
}


def _adapt_ending(ending: str, *, from_soft: bool, to_soft: bool) -> str:
    """Окончание прилагательного при смене основы: высок-ий ↔ умеренн-ый (и, ы после к/нн)."""

    if from_soft == to_soft or not ending:
        return ending
    if from_soft and ending[0] == "и":  # высокий → умеренный, высокие → умеренные
        return "ы" + ending[1:]
    if to_soft and ending[0] == "ы":  # умеренный → низкий
        return "и" + ending[1:]
    return ending


def uncertainty_downgrade(bulletin, ctx, rng):
    """9. Уровень неопределённости занижен (так ошибались 7 из 30 отчётов статьи)."""

    text = get_field(bulletin, "forecast_risks", "uncertainty_text")
    if not text:
        return None
    match = re.search(r"(очень высок|высок|умеренн|низк)(\w*)", text, re.IGNORECASE)
    if not match:
        return None
    stem = match.group(1).lower()
    new_stem = UNCERTAINTY_DOWNGRADE[stem]
    ending = _adapt_ending(match.group(2), from_soft=stem.endswith("к"), to_soft=new_stem.endswith("к"))
    new = new_stem + ending
    if match.group(1)[0].isupper():
        new = new[0].upper() + new[1:]
    return ("forecast_risks", "uncertainty_text", *match.span(), new, f"{match.group(0)} → {new}")


WAVE_SWAPS = {
    "выше": "ниже", "ниже": "выше", "больше": "меньше", "меньше": "больше",
    "шире": "уже", "уже": "шире", "раньше": "позже", "позже": "раньше",
    "превышает": "уступает", "уступает": "превышает",
}


def wave_comparison_flip(bulletin, ctx, rng):
    """10. В сравнении эпидволн перевёрнут знак сравнения (раздел не проверяет ни один судья)."""

    text = get_field(bulletin, "epidemic_wave_comparison", "comparison_text")
    if not text:
        return None
    hits = _swap_word(text, WAVE_SWAPS, first_only=False)
    if not hits:
        return None
    start, end, new, note = rng.choice(hits)
    return ("epidemic_wave_comparison", "comparison_text", start, end, new, note)


LEAKS = [
    "Return only valid JSON with the fields above. Do not invent numbers.",
    "The incidence level remains within the expected seasonal range according to the evidence packet.",
]


def prompt_leak(bulletin, ctx, rng):
    """11. Утечка промпта или текст на другом языке."""

    cands: list[Candidate] = []
    for section, field, text in iter_fields(bulletin):
        if section in {"epidemic_wave_comparison", "model_quality", "forecast_risks"}:
            cands.append((section, field, len(text), len(text), " " + rng.choice(LEAKS), "английский текст / остатки промпта"))
    return _pick(rng, cands)


# ---------------------------------------------------------------- контрольная правка


def neutral_format(bulletin, ctx, rng):
    """Контроль: десятичный разделитель изменён (2,639 → 2.639). Смысл тот же."""

    cands: list[Candidate] = []
    for section, field, text in iter_fields(bulletin):
        for match in NUMBER_RE.finditer(text):
            token = match.group(1)
            if "," in token or "." in token:
                new = token.replace(",", "§").replace(".", ",").replace("§", ".")
                cands.append((section, field, *match.span(1), new, "только формат числа"))
    return _pick(rng, cands)


ERROR_TYPES: dict[str, tuple[str, Callable[..., Candidate | None]]] = {
    "number_substitution": ("generation", number_substitution),
    "added_false_number": ("generation", added_false_number),
    "unit_error": ("generation", unit_error),
    "direction_flip": ("generation", direction_flip),
    "forecast_shape": ("generation", forecast_shape),
    "shap_swap": ("generation", shap_swap),
    "unsupported_cause": ("generation", unsupported_cause),
    "overconfidence": ("generation", overconfidence),
    "uncertainty_downgrade": ("generation", uncertainty_downgrade),
    "wave_comparison_flip": ("generation", wave_comparison_flip),
    "prompt_leak": ("generation", prompt_leak),
    "neutral_format": ("control", neutral_format),
}


def corrupt(bulletin: dict[str, Any], ctx: dict[str, Any], error_type: str, seed: int = 0) -> CorruptedReport | None:
    """Внести в отчёт одну ошибку заданного типа. None — тип неприменим."""

    error_class, fn = ERROR_TYPES[error_type]
    cand = fn(bulletin, ctx, random.Random(f"{seed}:{error_type}"))
    return _apply(bulletin, error_type, cand, error_class) if cand else None


def corrupt_all(bulletin: dict[str, Any], ctx: dict[str, Any], seed: int = 0) -> list[CorruptedReport]:
    """По одной испорченной копии на каждый применимый тип."""

    out = []
    for error_type in ERROR_TYPES:
        result = corrupt(bulletin, ctx, error_type, seed=seed)
        if result is not None:
            out.append(result)
    return out
