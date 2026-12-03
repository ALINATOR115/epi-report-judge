"""Поиск настоящих ошибок генерации в отчётах из экспериментов статьи об AI4Epi.

Отчёты лежат в results.zip репозитория github.com/Mudrodum/multiagent-dss-epidemic
(PDF, недели 15–16 2026 года, 8 моделей, черновик B и версия после редактора E).

Сканер ищет ошибки, которые видны без доступа к контексту: таблицы в PDF
рисует код, поэтому текст можно сверять с ними и с самим собой.
Найденное — кандидаты; каждое срабатывание затем проверяется вручную.

Пример:
    python scripts/scan_paper_reports.py --pdf-dir paper_reports --out data/paper_findings.csv
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

SECTION_RE = re.compile(r"^\s*(\d)\.\s+([А-ЯЁA-Z][^\n]{3,80})$", re.MULTILINE)
NUM = r"\d+(?:[.,]\d+)?"


def to_float(text: str) -> float:
    return float(text.replace(",", "."))


def pdf_text(path: Path) -> str:
    return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)


def split_sections(text: str) -> dict[str, str]:
    """Разбить текст отчёта на разделы по заголовкам «N. Название»."""

    marks = list(SECTION_RE.finditer(text))
    sections: dict[str, str] = {}
    for i, mark in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        # PDF разрывает строки посреди фраз («на 10\nтыс.»): склеиваем пробелы
        sections[mark.group(2).strip()] = re.sub(r"\s+", " ", text[mark.end():end])
    return sections


def model_and_regime(name: str) -> tuple[str, str]:
    match = re.match(r"bulletin__(B_decomposed|E_editor)_(.+?)(?: \(\d+\))?\.pdf$", name)
    if not match:
        return "?", "?"
    regime = "B" if match.group(1).startswith("B") else "E"
    model = match.group(2).replace("p5", ".5").replace("p6", ".6").replace("p7", ".7").replace("_", ":", 1)
    return model, regime


# ---------- детекторы ----------

def detect_units(section: str, text: str) -> list[str]:
    """Значения заболеваемости с «тыс.» без «на 10 тыс. населения» или с другим знаменателем."""

    hits = []
    for m in re.finditer(rf"({NUM})\s*(тыс\.?|тысяч[а-я]*)(?!\s*населения)", text):
        tail = text[m.end(): m.end() + 25]
        head = text[max(0, m.start() - 6): m.start()]
        if "на 10" in head or "10 тыс" in m.group(0):
            continue
        if re.match(r"\s*(случа|человек|населени)", tail):
            continue
        hits.append(m.group(0))
    for m in re.finditer(r"на\s+(1\s?000|тысячу|100\s?тыс[а-я.]*|100\s?000)\s+(человек|населения|жителей)", text):
        hits.append(m.group(0))
    return hits


def detect_latin(section: str, text: str) -> list[str]:
    """Доля латиницы в разделе: английский текст или утёкшие фрагменты промпта."""

    words = re.findall(r"[A-Za-zА-Яа-яЁё]{4,}", text)
    latin = [w for w in words if re.fullmatch(r"[A-Za-z]+", w)]
    allowed = {"FWHM", "SHAP", "prominence", "temp", "mean", "rollmean", "cos", "sin"}
    latin = [w for w in latin if w not in allowed and not w.startswith(("temp", "rollmean"))]
    if words and len(latin) / len(words) > 0.15:
        return [f"латиница {len(latin)}/{len(words)}: {' '.join(latin[:8])}"]
    leak = re.findall(r"\b(JSON|evidence|schema|section_text|You must|Return only|instruction)\b", text, re.I)
    return [f"след промпта: {w}" for w in leak]


def detect_percent_from_zero(section: str, text: str) -> list[str]:
    return [m.group(0) for m in re.finditer(r"(на|\+)\s*100(?:[.,]0)?\s*%", text)]


COMPARISON_RE = re.compile(
    rf"(выше|ниже|больше|меньше|превыша\w*|уступа\w*)[^.;()]{{0,120}}?\(({NUM})\s*(?:против|vs\.?|по сравнению с)\s*({NUM})\)",
)


def detect_comparisons(section: str, text: str) -> list[str]:
    """«X ниже, чем у Y (a против b)»: проверить, что знак сравнения согласован с числами."""

    hits = []
    for m in COMPARISON_RE.finditer(text):
        word, a, b = m.group(1), to_float(m.group(2)), to_float(m.group(3))
        says_higher = word.startswith(("выше", "больше", "превыша"))
        if a == b:
            continue
        if says_higher != (a > b):
            hits.append(f"«{word}», но {a:g} vs {b:g}")
    return hits


def detect_uncertainty_label(section: str, text: str) -> list[str]:
    """Уровень неопределённости в тексте против относительной ширины интервала, указанной там же."""

    rel = re.search(rf"относительн\w+\s+неопредел\w+[^%.]{{0,40}}?({NUM})\s*%", text)
    if not rel:
        return []
    value = to_float(rel.group(1))
    says_very_high = bool(re.search(r"очень высок", text))
    # Порог AI4Epi для «очень высокой»: 150% (ContextBuildConfig.uncertainty_very_high_pct_threshold)
    if value >= 150 and not says_very_high and re.search(r"высок", text):
        return [f"«высокая» при относительной неопределённости {value:g}% (система: «очень высокая»)"]
    return []


def detect_garbled(section: str, text: str) -> list[str]:
    hits = re.findall(r"\b\w{2,4}:\s+\w+ом\b", text)
    return [f"оборванное слово: {h}" for h in hits]


DETECTORS = {
    "units": detect_units,
    "language_or_prompt_leak": detect_latin,
    "percent_from_zero": detect_percent_from_zero,
    "comparison_direction": detect_comparisons,
    "uncertainty_level": detect_uncertainty_label,
    "garbled_text": detect_garbled,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, default=Path("paper_reports"))
    parser.add_argument("--out", type=Path, default=Path("data/paper_findings.csv"))
    args = parser.parse_args()

    rows, seen = [], set()
    for pdf in sorted(args.pdf_dir.glob("bulletin__*.pdf")):
        text = pdf_text(pdf)
        digest = hashlib.md5(text.encode()).hexdigest()
        if digest in seen:  # в архиве есть побайтово одинаковые копии одного прогона
            continue
        seen.add(digest)
        week = re.search(r"за (\d+) неделю (\d{4})", text)
        model, regime = model_and_regime(pdf.name)
        for section, body in split_sections(text).items():
            for kind, detector in DETECTORS.items():
                for hit in detector(section, body):
                    rows.append({
                        "file": pdf.name, "model": model, "regime": regime,
                        "week": f"{week.group(2)}-W{int(week.group(1)):02d}" if week else "?",
                        "section": section[:60], "kind": kind, "evidence": hit,
                    })
        rows.append({"file": pdf.name, "model": model, "regime": regime, "kind": "_scanned"})

    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    found = df[df["kind"] != "_scanned"]
    n_reports = (df["kind"] == "_scanned").sum()
    print(f"Уникальных отчётов: {n_reports}; срабатываний: {len(found)}")
    summary = found.groupby("kind")["file"].nunique().rename("отчётов_с_ошибкой")
    print(summary.to_string())


if __name__ == "__main__":
    main()
