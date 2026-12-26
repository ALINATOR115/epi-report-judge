"""Чтение оценок из eval_*/<метка>.json. Спецификация «a+b» объединяет находки нескольких оценщиков."""

from __future__ import annotations

import json
from pathlib import Path


def load_eval(bdir: Path, spec: str, label: str) -> dict | None:
    reports = []
    for name in spec.split("+"):
        path = bdir / name / f"{label}.json"
        if not path.exists():
            return None
        reports.append(json.loads(path.read_text(encoding="utf-8")))
    scores: dict[str, dict] = {}
    for rep in reports:
        for k, v in rep["scores"].items():
            old = scores.get(k)
            scores[k] = v if old is None else {**v, "score": min(old["score"], v["score"]), "evaluated": old["evaluated"] and v["evaluated"]}
    return {"scores": scores, "all_issues": [i for rep in reports for i in rep["all_issues"]]}
