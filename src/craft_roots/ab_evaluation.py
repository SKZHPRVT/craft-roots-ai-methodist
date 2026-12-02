"""
A/B-сравнение конфигураций весов скоринга и порогов confidence.

Сравнивает несколько вариантов весов (age, duration, tools) и порогов
confidence на наборе рекомендаций M1–M10.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

# Импорт модуля напрямую (не через __init__.py реэкспорт)
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "recommend_program_module",
    str(Path(__file__).resolve().parent / "recommend_program.py"),
)
rp_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rp_module)


def _load_json(path: str) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# Варианты конфигураций для сравнения
CONFIGS: list[dict[str, Any]] = [
    {
        "name": "Base (0.50/0.40/0.10)",
        "scoring": {"age_weight": 0.50, "duration_weight": 0.40, "tools_weight": 0.10},
        "thresholds": {"confidence": 0.7, "large_group": 20},
    },
    {
        "name": "Age-heavy (0.60/0.30/0.10)",
        "scoring": {"age_weight": 0.60, "duration_weight": 0.30, "tools_weight": 0.10},
        "thresholds": {"confidence": 0.7, "large_group": 20},
    },
    {
        "name": "Tools-heavy (0.40/0.30/0.30)",
        "scoring": {"age_weight": 0.40, "duration_weight": 0.30, "tools_weight": 0.30},
        "thresholds": {"confidence": 0.7, "large_group": 20},
    },
    {
        "name": "Equal (0.33/0.33/0.34)",
        "scoring": {"age_weight": 0.33, "duration_weight": 0.33, "tools_weight": 0.34},
        "thresholds": {"confidence": 0.7, "large_group": 20},
    },
    {
        "name": "High confidence (0.50/0.40/0.10, conf=0.9)",
        "scoring": {"age_weight": 0.50, "duration_weight": 0.40, "tools_weight": 0.10},
        "thresholds": {"confidence": 0.9, "large_group": 20},
    },
    {
        "name": "Low confidence (0.50/0.40/0.10, conf=0.5)",
        "scoring": {"age_weight": 0.50, "duration_weight": 0.40, "tools_weight": 0.10},
        "thresholds": {"confidence": 0.5, "large_group": 20},
    },
]

EXPECTED: dict[str, str | None] = {
    "M1": "sosna_rezb",
    "M2": "sosna_rezb",
    "M3": "dub_pletenie",
    "M4": "bereza_rospis",
    "M5": "el_mozaika",
    "M6": "lipa_vypilovka",
    "M7": None,
    "M8": None,
    "M9": "sosna_rezb",
    "M10": "bereza_rospis",
}


def evaluate_config(config: dict[str, Any]) -> dict[str, Any]:
    """
    Оценивает конфигурацию на наборе рекомендаций.

    Returns:
        Словарь с метриками: accuracy, total_score, top_programs.
    """
    # Временно заменяем путь к конфигу
    original_config_path = rp_module._CONFIG_PATH
    test_config_path = original_config_path.parent / "_ab_test_config.json"
    rp_module._CONFIG_PATH = test_config_path

    # Создаём тестовый конфиг
    full_config = {
        "scoring": config["scoring"],
        "thresholds": config["thresholds"],
        "rounding": {"precision": 1},
        "normalization": {},
        "domain_keywords": [],
        "safety_keywords": [],
    }
    with open(rp_module._CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(full_config, f)

    try:
        rec_queries = _load_json(
            str(Path(__file__).resolve().parent.parent.parent / "dataset.json")
        )["recommendation_queries"]

        correct = 0
        total = len(rec_queries)
        top_programs: list[str] = []

        for query in rec_queries:
            results = rp_module.recommend_program(query["params"], None)
            expected_id = EXPECTED[query["id"]]

            if expected_id is None:
                match = len(results) == 0
            else:
                match = (
                    len(results) > 0
                    and results[0]["program_id"] == expected_id
                )

            if match:
                correct += 1
            top_id = results[0]["program_id"] if results else "(none)"
            top_programs.append(top_id)

        accuracy = correct / total
        all_scores = []
        for query in rec_queries:
            all_scores.extend(r["score"] for r in rp_module.recommend_program(query["params"], None))
        avg_score = sum(all_scores) / max(1, len(all_scores))

        return {
            "accuracy": accuracy,
            "correct": correct,
            "total": total,
            "avg_score": round(avg_score, 4),
            "top_programs": top_programs,
        }
    finally:
        rp_module._CONFIG_PATH = original_config_path
        if test_config_path.exists():
            test_config_path.unlink()


def run_ab_evaluation() -> None:
    """Запускает A/B-сравнение всех конфигураций."""
    print("=" * 70)
    print("  A/B-СРАВНЕНИЕ КОНФИГУРАЦИЙ СКОРИНГА")
    print("=" * 70)
    print()

    results: list[dict[str, Any]] = []

    for config in CONFIGS:
        metrics = evaluate_config(config)
        metrics["name"] = config["name"]
        results.append(metrics)

        status = "✓" if metrics["accuracy"] == 1.0 else "✗"
        print(
            f"  {status} {config['name']:35s}  "
            f"accuracy={metrics['accuracy']:.0%}  "
            f"({metrics['correct']}/{metrics['total']})  "
            f"avg_score={metrics['avg_score']:.4f}"
        )

    # Сводная таблица
    print()
    print("-" * 70)
    print(f"  {'Конфигурация':35s} {'Accuracy':>10s} {'Correct':>8s} {'AvgScore':>10s}")
    print("-" * 70)
    for r in results:
        print(
            f"  {r['name']:35s} {r['accuracy']:>10.0%} {r['correct']:>8d} {r['avg_score']:>10.4f}"
        )
    print("-" * 70)

    # Лучшая конфигурация
    best = max(results, key=lambda x: x["accuracy"])
    print()
    print(f"  Лучшая конфигурация: {best['name']} (accuracy={best['accuracy']:.0%})")
    print()


if __name__ == "__main__":
    run_ab_evaluation()
