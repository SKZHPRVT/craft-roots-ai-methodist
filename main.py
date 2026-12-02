#!/usr/bin/env python3
"""
Точка входа для прогона всех трёх частей пайплайна:
    1. verify_answer — проверка Q1–Q12
    2. recommend_program — рекомендации M1–M10
    3. calculate_materials — расчёт материалов для 5 программ × 3 размера групп
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Добавляем корень проекта в sys.path для импорта
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from craft_roots import calculate_materials, recommend_program, verify_answer


def _load_json(path: str) -> object:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _section(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    dataset = _load_json(str(base_dir / "dataset.json"))
    catalog = _load_json(str(base_dir / "catalog.json"))

    kb = dataset["knowledge_base"]
    qa_pairs = dataset["qa_pairs"]
    rec_queries = dataset["recommendation_queries"]

    # ===================================================================
    # ЧАСТЬ 1: verify_answer — Q1–Q12
    # ===================================================================
    _section("ЧАСТЬ 1: Проверка ответов (verify_answer)")

    correct = 0
    total = len(qa_pairs)

    for qa in qa_pairs:
        result = verify_answer(qa["question"], qa["answer"], kb)
        match = result["verdict"] == qa["expected"]
        if match:
            correct += 1
        status = "✓" if match else "✗"
        print(
            f"  {status} {qa['id']}: expected={qa['expected']:15s}  "
            f"got={result['verdict']:15s}  "
            f"confidence={result['confidence']:.1f}"
        )
        if result["violations"]:
            for v in result["violations"]:
                print(f"      → {v['type']}: {v['detail']}")

    print(f"\n  Итого: {correct}/{total} совпадений")

    # ===================================================================
    # ЧАСТЬ 2: recommend_program — M1–M10
    # ===================================================================
    _section("ЧАСТЬ 2: Рекомендации программ (recommend_program)")

    correct_rec = 0
    total_rec = len(rec_queries)

    for query in rec_queries:
        results = recommend_program(query["params"], catalog)
        expected_id = query["expected_top"]

        if expected_id is None:
            # Ожидаем пустой список
            match = len(results) == 0
        else:
            match = (
                len(results) > 0
                and results[0]["program_id"] == expected_id
            )

        if match:
            correct_rec += 1

        status = "✓" if match else "✗"
        top_id = results[0]["program_id"] if results else "(пусто)"
        top_score = results[0]["score"] if results else 0.0
        print(
            f"  {status} {query['id']}: expected={expected_id or '(пусто)':15s}  "
            f"got={top_id:15s}  "
            f"score={top_score:.1f}"
        )
        if results:
            for r in results[:3]:
                print(
                    f"      → {r['program_id']} score={r['score']:.1f}  "
                    f"missing={r['missing_tools']}"
                )

    print(f"\n  Итого: {correct_rec}/{total_rec} совпадений")

    # ===================================================================
    # ЧАСТЬ 3: calculate_materials — 5 программ × 3 размера групп
    # ===================================================================
    _section("ЧАСТЬ 3: Расчёт материалов (calculate_materials)")

    group_sizes = [5, 10, 25]

    for prog in catalog:
        print(f"\n  Программа: {prog['title']} ({prog['id']})")
        print(f"  {'-' * 50}")

        for n in group_sizes:
            try:
                result = calculate_materials(prog, n)
                items_str = ", ".join(
                    f"{i['name']}: {i['total_quantity']} {i['unit']}"
                    for i in result["items"]
                )
                print(f"    {n} чел. → {items_str}")
                if result["notes"]:
                    for note in result["notes"]:
                        print(f"      ⚠ {note}")
            except ValueError as exc:
                print(f"    {n} чел. → ERROR: {exc}")

    # ===================================================================
    # ИТОГ
    # ===================================================================
    _section("ИТОГ")
    print(f"  verify_answer:   {correct}/{total} ({100*correct/total:.0f}%)")
    print(f"  recommend_program: {correct_rec}/{total_rec} ({100*correct_rec/total_rec:.0f}%)")
    print(f"  calculate_materials: проверено для 5 программ × 3 размера групп")
    print()


if __name__ == "__main__":
    main()
