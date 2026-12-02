"""
Полный набор тестов для модуля интеллектуальной обработки данных
цифровой образовательной платформы «Корни ремесла».

Покрывает:
    - Q1–Q12: verify_answer
    - M1–M10: recommend_program
    - Расчёт материалов для всех 5 программ на 5/10/25 участниках
    - Граничные случаи: ValueError, строковые возрасты, None инструменты,
      materials_calc=None, опечатки в материалах
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# Добавляем корень проекта в sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from craft_roots import calculate_materials, recommend_program, verify_answer

# ---------------------------------------------------------------------------
# Загрузка данных
# ---------------------------------------------------------------------------

_BASE = Path(__file__).resolve().parent.parent
with open(_BASE / "dataset.json", encoding="utf-8") as fh:
    _DATASET = json.load(fh)

with open(_BASE / "catalog.json", encoding="utf-8") as fh:
    _CATALOG = json.load(fh)

KB = _DATASET["knowledge_base"]
QA_PAIRS = _DATASET["qa_pairs"]
REC_QUERIES = _DATASET["recommendation_queries"]


# ===================================================================
# ЧАСТЬ 1: verify_answer — Q1–Q12
# ===================================================================

class TestVerifyAnswer:
    """Тесты проверки ответов на вопросы Q1–Q12."""

    @pytest.mark.parametrize(
        "qa_idx,expected_verdict",
        [
            (0, "consistent"),   # Q1
            (1, "inconsistent"), # Q2
            (2, "consistent"),   # Q3
            (3, "inconsistent"), # Q4
            (4, "consistent"),   # Q5
            (5, "out_of_scope"), # Q6
            (6, "inconsistent"), # Q7
            (7, "consistent"),   # Q8
            (8, "consistent"),   # Q9
            (9, "inconsistent"), # Q10
            (10, "inconsistent"),# Q11
            (11, "out_of_scope"),# Q12
        ],
    )
    def test_verdict_matches_expected(self, qa_idx: int, expected_verdict: str) -> None:
        qa = QA_PAIRS[qa_idx]
        result = verify_answer(qa["question"], qa["answer"], KB)
        assert result["verdict"] == expected_verdict, (
            f"{qa['id']}: expected {expected_verdict}, got {result['verdict']}"
        )

    def test_confidence_range(self) -> None:
        """confidence всегда в диапазоне [0.0, 1.0]."""
        for qa in QA_PAIRS:
            result = verify_answer(qa["question"], qa["answer"], KB)
            assert 0.0 <= result["confidence"] <= 1.0

    def test_violations_structure(self) -> None:
        """violations — список словарей с ключами type и detail."""
        for qa in QA_PAIRS:
            result = verify_answer(qa["question"], qa["answer"], KB)
            assert isinstance(result["violations"], list)
            for v in result["violations"]:
                assert "type" in v
                assert "detail" in v
                assert isinstance(v["type"], str)
                assert isinstance(v["detail"], str)

    def test_out_of_scope_has_no_violations(self) -> None:
        """out_of_scope всегда имеет пустой список нарушений."""
        for qa in QA_PAIRS:
            result = verify_answer(qa["question"], qa["answer"], KB)
            if result["verdict"] == "out_of_scope":
                assert result["violations"] == []

    def test_safety_violation_type(self) -> None:
        """Q4 должен иметь нарушение типа safety_violation."""
        result = verify_answer(QA_PAIRS[3]["question"], QA_PAIRS[3]["answer"], KB)
        types = [v["type"] for v in result["violations"]]
        assert "safety_violation" in types

    def test_fact_error_type(self) -> None:
        """Q2 и Q7 должны иметь нарушение типа fact_error."""
        for idx in [1, 6]:
            result = verify_answer(QA_PAIRS[idx]["question"], QA_PAIRS[idx]["answer"], KB)
            types = [v["type"] for v in result["violations"]]
            assert "fact_error" in types

    def test_unsupported_claim_type(self) -> None:
        """Q10 и Q11 должны иметь нарушение типа unsupported_claim."""
        for idx in [9, 10]:
            result = verify_answer(QA_PAIRS[idx]["question"], QA_PAIRS[idx]["answer"], KB)
            types = [v["type"] for v in result["violations"]]
            assert "unsupported_claim" in types

    def test_consistent_has_no_violations(self) -> None:
        """consistent ответы не имеют нарушений."""
        for qa in QA_PAIRS:
            result = verify_answer(qa["question"], qa["answer"], KB)
            if result["verdict"] == "consistent":
                assert result["violations"] == []


# ===================================================================
# ЧАСТЬ 2: recommend_program — M1–M10
# ===================================================================

class TestRecommendProgram:
    """Тесты рекомендаций программ M1–M10."""

    @pytest.mark.parametrize(
        "query_idx,expected_top",
        [
            (0, "sosna_rezb"),     # M1
            (1, "sosna_rezb"),     # M2
            (2, "dub_pletenie"),   # M3
            (3, "bereza_rospis"),  # M4
            (4, "el_mozaika"),     # M5
            (5, "lipa_vypilovka"), # M6
            (6, None),             # M7 — пусто
            (7, None),             # M8 — пусто
            (8, "sosna_rezb"),     # M9
            (9, "bereza_rospis"),  # M10
        ],
    )
    def test_top_program_matches_expected(
        self, query_idx: int, expected_top: str | None
    ) -> None:
        query = REC_QUERIES[query_idx]
        results = recommend_program(query["params"], _CATALOG)

        if expected_top is None:
            assert len(results) == 0, (
                f"{query['id']}: expected empty, got {results}"
            )
        else:
            assert len(results) > 0, (
                f"{query['id']}: expected non-empty, got empty"
            )
            assert results[0]["program_id"] == expected_top, (
                f"{query['id']}: expected {expected_top}, got {results[0]['program_id']}"
            )

    def test_score_range(self) -> None:
        """score всегда в диапазоне [0.0, 1.0]."""
        for query in REC_QUERIES:
            results = recommend_program(query["params"], _CATALOG)
            for r in results:
                assert 0.0 <= r["score"] <= 1.0

    def test_result_structure(self) -> None:
        """Результат содержит все обязательные ключи."""
        for query in REC_QUERIES:
            results = recommend_program(query["params"], _CATALOG)
            for r in results:
                assert "program_id" in r
                assert "score" in r
                assert "reasons" in r
                assert "missing_tools" in r
                assert isinstance(r["reasons"], list)
                assert isinstance(r["missing_tools"], list)

    def test_sorted_by_score_descending(self) -> None:
        """Результаты отсортированы по убыванию score."""
        for query in REC_QUERIES:
            results = recommend_program(query["params"], _CATALOG)
            scores = [r["score"] for r in results]
            assert scores == sorted(scores, reverse=True)

    def test_age_filter_excludes_out_of_range(self) -> None:
        """M7 (age=15) и M8 (age=3) возвращают пустой список."""
        for idx in [6, 7]:
            query = REC_QUERIES[idx]
            results = recommend_program(query["params"], _CATALOG)
            assert len(results) == 0

    def test_string_age_formats(self) -> None:
        """Строковые форматы возраста обрабатываются корректно."""
        # M2: "9–11"
        r2 = recommend_program(REC_QUERIES[1]["params"], _CATALOG)
        assert len(r2) > 0

        # M4: "9-11лет"
        r4 = recommend_program(REC_QUERIES[3]["params"], _CATALOG)
        assert len(r4) > 0

        # M10: "7-12"
        r10 = recommend_program(REC_QUERIES[9]["params"], _CATALOG)
        assert len(r10) > 0

    def test_available_tools_none(self) -> None:
        """available_tools=None не вызывает падений."""
        params = {"age": 10, "participants_count": 5, "duration_minutes": 60, "available_tools": None}
        results = recommend_program(params, _CATALOG)
        for r in results:
            assert isinstance(r["missing_tools"], list)

    def test_available_tools_empty_list(self) -> None:
        """available_tools=[] корректно обрабатывается."""
        params = {"age": 10, "participants_count": 5, "duration_minutes": 60, "available_tools": []}
        results = recommend_program(params, _CATALOG)
        for r in results:
            assert isinstance(r["missing_tools"], list)

    def test_bereza_rospis_no_required_tools(self) -> None:
        """bereza_rospis имеет required_tools=[], missing_tools=[]."""
        params = {"age": 10, "participants_count": 5, "duration_minutes": 90, "available_tools": []}
        results = recommend_program(params, _CATALOG)
        bereza = [r for r in results if r["program_id"] == "bereza_rospis"]
        assert len(bereza) > 0
        assert bereza[0]["missing_tools"] == []

    def test_large_group_warning(self) -> None:
        """M9 (25 участников) содержит предупреждение о большой группе."""
        results = recommend_program(REC_QUERIES[8]["params"], _CATALOG)
        assert len(results) > 0
        sosna = [r for r in results if r["program_id"] == "sosna_rezb"]
        assert len(sosna) > 0
        assert any("подгруппы" in r for r in sosna[0]["reasons"])


# ===================================================================
# ЧАСТЬ 3: calculate_materials
# ===================================================================

class TestCalculateMaterials:
    """Тесты расчёта материалов для всех программ."""

    @pytest.fixture(params=_CATALOG)
    def program(self, request) -> dict:
        return request.param

    def test_participants_zero_raises_valueerror(self, program: dict) -> None:
        """participants_count=0 вызывает ValueError."""
        with pytest.raises(ValueError, match="participants_count должно быть > 0"):
            calculate_materials(program, 0)

    def test_participants_negative_raises_valueerror(self, program: dict) -> None:
        """participants_count<0 вызывает ValueError."""
        with pytest.raises(ValueError, match="participants_count должно быть > 0"):
            calculate_materials(program, -5)

    @pytest.mark.parametrize("count", [5, 10, 25])
    def test_materials_calculation(self, program: dict, count: int) -> None:
        """Расчёт материалов для 5, 10, 25 участников."""
        result = calculate_materials(program, count)
        assert "items" in result
        assert "notes" in result
        assert isinstance(result["items"], list)
        assert isinstance(result["notes"], list)

    def test_lipa_vypilovka_no_materials_calc(self) -> None:
        """lipa_vypilovka имеет materials_calc=None → items=[], notes с пояснением."""
        lipa = [p for p in _CATALOG if p["id"] == "lipa_vypilovka"][0]
        result = calculate_materials(lipa, 10)
        assert result["items"] == []
        assert len(result["notes"]) > 0
        assert "materials_calc" in result["notes"][0]

    def test_el_mozaika_typo_correction(self) -> None:
        """el_mozaika исправляет опечатку 'Кора елы (опечатка в исходнике)' → 'Кора елы'."""
        el = [p for p in _CATALOG if p["id"] == "el_mozaika"][0]
        result = calculate_materials(el, 10)
        names = [item["name"] for item in result["items"]]
        assert "Кора ели" in names
        assert any("опечатка" in note for note in result["notes"])

    def test_group_size_25_warning(self) -> None:
        """Группа > 20 человек вызывает предупреждение в notes."""
        for prog in _CATALOG:
            if prog.get("materials_calc") is not None:
                result = calculate_materials(prog, 25)
                assert any("подгруппы" in note for note in result["notes"])

    def test_total_quantity_rounding(self) -> None:
        """total_quantity округляется до 1 знака после запятой."""
        sosna = [p for p in _CATALOG if p["id"] == "sosna_rezb"][0]
        result = calculate_materials(sosna, 7)
        for item in result["items"]:
            # 2 * 7 = 14.0, 1 * 7 = 7.0 — оба округляются до 1 знака
            assert item["total_quantity"] == round(item["quantity_per_person"] * 7, 1)

    def test_quantity_per_person_preserved(self) -> None:
        """quantity_per_person не изменяется."""
        dub = [p for p in _CATALOG if p["id"] == "dub_pletenie"][0]
        result = calculate_materials(dub, 5)
        for item in result["items"]:
            if item["name"] == "Дубовые прутья":
                assert item["quantity_per_person"] == 6
            elif item["name"] == "клей ПВА":
                assert item["quantity_per_person"] == 0.5
