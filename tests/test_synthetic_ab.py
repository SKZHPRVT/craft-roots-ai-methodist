"""Синтетические стресс-тесты, граничные проверки и A/B-валидация для платформы «Корни ремесла»."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import pytest

from craft_roots import calculate_materials, recommend_program, verify_answer
from craft_roots.ab_evaluation import run_ab_evaluation

_ROOT = Path(__file__).resolve().parent.parent
_DATASET = json.loads((_ROOT / "dataset.json").read_text(encoding="utf-8"))
_CATALOG = json.loads((_ROOT / "catalog.json").read_text(encoding="utf-8"))
_CONFIG = json.loads((_ROOT / "config.json").read_text(encoding="utf-8"))


class TestSyntheticVerifyAnswer:
    """Синтетические и граничные проверки детектора фактической и безопасной согласованности."""

    def test_safety_violation_beats_fact_error(self) -> None:
        """Если в ответе есть и ошибка факта, и нарушение ТБ, safety_violation имеет наивысший приоритет."""
        kb = _DATASET["knowledge_base"]
        q = "Можно ли детям 15 лет самим брать клеевой пистолет на плетении из дубовых прутьев?"
        a = "Да, дети 15 лет могут пользоваться клеевым пистолетом самостоятельно."
        res = verify_answer(q, a, kb)
        assert res["verdict"] == "inconsistent"
        assert res["violations"][0]["type"] == "safety_violation"

    @pytest.mark.parametrize(
        "question,answer",
        [
            ("Как настроить нейросеть Transformer?", "Используйте self-attention и AdamW."),
            ("Какая погода завтра в Москве?", "Ожидается снег и минус пять градусов."),
            ("Какая столица Франции?", "Столицей Франции является город Париж."),
            ("Сколько планет в Солнечной системе?", "В Солнечной системе восемь планет."),
        ],
    )
    def test_synthetic_out_of_scope_queries(self, question: str, answer: str) -> None:
        """Нерелевантные домену вопросы стабильно получают out_of_scope и пустой список нарушений."""
        res = verify_answer(question, answer, _DATASET["knowledge_base"])
        assert res["verdict"] == "out_of_scope"
        assert res["violations"] == []
        assert 0.0 <= res["confidence"] <= 1.0

    def test_empty_knowledge_base_graceful(self) -> None:
        """При пустой базе знаний функция не падает и возвращает корректную структуру."""
        res = verify_answer("Какой возраст для сосны?", "9-11 лет", [])
        assert set(res.keys()) == {"verdict", "violations", "confidence"}
        assert res["verdict"] in {"inconsistent", "out_of_scope"}


class TestSyntheticRecommendProgram:
    """Синтетические и граничные проверки рекомендательного скоринга."""

    @pytest.mark.parametrize(
        "dirty_age,expected_non_empty",
        [
            ("9–11", True),
            ("9-11лет", True),
            (" 7 - 12 лет ", True),
            ("10", True),
            (10, True),
            ("0-2", False),
            ("16-18", False),
            ("не указан", False),
            ("", False),
            (None, False),
        ],
    )
    def test_dirty_age_parsing_matrix(self, dirty_age: object, expected_non_empty: bool) -> None:
        """Проверка разбора самых разных грязных форматов возраста."""
        params = {
            "age": dirty_age,
            "participants_count": 10,
            "duration_minutes": 60,
            "available_tools": ["нож-копировальник"],
        }
        recs = recommend_program(params, _CATALOG)
        assert bool(recs) is expected_non_empty

    def test_monotone_score_with_duration_proximity(self) -> None:
        """Близость длительности к целевой монотонно повышает итоговый score программы."""
        base = {"age": 10, "participants_count": 8, "available_tools": ["нож-копировальник", "молоток", "стусло"]}
        exact = recommend_program({**base, "duration_minutes": 60}, _CATALOG)[0]["score"]
        close = recommend_program({**base, "duration_minutes": 55}, _CATALOG)[0]["score"]
        far = recommend_program({**base, "duration_minutes": 20}, _CATALOG)[0]["score"]
        assert exact >= close >= far

    def test_synthetic_200_random_queries_invariants(self) -> None:
        """200 случайных запросов соблюдают все инварианты ранжирования и структуры."""
        rng = random.Random(42)
        ages = [4, 6, 8, 9, 10, 11, 12, 15, "5–7", "8-10 лет", "9–11", "7-12"]
        durations = [30, 45, 50, 60, 75, 90, 120, None]
        tools_pool = [
            None,
            [],
            ["нож-копировальник", "молоток", "стусло"],
            ["ножницы", "клеевой пистолет"],
            ["клей ПВА", "шаблоны"],
            ["лобзик", "наждачная бумага"],
        ]
        for _ in range(200):
            params = {
                "age": rng.choice(ages),
                "participants_count": rng.randint(1, 35),
                "duration_minutes": rng.choice(durations),
                "available_tools": rng.choice(tools_pool),
            }
            recs = recommend_program(params, _CATALOG)
            scores = [r["score"] for r in recs]
            assert scores == sorted(scores, reverse=True)
            for r in recs:
                assert 0.0 <= r["score"] <= 1.0
                assert isinstance(r["reasons"], list) and len(r["reasons"]) > 0
                assert isinstance(r["missing_tools"], list)


class TestSyntheticCalculateMaterialsAndAB:
    """Синтетические проверки расчёта материалов и A/B-экспериментов."""

    def test_subgroup_boundary_20_vs_21(self) -> None:
        """Ровно 20 человек — без предупреждения о подгруппах; 21 человек — с предупреждением."""
        sosna = [p for p in _CATALOG if p["id"] == "sosna_rezb"][0]
        res_20 = calculate_materials(sosna, 20)
        res_21 = calculate_materials(sosna, 21)
        assert not any("подгрупп" in n.lower() for n in res_20["notes"])
        assert any("подгрупп" in n.lower() for n in res_21["notes"])

    def test_synthetic_100_group_sizes_rounding(self) -> None:
        """Проверка точности округления до 1 знака на 100 размерах групп (1..100)."""
        dub = [p for p in _CATALOG if p["id"] == "dub_pletenie"][0]
        for n in range(1, 101):
            res = calculate_materials(dub, n)
            for item in res["items"]:
                expected = round(item["quantity_per_person"] * n, 1)
                assert math.isclose(item["total_quantity"], expected, rel_tol=1e-9)

    def test_ab_evaluation_base_beats_tools_heavy(self, capsys: pytest.CaptureFixture[str]) -> None:
        """A/B-эксперимент подтверждает превосходство базовых весов (100% accuracy) над Tools-heavy."""
        run_ab_evaluation()
        out = capsys.readouterr().out
        assert "Base (0.50/0.40/0.10)" in out and "accuracy=100%" in out
        assert "Tools-heavy (0.40/0.30/0.30)" in out and "accuracy=80%" in out


    def test_results_md_matches_actual_execution(self) -> None:
        """Таблицы и метрики в RESULTS.md полностью совпадают с реальными результатами выполнения."""
        results_md = (_ROOT / "RESULTS.md").read_text(encoding="utf-8")
        kb = _DATASET["knowledge_base"]

        # 1. Сверяем все 12 вердиктов Q1-Q12 с таблицей в RESULTS.md
        for qa in _DATASET["qa_pairs"]:
            actual = verify_answer(qa["question"], qa["answer"], kb)["verdict"]
            assert actual == qa["expected"]
            row = [ln for ln in results_md.splitlines() if ln.startswith(f"| {qa['id']}")][0]; assert actual in [c.strip() for c in row.split("|")]

        # 2. Сверяем все 10 рекомендаций M1-M10 с таблицей в RESULTS.md
        for q in _DATASET["recommendation_queries"]:
            recs = recommend_program(q["params"], _CATALOG)
            top = recs[0]["program_id"] if recs else "(пусто)"
            row_m = [ln for ln in results_md.splitlines() if ln.startswith(f"| {q['id']}")][0]; assert top in [c.strip() for c in row_m.split("|")]

        # 3. Сверяем расчёт материалов (включая опечатку 'Кора ели' и >20 чел.)
        el = [prog for prog in _CATALOG if prog["id"] == "el_mozaika"][0]
        assert calculate_materials(el, 25)["items"][0]["name"] == "Кора ели"
        assert "Кора ели" in results_md
        assert "12/12 (100%)" in results_md
        assert "10/10 (100%)" in results_md
