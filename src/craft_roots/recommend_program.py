"""
Модуль рекомендаций программ для цифровой образовательной
платформы «Корни ремесла».

Реализует детерминированный скоринг программ на основе
возраста, длительности и доступных инструментов.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Загрузка данных
# ---------------------------------------------------------------------------

_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config.json"
_CATALOG_PATH = Path(__file__).resolve().parent.parent.parent / "catalog.json"


def _load_config() -> dict[str, Any]:
    """Загружает конфигурацию из config.json."""
    with open(_CONFIG_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def _load_programs() -> list[dict[str, Any]]:
    """Загружает каталог программ из catalog.json."""
    with open(_CATALOG_PATH, encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Парсинг возраста
# ---------------------------------------------------------------------------

def _parse_age_input(value: Any) -> tuple[int, int] | None:
    """
    Парсит входное значение возраста в кортеж (min, max).

    Поддерживает:
        - int / float: 10 -> (10, 10)
        - str: "9–11", "9-11лет", "7-12" -> (9, 11)

    Returns:
        Кортеж (age_min, age_max) или None, если парсинг не удался.
    """
    if isinstance(value, (int, float)):
        return (int(value), int(value))

    if isinstance(value, str):
        # Убираем слова и лишние символы, ищем паттерн "число-число"
        match = re.search(r"(\d+)\s*[-–—]\s*(\d+)", value)
        if match:
            return int(match.group(1)), int(match.group(2))
        # Одиночное число в строке
        match = re.search(r"(\d+)", value)
        if match:
            age = int(match.group(1))
            return (age, age)

    return None


# ---------------------------------------------------------------------------
# Проверка пересечения возрастных диапазонов
# ---------------------------------------------------------------------------

def _age_overlap_score(
    req_age: tuple[int, int],
    prog_age: tuple[int, int],
) -> float:
    """
    Вычисляет степень перекрытия запрошенного и программной возрастных диапазонов.

    1.0 — полное покрытие запрошенного возраста программой.
    0.0 — нет перекрытия.
    """
    req_min, req_max = req_age
    prog_min, prog_max = prog_age

    # Нет перекрытия
    if req_max < prog_min or req_max < prog_min or req_min > prog_max:
        return 0.0

    # Пересечение
    overlap_min = max(req_min, prog_min)
    overlap_max = min(req_max, prog_max)
    overlap_size = overlap_max - overlap_min + 1

    # Размер запрошенного диапазона
    req_size = req_max - req_min + 1

    if req_size == 0:
        # Запрошен один возраст — проверяем попадание
        return 1.0 if prog_min <= req_min <= prog_max else 0.0

    return round(overlap_size / req_size, 2)


# ---------------------------------------------------------------------------
# Скоринг длительности
# ---------------------------------------------------------------------------

def _duration_score(
    req_duration: int,
    prog_duration: int,
) -> float:
    """
    Вычисляет близость запрошенной и программной длительности.

    1.0 — совпадают.
    0.0 — разница > 50%.
    """
    if prog_duration == 0:
        return 0.0
    if req_duration is None or prog_duration is None or req_duration <= 0 or prog_duration <= 0:
        return 0.5
    ratio = min(req_duration, prog_duration) / max(req_duration, prog_duration)
    return round(ratio, 2)


# ---------------------------------------------------------------------------
# Скоринг инструментов
# ---------------------------------------------------------------------------

def _tools_score(
    available_tools: list[str] | None,
    required_tools: list[str],
) -> float:
    """
    Вычисляет долю доступных из необходимых инструментов.

    - required_tools == [] → 1.0 (инструменты не нужны).
    - available_tools == None → 0.0 (неизвестно, считаем что ничего нет).
    """
    if not required_tools:
        return 1.0

    if available_tools is None:
        return 0.0

    available_lower = {t.lower().strip() for t in available_tools}
    required_lower = [t.lower().strip() for t in required_tools]

    if not required_lower:
        return 1.0

    found = sum(1 for t in required_lower if t in available_lower)
    return round(found / len(required_lower), 2)


def _get_missing_tools(
    available_tools: list[str] | None,
    required_tools: list[str],
) -> list[str]:
    """Возвращает список недостающих инструментов."""
    if not required_tools:
        return []

    if available_tools is None:
        return list(required_tools)

    available_lower = {t.lower().strip() for t in available_tools}
    missing = []
    for t in required_tools:
        if t.lower().strip() not in available_lower:
            missing.append(t)
    return missing


# ---------------------------------------------------------------------------
# Основная функция
# ---------------------------------------------------------------------------

def recommend_program(
    params: dict[str, Any],
    programs: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """
    Рекомендует подходящие программы на основе параметров.

    Args:
        params: Словарь с параметрами:
            - ``age``: int, str ("9–11", "9-11лет") или None.
            - ``participants_count``: int.
            - ``duration_minutes``: int.
            - ``available_tools``: list[str] | None.
        programs: Каталог программ. Если None, загружается из catalog.json.

    Returns:
        Отсортированный по убыванию ``score`` список словарей с ключами:
            - ``program_id``: str
            - ``score``: float (0.0–1.0)
            - ``reasons``: list[str]
            - ``missing_tools``: list[str]
    """
    config = _load_config()
    age_weight = config["scoring"]["age_weight"]
    duration_weight = config["scoring"]["duration_weight"]
    tools_weight = config["scoring"]["tools_weight"]
    large_group_threshold = config["thresholds"]["large_group"]

    if programs is None:
        programs = _load_programs()

    # Парсим запрошенный возраст
    req_age = _parse_age_input(params.get("age"))
    if req_age is None:
        return []

    req_duration = params.get("duration_minutes", 0)
    available_tools = params.get("available_tools")
    participants_count = params.get("participants_count", 0)

    results: list[dict[str, Any]] = []

    for prog in programs:
        prog_age = (prog["age_min"], prog["age_max"])

        # Жёсткий фильтр: запрошенный возраст должен пересекаться с программой
        overlap = _age_overlap_score(req_age, prog_age)
        if overlap == 0.0:
            continue

        # Скоринг
        age_sc = _age_overlap_score(req_age, prog_age)
        dur_sc = _duration_score(req_duration, prog["duration_minutes"])
        tools_sc = _tools_score(available_tools, prog["required_tools"])

        total_score = round(
            age_sc * age_weight
            + dur_sc * duration_weight
            + tools_sc * tools_weight,
            config["rounding"]["precision"],
        )

        # Недостающие инструменты
        missing = _get_missing_tools(available_tools, prog["required_tools"])

        # Причины
        reasons: list[str] = []
        reasons.append(
            f"Возраст {req_age[0]}–{req_age[1]} попадает "
            f"в диапазон {prog['age_min']}–{prog['age_max']} лет"
        )
        reasons.append(
            f"Длительность {req_duration} мин "
            f"(программа: {prog['duration_minutes']} мин)"
        )
        if missing:
            reasons.append(
                f"Не хватает инструментов: {', '.join(missing)}"
            )

        # Предупреждение о большой группе
        if participants_count > large_group_threshold:
            reasons.append(
                f"Группа {participants_count} чел. (> {large_group_threshold}): "
                f"рекомендуется разделить на подгруппы"
            )

        results.append({
            "program_id": prog["id"],
            "score": total_score,
            "reasons": reasons,
            "missing_tools": missing,
        })

    # Сортировка по убыванию score
    results.sort(key=lambda x: x["score"], reverse=True)
    return results
