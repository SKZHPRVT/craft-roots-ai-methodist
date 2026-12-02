"""
Модуль расчёта материалов для программ
цифровой образовательной платформы «Корни ремесла».

Реализует детерминированный расчёт количества материалов
для заданного числа участников.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Загрузка данных
# ---------------------------------------------------------------------------

_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config.json"


def _load_config() -> dict[str, Any]:
    """Загружает конфигурацию из config.json."""
    with open(_CONFIG_PATH, encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Нормализация названий материалов
# ---------------------------------------------------------------------------

def _normalize_material_name(name: str) -> tuple[str, bool]:
    """
    Нормализует название материала и возвращает флаг обнаружения опечатки.

    Args:
        name: Исходное название материала.

    Returns:
        Кортеж (очищенное_название, обнаружена_опечатка).
    """
    config = _load_config()
    norm_map = config.get("normalization", {})

    for typo, correct in norm_map.items():
        if typo.lower() == name.lower():
            return correct, True

    return name, False


# ---------------------------------------------------------------------------
# Основная функция
# ---------------------------------------------------------------------------

def calculate_materials(
    program: dict[str, Any],
    participants_count: int,
) -> dict[str, Any]:
    """
    Рассчитывает количество материалов для программы.

    Args:
        program: Словарь программы с ключом ``materials_calc`` —
            списком ``{"name": str, "per_person": float, "unit": str}``
            или ``None``.
        participants_count: Количество участников (должно быть > 0).

    Returns:
        Словарь с ключами:
            - ``items``: список ``{"name": str, "quantity_per_person": float,
              "total_quantity": float, "unit": str}``
            - ``notes``: список строк с пояснениями.

    Raises:
        ValueError: Если ``participants_count <= 0``.
    """
    config = _load_config()
    large_group_threshold = config["thresholds"]["large_group"]
    precision = config["rounding"]["precision"]

    if participants_count <= 0:
        raise ValueError(
            f"participants_count должно быть > 0, получено: {participants_count}"
        )

    notes: list[str] = []
    materials_calc = program.get("materials_calc")

    # Предупреждение о большой группе (срабатывает независимо от наличия materials_calc)
    if participants_count > large_group_threshold:
        notes.append(
            f"Группа {participants_count} чел. (> {large_group_threshold}): "
            f"рекомендуется разделить на подгруппы для индивидуального контроля."
        )

    # materials_calc == None — нет данных для расчёта
    if materials_calc is None:
        notes.append(
            f"Для программы «{program.get('title', program['id'])}» "
            f"расчёт материалов не предусмотрен (materials_calc отсутствует)."
        )
        return {"items": [], "notes": notes}

    items: list[dict[str, Any]] = []

    for mat in materials_calc:
        raw_name = mat["name"]
        per_person = mat["per_person"]
        unit = mat["unit"]

        # Нормализация названия (обнаружение опечаток)
        clean_name, is_typo = _normalize_material_name(raw_name)
        if is_typo:
            notes.append(
                f"Обнаружена опечатка в названии материала: "
                f"«{raw_name}» → исправлено на «{clean_name}»."
            )

        total_quantity = round(per_person * participants_count, precision)

        items.append({
            "name": clean_name,
            "quantity_per_person": per_person,
            "total_quantity": total_quantity,
            "unit": unit,
        })

    return {"items": items, "notes": notes}
