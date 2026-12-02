"""
Модуль интеллектуальной обработки данных цифровой образовательной
платформы «Корни ремесла».

Реэкспортирует три основные функции для удобного импорта:
    - ``verify_answer`` — проверка ответов на вопросы.
    - ``recommend_program`` — рекомендации программ.
    - ``calculate_materials`` — расчёт материалов.
"""

from __future__ import annotations

from .calculate_materials import calculate_materials
from .recommend_program import recommend_program
from .verify_answer import verify_answer

__all__ = [
    "verify_answer",
    "recommend_program",
    "calculate_materials",
]
