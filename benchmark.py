#!/usr/bin/env python3
"""
A/B-бенчмарк: сравнение конфигураций весов скоринга и порогов confidence.

Запускает A/B-сравнение на наборе рекомендаций M1–M10 и выводит метрики.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from craft_roots.ab_evaluation import run_ab_evaluation


def main() -> None:
    run_ab_evaluation()


if __name__ == "__main__":
    main()
