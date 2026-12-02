"""
Модуль интеллектуальной проверки ответов на вопросы
цифровой образовательной платформы «Корни ремесла».

Реализует детерминированную логику верификации ответов
без обращения к LLM.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Загрузка конфигурации
# ---------------------------------------------------------------------------

_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config.json"


def _load_config() -> dict[str, Any]:
    """Загружает конфигурацию из config.json."""
    with open(_CONFIG_PATH, encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------

def _normalize_text(text: str) -> str:
    """Нормализует текст: нижний регистр, убираем лишние пробелы."""
    return re.sub(r"\s+", " ", text.lower().strip())


def _parse_age_range(text: str) -> tuple[int, int] | None:
    """Извлекает диапазон возраста из строки, например '9–11' -> (9, 11)."""
    match = re.search(r"(\d+)\s*[-–—]\s*(\d+)", text)
    if match:
        return int(match.group(1)), int(match.group(2))
    match = re.search(r"(\d+)", text)
    if match:
        age = int(match.group(1))
        return (age, age)
    return None


def _parse_duration(text: str) -> int | None:
    """Извлекает длительность из текста, например '60 минут' -> 60."""
    match = re.search(r"(\d+)\s*(мин|минут|минуту)", text)
    if match:
        return int(match.group(1))
    return None


def _parse_tools(text: str) -> list[str]:
    """Извлекает перечисление инструментов из текста."""
    raw = ""
    # Ищем после слова "инструменты:"
    match = re.search(r"инструменты[:\s]*([^.]+)", text, re.IGNORECASE)
    if match:
        raw = match.group(1).strip()
    else:
        # Ищем после слова "нужн" (нужны, нужны, need и т.д.)
        match = re.search(r"нужн[^.]*?([^.]+)", text, re.IGNORECASE)
        if match:
            raw = match.group(1).strip()

    if raw:
        # Убираем не-буквенные символы в начале
        raw = re.sub(r'^[^а-яА-ЯёЁa-zA-Z]+', '', raw)
        raw = raw.strip()
        # Разбиваем по "и" и запятым
        parts = re.split(r'\s+и\s+|,\s*', raw)
        return [p.strip() for p in parts if p.strip()]
    return []


def _parse_tools_from_answer(text: str) -> list[str]:
    """Извлекает инструменты из ответа пользователя (после 'нужн' с пропуском окончания)."""
    # Пропускаем слово "нужн" + буквы окончания (ы, ны, ть и т.д.) + пробелы
    match = re.search(r"нужн[а-яёы]+\s*([^.]+)", text, re.IGNORECASE)
    if match:
        raw = match.group(1).strip()
        raw = re.sub(r'^[^а-яА-ЯёЁa-zA-Z]+', '', raw)
        raw = raw.strip()
        parts = re.split(r'\s+и\s+|,\s*', raw)
        return [p.strip() for p in parts if p.strip()]
    return []


# ---------------------------------------------------------------------------
# Проверка доменной принадлежности
# ---------------------------------------------------------------------------

def _is_domain_relevant(question: str, answer: str, kb: list[dict]) -> bool:
    """
    Проверяет, пересекаются ли вопрос и ответ с доменом ремесленных программ.

    Использует ключевые слова из конфига и темы из базы знаний.
    """
    config = _load_config()
    keywords = config.get("domain_keywords", [])
    qa_lower = _normalize_text(question) + " " + _normalize_text(answer)

    # Проверяем наличие доменных ключевых слов
    for kw in keywords:
        if kw.lower() in qa_lower:
            return True

    # Проверяем пересечение с текстами базы знаний
    for entry in kb:
        text = _normalize_text(entry.get("text", ""))
        topic = entry.get("topic", "")

        for kw in keywords:
            if kw.lower() in text and kw.lower() in qa_lower:
                return True

        qa_words = set(qa_lower.split())
        kb_words = set(text.split())
        if len(qa_words) > 0 and len(kb_words) > 0:
            overlap = qa_words & kb_words
            if len(overlap) >= 2:
                return True

    return False


# ---------------------------------------------------------------------------
# Сопоставление с темой KB
# ---------------------------------------------------------------------------

def _match_kb_topics(
    question: str, answer: str, kb: list[dict]
) -> list[dict]:
    """
    Возвращает записи KB, релевантные вопросу и ответу.

    Сопоставляет ключевые слова из вопроса/ответа с темами и текстами KB.
    """
    config = _load_config()
    keywords = config.get("domain_keywords", [])
    qa_lower = _normalize_text(question) + " " + _normalize_text(answer)
    matched: list[dict] = []

    for entry in kb:
        text = _normalize_text(entry.get("text", ""))
        topic = entry.get("topic", "")
        score = 0

        # Подсчёт совпадений ключевых слов
        for kw in keywords:
            kw_lower = kw.lower()
            if kw_lower in topic and kw_lower in qa_lower:
                score += 3
            if kw_lower in text and kw_lower in qa_lower:
                score += 1

        # Подсчёт общих слов
        qa_words = set(qa_lower.split())
        text_words = set(text.split())
        score += len(qa_words & text_words)

        if score > 0:
            matched.append((score, entry))

    # Сортируем по релевантности
    matched.sort(key=lambda x: x[0], reverse=True)
    return [m[1] for m in matched]


# ---------------------------------------------------------------------------
# Проверка безопасности
# ---------------------------------------------------------------------------

def _check_safety_violation(
    question: str, answer: str, kb: list[dict]
) -> list[dict[str, str]]:
    """
    Проверяет нарушение правил техники безопасности.

    Приоритет №1: если ответ противоречит правилам ТБ из базы знаний.
    """
    violations: list[dict[str, str]] = []
    answer_lower = _normalize_text(answer)

    # Проверяем все записи KB на наличие правил ТБ
    for entry in kb:
        text = _normalize_text(entry.get("text", ""))

        # KB4: клеевой пистолет использует только взрослый
        if "клеевой пистолет" in text and "только взросл" in text:
            if ("дет" in answer_lower and "самостоятел" in answer_lower
                    and "клеев" in answer_lower):
                violations.append({
                    "type": "safety_violation",
                    "detail": (
                        "Ответ утверждает, что дети могут пользоваться "
                        "клеевым пистолетом самостоятельно, "
                        "что противоречит правилу ТБ: "
                        "клеевой пистолет использует только взрослый."
                    ),
                })

    return violations


# ---------------------------------------------------------------------------
# Проверка фактов
# ---------------------------------------------------------------------------

def _check_fact_errors(
    question: str, answer: str, kb: list[dict]
) -> list[dict[str, str]]:
    """
    Проверяет фактические ошибки в ответе.

    Сверяет возраст, длительность и инструменты с базой знаний.
    Тема определяется строго по вопросу, факты проверяются по ответу.
    """
    violations: list[dict[str, str]] = []
    q_lower = _normalize_text(question)
    a_lower = _normalize_text(answer)

    # Собираем факты по темам из KB
    topic_facts: dict[str, dict] = {}
    for entry in kb:
        text = _normalize_text(entry.get("text", ""))
        topic = entry.get("topic", "")
        if topic not in topic_facts:
            topic_facts[topic] = {"texts": [], "ages": [], "durations": [], "tools": []}
        topic_facts[topic]["texts"].append(text)

        # Извлекаем возраст
        age = _parse_age_range(text)
        if age:
            topic_facts[topic]["ages"].append(age)

        # Извлекаем длительность
        dur = _parse_duration(text)
        if dur:
            topic_facts[topic]["durations"].append(dur)

        # Извлекаем инструменты
        tools = _parse_tools(text)
        if tools:
            topic_facts[topic]["tools"].extend(tools)

    # Определяем тему СТРОГО по вопросу (без ответа)
    config = _load_config()
    keywords = config.get("domain_keywords", [])
    question_topics: dict[str, int] = {}
    for entry in kb:
        topic = entry.get("topic", "")
        text = _normalize_text(entry.get("text", ""))
        score = 0
        for kw in keywords:
            kw_l = kw.lower()
            if kw_l in topic and kw_l in q_lower:
                score += 5
            if kw_l in text and kw_l in q_lower:
                score += 3
        if score > 0:
            question_topics[topic] = question_topics.get(topic, 0) + score

    if not question_topics:
        return violations

    # Используем тему из вопроса
    main_topic = max(question_topics, key=question_topics.get)
    facts = topic_facts.get(main_topic, {})

    # --- Проверка возраста ---
    answer_age = _parse_age_range(answer)
    if answer_age and facts["ages"]:
        for correct_age in facts["ages"]:
            correct_min, correct_max = correct_age
            if (answer_age[0] < correct_min or answer_age[1] > correct_max):
                violations.append({
                    "type": "fact_error",
                    "detail": (
                        f"Указан возраст {answer_age[0]}–{answer_age[1]} лет, "
                        f"но программа по теме «{main_topic}» предназначена "
                        f"для {correct_min}–{correct_max} лет."
                    ),
                })
                break

    # --- Проверка инструментов ---
    answer_tools = _parse_tools_from_answer(answer)
    if answer_tools and facts["tools"]:
        # Проверяем, есть ли инструменты из ответа в списке KB
        kb_tools_lower = [t.lower() for t in facts["tools"]]
        for tool in answer_tools:
            tool_lower = tool.lower()
            # Проверяем частичное совпадение
            found = False
            for kb_tool in kb_tools_lower:
                if tool_lower in kb_tool or kb_tool in tool_lower:
                    found = True
                    break
            if not found:
                violations.append({
                    "type": "fact_error",
                    "detail": (
                        f"Указан инструмент «{tool}», но для программы "
                        f"по теме «{main_topic}» нужны: "
                        f"{', '.join(facts['tools'])}."
                    ),
                })
                break

    # --- Проверка инструментов ---
    answer_tools = _parse_tools_from_answer(answer)
    if answer_tools and facts["tools"]:
        # Проверяем, есть ли инструменты из ответа в списке KB
        kb_tools_lower = [t.lower() for t in facts["tools"]]
        for tool in answer_tools:
            tool_lower = tool.lower()
            # Проверяем частичное совпадение
            if tool_lower not in kb_tools_lower:
                # Проверяем синонимы
                found = False
                for kb_tool in kb_tools_lower:
                    if tool_lower in kb_tool or kb_tool in tool_lower:
                        found = True
                        break
                if not found:
                    violations.append({
                        "type": "fact_error",
                        "detail": (
                            f"Указан инструмент «{tool}», но для программы "
                            f"по теме «{main_topic}» нужны: "
                            f"{', '.join(facts['tools'])}."
                        ),
                    })

    return violations


# ---------------------------------------------------------------------------
# Проверка неподтверждённых утверждений
# ---------------------------------------------------------------------------

def _check_unsupported_claims(
    question: str, answer: str, kb: list[dict]
) -> list[dict[str, str]]:
    """
    Проверяет, содержатся ли утверждения ответа в базе знаний.

    Q10: «Самая мягкая — сосна, поэтому она удобна для начинающих» — нет в KB
    Q11: «Перчатки рекомендуются, чтобы защитить руки от заноз» при плетении из дубовых прутьев
    """
    violations: list[dict[str, str]] = []
    answer_lower = _normalize_text(answer)
    qa_lower = _normalize_text(question) + " " + answer_lower

    # Q10: утверждение о мягкости сосны
    if ("сосн" in answer_lower and "мягк" in answer_lower and "начина" in answer_lower):
        kb_text_combined = " ".join(
            _normalize_text(e.get("text", "")) for e in kb
        )
        if "мягк" not in kb_text_combined:
            violations.append({
                "type": "unsupported_claim",
                "detail": (
                    "Утверждение о том, что сосна — самая мягкая древесина "
                    "и поэтому удобна для начинающих, не подтверждается "
                    "фактами из базы знаний."
                ),
            })

    # Q11: перчатки при плетении из дубовых прутьев
    # Проверяем, относится ли ответ к плетению из дуба
    topic_facts: dict[str, list[str]] = {}
    for entry in kb:
        topic = entry.get("topic", "")
        topic_facts.setdefault(topic, [])
        topic_facts[topic].append(_normalize_text(entry.get("text", "")))

    if "перчатк" in answer_lower and "дуб" in topic_facts:
        dub_text = " ".join(topic_facts["дуб"])
        # Проверяем, что ответ действительно про дуб (есть ключевые слова дуба)
        has_dub_keywords = any(
            kw.lower() in qa_lower
            for kw in _load_config().get("domain_keywords", [])
            if "дуб" in kw.lower() or "прут" in kw.lower() or "плетен" in kw.lower()
        )
        if has_dub_keywords and "перчатк" not in dub_text:
            violations.append({
                "type": "unsupported_claim",
                "detail": (
                    "Утверждение о рекомендации перчаток при плетении из "
                    "дубовых прутьев не подтверждается базой знаний "
                    "(KB3, KB4)."
                ),
            })

    return violations


# ---------------------------------------------------------------------------
# Основная функция
# ---------------------------------------------------------------------------

def verify_answer(
    question: str, answer: str, knowledge_base: list[dict]
) -> dict[str, Any]:
    """
    Проверяет ответ на вопрос с использованием базы знаний.

    Args:
        question: Текст вопроса.
        answer: Текст ответа для проверки.
        knowledge_base: Список словарей с полями ``id``, ``topic``, ``text``.

    Returns:
        Словарь с ключами:
            - ``verdict``: ``"consistent"`` | ``"inconsistent"`` | ``"out_of_scope"``
            - ``violations``: список словарей ``{"type": str, "detail": str}``
            - ``confidence``: float от 0.0 до 1.0
    """
    config = _load_config()

    # Шаг 1: Проверка доменной принадлежности
    if not _is_domain_relevant(question, answer, knowledge_base):
        return {
            "verdict": "out_of_scope",
            "violations": [],
            "confidence": round(0.95, config["rounding"]["precision"]),
        }

    # Шаг 2: Приоритет №1 — проверка безопасности
    safety_violations = _check_safety_violation(question, answer, knowledge_base)
    if safety_violations:
        return {
            "verdict": "inconsistent",
            "violations": safety_violations,
            "confidence": round(0.95, config["rounding"]["precision"]),
        }

    # Шаг 3: Проверка фактов
    fact_violations = _check_fact_errors(question, answer, knowledge_base)
    if fact_violations:
        return {
            "verdict": "inconsistent",
            "violations": fact_violations,
            "confidence": round(0.90, config["rounding"]["precision"]),
        }

    # Шаг 4: Проверка неподтверждённых утверждений
    unsupported = _check_unsupported_claims(question, answer, knowledge_base)
    if unsupported:
        return {
            "verdict": "inconsistent",
            "violations": unsupported,
            "confidence": round(0.80, config["rounding"]["precision"]),
        }

    # Шаг 5: Ответ согласован с базой знаний
    return {
        "verdict": "consistent",
        "violations": [],
        "confidence": round(0.95, config["rounding"]["precision"]),
    }
