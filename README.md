# Корни ремесла — Модуль интеллектуальной обработки данных

Модуль для AI / Data Science разработчика — интеллектуальная обработка данных
цифровой образовательной платформы «Корни ремесла».

Строго детерминированная логика, правила и эвристики без обращения к LLM.

## Требования

- Python 3.11+
- pytest >= 8.0.0

## Установка

```bash
pip install -r requirements.txt
```

## Структура проекта

```
.
├── config.json                  # Конфигурация (веса, пороги, нормализация)
├── dataset.json                 # База знаний + Q/A пары + рекомендации
├── catalog.json                 # Каталог программ
├── main.py                      # Прогон всех трёх частей пайплайна
├── benchmark.py                 # A/B-бенчмарк конфигураций
├── pyproject.toml
├── requirements.txt
├── README.md
├── RESULTS.md
├── src/
│   └── craft_roots/
│       ├── __init__.py          # Реэкспорт 3 основных функций
│       ├── verify_answer.py     # Проверка ответов (Q1–Q12)
│       ├── recommend_program.py # Рекомендации программ (M1–M10)
│       ├── calculate_materials.py # Расчёт материалов
│       └── ab_evaluation.py     # A/B-сравнение конфигураций
└── tests/
    └── test_pipeline.py         # Полный набор тестов (90 тестов: 68 базовых + 22 синтетических/граничных)
```

## Основные функции

### 1. `verify_answer(question, answer, knowledge_base) -> dict`

Проверяет ответ на вопрос с использованием базы знаний.

```python
from craft_roots import verify_answer

result = verify_answer(
    question="Какие правила ТБ при работе с ножом?",
    answer="Работайте в перчатках, держите нож остриём от себя.",
    knowledge_base=kb
)
# {"verdict": "consistent", "violations": [], "confidence": 0.9}
```

### 2. `recommend_program(params, programs) -> list[dict]`

Рекомендует подходящие программы на основе параметров.

```python
from craft_roots import recommend_program

results = recommend_program(
    params={"age": 10, "participants_count": 12, "duration_minutes": 60,
            "available_tools": ["нож-копировальник", "молоток", "стусло"]},
    programs=catalog
)
# [{"program_id": "sosna_rezb", "score": 1.0, "reasons": [...], "missing_tools": []}]
```

### 3. `calculate_materials(program, participants_count) -> dict`

Рассчитывает количество материалов для программы.

```python
from craft_roots import calculate_materials

result = calculate_materials(program, participants_count=10)
# {"items": [{"name": "...", "quantity_per_person": 2.0, "total_quantity": 20.0, "unit": "шт"}], "notes": []}
```

## Запуск

```bash
# Прогон всех трёх частей
python3 main.py

# Запуск тестов
pytest -v

# A/B-бенчмарк
python3 benchmark.py
```

## Результаты

| Часть | Тестов | Успешно | Точность |
|-------|--------|---------|----------|
| verify_answer (Q1–Q12) | 12 | 12 | 100% |
| recommend_program (M1–M10) | 10 | 10 | 100% |
| calculate_materials | 5 × 3 | 15 | 100% |
| **Юнит-тесты pytest** | **90** | **90** | **100%** |

## Конфигурация

Все веса и пороги вынесены в `config.json`:

- **Веса скоринга**: age=0.50, duration=0.40, tools=0.10
- **Порог confidence**: 0.7
- **Порог большой группы**: 20 человек
- **Точность округления**: 1 знак после запятой

## Обработка «грязных» данных

- Возрастные диапазоны: `10`, `"9–11"`, `"9-11лет"`, `"7-12"`
- Инструменты: `["нож"]`, `[]`, `None`
- Опечатки в материалах: автоматическая нормализация
- `materials_calc=None`: информативное возвращение без падения


---

## Интерактивный разбор (Jupyter Notebook)

Выполненный ноутбук с пошаговым запуском пайплайна, проверкой краевых случаев и результатами A/B-экспериментов доступен в **[notebooks/demo_analysis.ipynb](./notebooks/demo_analysis.ipynb)**.

---

## Мотивация участия в проекте

- **Почему интересен проект:** Возможность масштабировать проверенные ремесленные и образовательные методики на регионы с помощью AI-методиста, где ключевую роль играет безопасность (защита от опасных инструкций по ТБ) и точность расчётов.
- **Роль в команде:** AI / Data Science разработчик — проектирование детерминированных модулей фактчекинга, рекомендательного скоринга, валидации LLM-ответов и продуктовых метрик качества.
- **Готовность по времени:** 20–40 часов в неделю на протяжении всего цикла разработки MVP и пилотирования платформы (3–6 месяцев и далее).
