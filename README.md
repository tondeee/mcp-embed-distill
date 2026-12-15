# Модуль функціонального подання MCP-застосунків

Курсовий проєкт з дисципліни «Проєкт з створення модуля аналізу даних у інформаційній системі», НУ «Львівська політехніка», група ШІ-43, Дмитро Юнко, 2026.

Модель-учень (Qwen3-Embedding-0.6B + LoRA) будує з сирого документа застосунку (назва, опис, інструменти) вектор, близький до вектора його LLM-резюме (модель-вчитель: резюме Claude Haiku, закодоване базовою моделлю). Подання порівнюються за функціональною схожістю, кластеризацією та пошуком сервера за запитом на LiveMCPBench.

## Результати

| | A: назва й опис | C: повний документ | S: резюме LLM | Учень |
|---|---|---|---|---|
| Точність на трійках (462) | 0,708 | 0,751 | 0,807 | 0,810 |
| F1 кластерів, k = 100 | 0,550 | 0,571 | 0,599 | 0,595 |
| LiveMCPBench Recall@5, 70 серверів | 0,670 | 0,695 | 0,736 | 0,739 |
| LiveMCPBench Recall@5, 70 + 6 237 застосунків | 0,232 | 0,296 | 0,426 | 0,397 |

Довірчі інтервали та всі метрики: `experiments/embed-compare/results.json`, `results_livemcpbench.json`, `experiments/embed-compare/README.md`.

## Структура

- `experiments/clustering-v2/colab_distill/distill.py`: навчання моделі-учня (Colab, GPU T4, 55,6 хв).
- `experiments/embed-compare/00_parity_student.py`: перевірка, що локальний адаптер відтворює вектори з Colab.
- `experiments/embed-compare/01_embed_base_c.py`: вектори базової моделі для повного документа.
- `experiments/embed-compare/02_compare.py`: схожість, кластеризація, бутстреп.
- `experiments/embed-compare/03_ci_and_figures.py`: довірчі інтервали F1 і рисунки (`figures/embed-compare/`).
- `experiments/embed-compare/04_livemcpbench.py`: пошук сервера за запитом на LiveMCPBench.
- `experiments/embed-compare/mvp/app.py`: прототип на Streamlit (пошук за запитом, новий застосунок, оцінювання). Скріншоти: `docs/screens/`.

## Запуск

```bash
pip install -r requirements.txt
streamlit run experiments/embed-compare/mvp/app.py
```

Зріз каталогу (`data/snapshot-2026-12-04/`), кеш векторів (`experiments/clustering-v2/cache/`) і ваги LoRA (`experiments/embed-compare/models/`) у репозиторій не входять.
