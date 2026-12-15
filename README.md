# Модуль функціонального подання MCP-застосунків

Курсовий проєкт з дисципліни «Проєкт з створення модуля аналізу даних у інформаційній системі», НУ «Львівська політехніка», група ШІ-43, Дмитро Юнко, 2026.

Модель-учень (Qwen3-Embedding-0.6B + LoRA) будує з сирого документа застосунку (назва, опис, інструменти) вектор, близький до вектора його LLM-резюме (модель-вчитель: резюме Claude Haiku, закодоване базовою моделлю). Подання порівнюються за функціональною схожістю, кластеризацією та пошуком сервера за запитом на LiveMCPBench.

## Результати (6 237 тестових застосунків)

| | A: назва й опис | C: документ з інструментами | S: LLM-резюме | Учень |
|---|---|---|---|---|
| Точність на трійках (462) | 0,708 | 0,751 | 0,807 | 0,810 |
| F1 кластерів, k = 100 | 0,550 | 0,571 | 0,599 | 0,595 |
| LiveMCPBench Recall@5, 70 серверів | 0,670 | 0,695 | 0,736 | 0,739 |
| LiveMCPBench Recall@5, 70 + 6 237 застосунків | 0,232 | 0,296 | 0,426 | 0,397 |

Базові лінії на LiveMCPBench (Recall@5, 70 серверів / 70 + 6 237): BM25 на документі C 0,644 / 0,236, лінійне відображення A→S (гребенева регресія) 0,679 / 0,275. У відкритому наборі учень кращий за A на 16,5 в. п. (95% ДІ [10,1; 23,4]), за BM25 на 16,1 в. п. ([5,1; 26,2]) і зберігає 85% виграшу S над A без виклику LLM. Обробка нового застосунку: 0,46 с на Apple M4.

Довірчі інтервали та всі метрики: `experiments/embed-compare/results.json`, `results_livemcpbench.json`, `results_extra.json`, `experiments/embed-compare/README.md`.

Обмеження:
- кандидатів для трійок взято із сусідів у просторі S, тому трійки зміщені на користь S і учня: на 89 трійках, де Opus не погодився з S, учень має 0,393, а A 0,551; незалежна перевірка – LiveMCPBench;
- контрольну точку учня (крок 389 з 1 558 запланованих) обрано на тих самих 462 трійках; одне навчання, одне зерно;
- при k = 50 перевага учня над C у F1 кластерів зникає (0,572 проти 0,581).

## Структура

- `experiments/clustering-v2/colab_distill/distill.py`: навчання моделі-учня (Colab, GPU T4). Заплановано 2 епохи (1 558 кроків), зупинено після 778 кроків (~4 год), використано контрольну точку після 389 кроків.
- `experiments/embed-compare/00_parity_student.py`: перевірка, що локальний адаптер відтворює вектори з Colab.
- `experiments/embed-compare/01_embed_base_c.py`: вектори базової моделі для документа з інструментами.
- `experiments/embed-compare/02_compare.py`: схожість, кластеризація, бутстреп.
- `experiments/embed-compare/03_ci_and_figures.py`: довірчі інтервали F1 і рисунки (`figures/embed-compare/`).
- `experiments/embed-compare/04_livemcpbench.py`: пошук сервера за запитом на LiveMCPBench.
- `experiments/embed-compare/06_baselines_errors.py`: BM25, лінійне відображення A→S, розбиття трійок, розбір задач, частка обрізаних документів і час обробки (`results_extra.json`).
- `experiments/embed-compare/mvp/app.py`: прототип на Streamlit (пошук за запитом, новий застосунок, оцінювання). Скріншоти: `docs/screens/`.

## Запуск

```bash
pip install -r requirements.txt
streamlit run experiments/embed-compare/mvp/app.py
```

У репозиторій не входять дані, тому скрипти й прототип потребують:
- `data/snapshot-2026-12-04/app_families.jsonl`: зріз каталогу (31 185 застосунків);
- `experiments/clustering-v2/cache/`: `ids.txt`, `split_is_test.npy`, вектори `emb_prod_a.f16.npy`, `emb_0.6b_s_instr.f16.npy`, `distill_out/emb_student_0.6B_c_1024.f16.npy`, трійки `triplets_eval.jsonl`, кластери `k100_assign.json`, `k100_final_cats.json`;
- `experiments/embed-compare/models/student_0.6B_c_1024/`: ваги LoRA;
- `experiments/embed-compare/external/livemcpbench/`: `tools.json`, `tasks.json` з репозиторію LiveMCPBench (Apache-2.0).
