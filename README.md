# Zero, PAD и BOS в LA-SATF

**[Финальный отчёт (PDF)](docs/final/Паддинг_и_метка_начала_истории_в_тензорных_последовательных_рекомендациях_финальный_отчет.pdf)** · [Итоговые метрики (CSV)](Experiments/tpe_available_budgets/test_summary.csv) · [Как воспроизвести результаты](#финальный-отчёт)

Сравниваем три способа заполнить историю короче 50 событий. Zero оставляет пустые позиции, PAD повторяет служебный айтем, BOS ставит одну метку перед первым событием. Датасеты — MovieLens-1M, Amazon Beauty и Amazon Video Games. Основная метрика — NDCG@10 следующего айтема.

## Эксперименты

| Ноутбук | Что проверяет | Результат |
|---|---|---|
| [Пилот в Colab](notebooks/satf_padding_bos_all_in_one.ipynb) | Сравнение кодировок и бейзлайнов при фиксированных параметрах, контроль веса маркеров | CSV, графики и ZIP с 39 основными и 54 контрольными запусками |
| [Отключение PAD](notebooks/experiments.ipynb) | Вклад PAD при прогнозе с параметрами пилота | Парные разности NDCG и ранги пользователей |
| [Кривые пилота](notebooks/learning_curves.ipynb) и [после TPE](notebooks/tuned_learning_curves.ipynb) | Изменение качества на Beauty до 20 итераций HOOI | Validation NDCG по итерациям и времени |
| [Сетка](notebooks/hyperparameter_search.ipynb) и Optuna TPE ([Beauty](notebooks/bayesian_search.ipynb), [Games](notebooks/bayesian_search_games.ipynb), [MovieLens](notebooks/bayesian_search_ml1m.ipynb)) | Подбор отдельно для каждой кодировки по validation | Конфигурации, test NDCG, время и память |
| [Отключение после TPE](notebooks/p0_tuned_inference_ablation.ipynb) | Прогноз с PAD/BOS и без маркера на одних обученных факторах | Парные разности на test |
| [Scaling](notebooks/p0_scaling.ipynb) | Частотные веса реальных айтемов при общих параметрах | Кривые качества и разности с Zero на validation |
| [Нормализация Hankel](notebooks/p0_hankel_normalization.ipynb) | Норма маркера и норма всей истории при обучении | Разности validation NDCG |
| [Поздний сплит Beauty](notebooks/p1_temporal_scaling_beauty.ipynb) | Устойчивость сравнения Zero и PAD при scaling 0,35 и 0,80 | Разности по seed и график двух периодов |

[Журнал экспериментов](Experiments/README.md) · [График после TPE](Experiments/tpe_available_budgets/quality.png) · [Пилотный отчёт](docs/interim/interim_report.pdf) · [Протокол](docs/interim/protocol.md)

## Запуск

Для пилота в Colab достаточно открыть самостоятельный ноутбук из таблицы и выполнить ячейки по порядку. Данные скачиваются при запуске. Для работы из репозитория:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,report]' threadpoolctl optuna
python -m pytest -q
python -m satf_padding.experiment --output results/reproduced
python scripts/verify_results.py --results results/reproduced
python scripts/summarize.py --results results/reproduced
```

Для контрольных запусков передайте `--config configs/ablations.json` в команды обучения и проверки и используйте отдельную выходную папку. Для сохранённых результатов пилота используйте ревизию `a594bb6`. Проверка и кэш сравнивают SHA-256 исходников, поэтому даже правка комментариев меняет этот хеш.

Остальные ноутбуки используют checkout проекта. Кривые после TPE читают `selected_configs.csv` из запуска Optuna. Данные по умолчанию загружаются в `data/raw`.

## Где лежит код

- [tensor.py](src/satf_padding/tensor.py) реализует кодировки, разреженные Hankel-операции, HOOI и прогноз.
- [sasrec.py](src/satf_padding/sasrec.py) реализует бейзлайн SASRec.
- [data.py](src/satf_padding/data.py) готовит временное разбиение и каталог train. [evaluation.py](src/satf_padding/evaluation.py) считает ранги по каталогу.
- [experiment.py](src/satf_padding/experiment.py) сохраняет JSON с метриками и NPZ с рангами по каждому запуску. [scripts](scripts) проверяют результаты, строят графики и собирают отчёт и Colab-ноутбук.

Основа реализации — [LA-SATF, Frolov и Oseledets](https://doi.org/10.1109/ACCESS.2023.3234863) и [SASRec, Kang и McAuley](https://arxiv.org/abs/1808.09781).

## Финальный отчёт

Для воспроизведения раздела 6.7 нужен Python 3.10 или новее. Установите зависимости из раздела «Запуск». Предварительно запускать пилот не требуется. Из корня проекта можно проверить девять [конфигураций LA-SATF](configs) без обучения.

```bash
python scripts/reproduce_selected.py --dry-run
```

Для обучения с тремя инициализациями (17, 29 и 43) выполните команду без флага.

```bash
python scripts/reproduce_selected.py
```

Сравните `results/selected/summary.csv` со строками Zero, PAD и BOS в [итоговой таблице](Experiments/tpe_available_budgets/test_summary.csv). Скрипт запускает только LA-SATF. Для дополнительных ноутбуков установите JupyterLab и запускайте его из корня проекта.

Для кривых с настройками TPE параметры из отчёта сохранены в results/adaptive_tuning/report/completed_29/selected_configs.csv. Если повторяете сам поиск Beauty, задайте TRIALS_PER_MODE = 29. В ячейках со старым путём 9e5775418308 укажите каталог своего запуска. Для кривых оставьте один selected_configs.csv в путях */completed_29/ или укажите selected_path вручную. Траектория TPE зависит от версии Optuna. Готовые конфигурации не зависят от повторного поиска.
