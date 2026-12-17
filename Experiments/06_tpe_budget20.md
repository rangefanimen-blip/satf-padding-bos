# Optuna TPE при бюджете 20 конфигураций

**На Video Games Zero выиграл на всех трёх seed** и набрал вдвое больше NDCG@10, чем MostPopular. На MovieLens-1M BOS опередил MostPopular всего на 0,000164 при стандартном отклонении по seed 0,001755.

Для каждой кодировки выбрали лучшую из 20 конфигураций по среднему validation NDCG@10 на seed 17, 29 и 43. На [Beauty](04_tpe_beauty.md) проверили 29 конфигураций, поэтому её панель здесь пустая.

## Средний test NDCG@10

| Датасет | MostPopular | Zero | PAD | BOS |
|---|---:|---:|---:|---:|
| MovieLens-1M | 0,028487 | 0,028315 | 0,026796 | **0,028651** |
| Video Games | 0,012223 | **0,024448** | 0,017902 | 0,020719 |

## Выбранные параметры при K = 50

| Датасет | Кодировка | Ранги | Окно | Scaling | Decay | Итерации | Validation NDCG@10 |
|---|---|---|---:|---:|---:|---:|---:|
| MovieLens-1M | Zero | (32,32,3,2) | 8 | 0,95 | 1,25 | 15 | 0,035769 |
| MovieLens-1M | PAD | (24,24,2,3) | 15 | 0,75 | 0,50 | 5 | 0,029839 |
| MovieLens-1M | BOS | (32,32,3,2) | 15 | 0,90 | 1,00 | 3 | 0,033542 |
| Video Games | Zero | (24,24,1,3) | 5 | 0,35 | 0,50 | 8 | 0,023930 |
| Video Games | PAD | (24,24,2,2) | 10 | 0,80 | 1,75 | 8 | 0,015870 |
| Video Games | BOS | (24,24,1,3) | 8 | 0,45 | 1,25 | 20 | 0,019522 |

![Качество на test](tpe_budget20/quality.png)

![Время обучения](tpe_budget20/training_time.png)

![Пиковая память](tpe_budget20/memory.png)

[Ноутбук MovieLens](../notebooks/bayesian_search_ml1m.ipynb) · [Ноутбук Video Games](../notebooks/bayesian_search_games.ipynb) · [Код графиков](../scripts/plot_tpe_budget20.py)
