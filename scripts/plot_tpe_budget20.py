import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {"ml1m": "MovieLens-1M", "beauty": "Amazon Beauty", "games": "Amazon Video Games"}
MODELS = ("popular", "zero", "pad", "bos")
LABELS = ("MostPopular", "Zero", "PAD", "BOS")
COLORS = ("#9ca3af", "#93a4b5", "#147d92", "#e7a13d")
NOTEBOOKS = {"ml1m": "bayesian_search_ml1m.ipynb", "beauty": "bayesian_search.ipynb",
             "games": "bayesian_search_games.ipynb"}


def final_summary(path, dataset, budget):
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    streams = ["".join(o.get("text", [])) for c in cells for o in c.get("outputs", [])]
    if not any(f"Зафиксировано {budget} конфигураций на кодировку" in s for s in streams):
        return {}
    rows = {}
    for block in streams:
        for line in block.splitlines():
            parts = line.split()
            if len(parts) != 15 or parts[0] != dataset or parts[1] not in MODELS:
                continue
            _, mode, seeds, n, ndcg, sd, hr, val, fit, rss, *_ = parts
            if int(seeds) != (1 if mode == "popular" else 3):
                raise ValueError(f"{dataset}/{mode}: неожидаемое число seed")
            rows[mode] = dict(dataset=dataset, model=mode, candidates=budget, seeds=int(seeds), n=int(n),
                              ndcg=float(ndcg), ndcg_sd=float(sd), hr=float(hr),
                              val_ndcg=float(val), train_seconds=float(fit), peak_rss_mb=float(rss))
    if rows and set(rows) != set(MODELS):
        raise ValueError(f"{dataset}: test-сводка неполная")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "Experiments" / "tpe_budget20")
    parser.add_argument("--available-budgets", action="store_true",
                        help="Использовать сохранённые 29 кандидатов Beauty и 20 для остальных.")
    args = parser.parse_args()
    budgets = {ds: 29 if args.available_budgets and ds == "beauty" else 20 for ds in DATASETS}
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = {ds: final_summary(ROOT / "notebooks" / name, ds, budgets[ds]) for ds, name in NOTEBOOKS.items()}
    all_rows = [row for summary in summaries.values() for row in summary.values()]
    if not all_rows:
        raise RuntimeError("Нет финальных test-сводок для 20 конфигураций.")
    with (args.output / "test_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    for metric, ylabel, filename in [("ndcg", "Test NDCG@10", "quality"),
                                      ("train_seconds", "Время обучения, с", "training_time"),
                                      ("peak_rss_mb", "Peak RSS, MiB", "memory")]:
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
        for (ds, title), ax in zip(DATASETS.items(), axes):
            ax.set_title(f"{title} · {budgets[ds]} кандидатов")
            ax.set_ylabel(ylabel)
            ax.spines[["top", "right"]].set_visible(False)
            rows = summaries[ds]
            if not rows:
                ax.text(.5, .55, "Нет test-оценки\nпри 20 конфигурациях", ha="center",
                        va="center", transform=ax.transAxes, color="#64748b")
                ax.set_yticks([])
            else:
                values = [rows[m][metric] for m in MODELS]
                ax.bar(range(4), values, color=COLORS)
                if metric == "ndcg":
                    sd = [np.nan_to_num(rows[m]["ndcg_sd"], nan=0.) for m in MODELS]
                    ax.errorbar(range(4), values, yerr=sd, fmt="none", capsize=3, color="#273647")
            ax.set_xticks(range(4), LABELS, rotation=35, ha="right")
            ax.set_xlim(-.55, 3.55)
        fig.suptitle("Optuna TPE · seed 17, 29, 43")
        fig.savefig(args.output / f"{filename}.png", dpi=180)
        plt.close(fig)
    print(args.output)

if __name__ == "__main__":
    main()
