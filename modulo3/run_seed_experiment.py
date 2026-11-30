from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.data_processing import build_mappings, combine_interactions, load_data, per_user_split
from src.evaluation import catalog_metrics, precision_recall_ndcg
from src.neural_models import ContentNCFModel
from src.config import load_project_config


def summarize(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    best_index = int(np.argmax(array))
    worst_index = int(np.argmin(array))
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "best": float(array[best_index]),
        "worst": float(array[worst_index]),
        "min": float(array.min()),
        "max": float(array.max()),
        "median": float(np.median(array)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/final.json")
    parser.add_argument("--seeds", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--start-seed", type=int)
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    config = load_project_config(project_dir, args.config)
    seed_count = args.seeds if args.seeds is not None else int(config["seed_experiment"]["count"])
    epochs = args.epochs if args.epochs is not None else int(config["neural"]["epochs"])
    start_seed = args.start_seed if args.start_seed is not None else int(config["seed_experiment"]["start_seed"])
    neural_config = config["neural"]
    k_values = [int(k) for k in config["k_values"]]
    data = load_data(project_dir / config["paths"]["data"])
    users = data["users"]
    destinations = data["destinations"]
    interactions = combine_interactions(data)
    train, val, test = per_user_split(
        interactions,
        seed=int(config["seed"]),
        val_fraction=float(config["val_fraction"]),
        test_fraction=float(config["test_fraction"]),
    )
    user_ids = sorted(users["UserID"].unique())
    destination_ids = sorted(destinations["DestinationID"].unique())
    user_to_idx, destination_to_idx, user_features, item_features = build_mappings(users, destinations)

    seeds = [start_seed + i for i in range(seed_count)]
    runs = []
    failures = []
    started = time.perf_counter()
    for seed in seeds:
        run_started = time.perf_counter()
        try:
            model = ContentNCFModel(
                embedding_dim=int(neural_config["embedding_dim"]),
                hidden_dim=int(neural_config["hidden_dim"]),
                learning_rate=float(neural_config["learning_rate"]),
                epochs=epochs,
                negatives=int(neural_config["negatives"]),
                seed=seed,
                patience=int(neural_config["patience"]),
                weight_decay=float(neural_config["weight_decay"]),
                batch_size=int(neural_config["batch_size"]),
                dropout=float(neural_config["dropout"]),
            )
            model.fit(
                train, val, test,
                user_ids, destination_ids,
                user_to_idx, destination_to_idx,
                user_features, item_features,
            )
            metrics, _, _ = precision_recall_ndcg(
                model, train, val, test, destination_ids, k_values
            )
            recommendations = {}
            for user_id in sorted(set(test[test["rating"] >= 4]["UserID"])):
                seen = set(train[train["UserID"] == user_id]["DestinationID"])
                seen.update(val[val["UserID"] == user_id]["DestinationID"])
                candidates = [item for item in destination_ids if item not in seen]
                recommendations[user_id] = [
                    item
                    for item, _ in sorted(
                        zip(candidates, model.score(user_id, candidates)),
                        key=lambda pair: (-float(pair[1]), int(pair[0])),
                    )[:10]
                ]
            catalog = catalog_metrics(recommendations, destination_ids, int(config["evaluation_k"]))
            runs.append({
                "seed": seed,
                "metrics": metrics,
                "catalog": catalog,
                "best_epoch": model.best_epoch,
                "stopped_epoch": model.stopped_epoch,
                "elapsed_seconds": time.perf_counter() - run_started,
            })
        except Exception as error:
            failures.append({
                "seed": seed,
                "elapsed_seconds": time.perf_counter() - run_started,
                "error": f"{type(error).__name__}: {error}",
            })

    elapsed = time.perf_counter() - started
    summary = {
        "seeds_requested": seed_count,
        "seeds_executed": len(runs),
        "seeds_failed": len(failures),
        "elapsed_seconds": elapsed,
    }
    for k in k_values:
        precision = [run["metrics"][k]["precision"] for run in runs]
        recall = [run["metrics"][k]["recall"] for run in runs]
        ndcg = [run["metrics"][k]["ndcg"] for run in runs]
        summary[f"K{k}"] = {
            "precision": summarize(precision),
            "recall": summarize(recall),
            "ndcg": summarize(ndcg),
        }
    summary["catalog"] = summarize([run["catalog"]["catalog_coverage"] for run in runs])

    output = {"runs": runs, "failures": failures, "summary": summary}
    metrics_dir = project_dir / config["paths"]["results"] / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "neural_seed_experiment.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    individual_rows = []
    for run in runs:
        row = {
            "seed": run["seed"],
            "best_epoch": run["best_epoch"],
            "stopped_epoch": run["stopped_epoch"],
            "elapsed_seconds": run["elapsed_seconds"],
        }
        for k in k_values:
            for metric in ("precision", "recall", "ndcg"):
                row[f"{metric}@{k}"] = run["metrics"][k][metric]
        row[f"catalog_coverage@{config['evaluation_k']}"] = run["catalog"]["catalog_coverage"]
        row["top10_destination_share"] = run["catalog"]["top10_destination_share"]
        individual_rows.append(row)
    pd.DataFrame(individual_rows).to_csv(
        metrics_dir / "neural_seed_experiment.csv",
        index=False,
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for axis, metric_name in zip(axes, ("precision", "recall", "ndcg")):
        for k in k_values:
            values = [run["metrics"][k][metric_name] for run in runs]
            axis.scatter([k] * len(values), values, alpha=0.7)
        axis.set_title(metric_name.upper())
        axis.set_xlabel("K")
        axis.set_ylabel(metric_name)
        axis.set_xticks(k_values)
    fig.suptitle("Variabilidad entre semillas — Content-NCF")
    fig.tight_layout()
    fig.savefig(project_dir / config["paths"]["results"] / "figures" / "neural_seed_variability.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for axis, metric_name in zip(axes, ("precision", "recall", "ndcg")):
        groups = [
            [run["metrics"][k][metric_name] for run in runs]
            for k in k_values
        ]
        axis.boxplot(groups, tick_labels=k_values)
        axis.set_title(f"{metric_name.upper()} por K")
        axis.set_xlabel("K")
        axis.set_ylabel(metric_name)
    fig.suptitle("Distribución entre 30 semillas — Content-NCF")
    fig.tight_layout()
    fig.savefig(project_dir / config["paths"]["results"] / "figures" / "neural_seed_boxplot.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
