from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import matplotlib.pyplot as plt

from src.data_processing import build_mappings, combine_interactions, load_data, per_user_split
from src.neural_models import ContentNCFModel
from src.config import load_project_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/final.json")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    config = load_project_config(project_dir, args.config)
    seed = args.seed if args.seed is not None else int(config["seed"])
    epochs = args.epochs if args.epochs is not None else int(config["neural"]["epochs"])
    data_dir = project_dir / config["paths"]["data"]
    data = load_data(data_dir)
    users = data["users"]
    destinations = data["destinations"]
    interactions = combine_interactions(data)
    train, val, test = per_user_split(
        interactions,
        seed=seed,
        val_fraction=float(config["val_fraction"]),
        test_fraction=float(config["test_fraction"]),
    )
    user_ids = sorted(users["UserID"].unique())
    destination_ids = sorted(destinations["DestinationID"].unique())
    user_to_idx, destination_to_idx, user_features, item_features = build_mappings(users, destinations)

    configurations = config["hyperparameter_search"]["configurations"]

    started = time.perf_counter()
    records = []
    for config in configurations:
        model = ContentNCFModel(
            epochs=epochs,
            negatives=int(config["neural"]["negatives"]),
            seed=seed,
            patience=int(config["neural"]["patience"]),
            dropout=float(config["neural"]["dropout"]),
            **config,
        )
        model.fit(
            train, val, test,
            user_ids, destination_ids,
            user_to_idx, destination_to_idx,
            user_features, item_features,
        )
        history = model.history
        best = min(history, key=lambda row: row["val_loss"])
        records.append({
            **config,
            "best_epoch": model.best_epoch,
            "validation_loss": best["val_loss"],
            "trainable_parameters": model.count_trainable_parameters(),
        })

    elapsed = time.perf_counter() - started
    selected = min(records, key=lambda row: row["validation_loss"])
    output = {
        "seed": seed,
        "epochs_per_configuration": epochs,
        "configurations_tested": len(records),
        "elapsed_seconds": elapsed,
        "test_used_in_search": False,
        "records": records,
        "selected": selected,
    }
    output_dir = project_dir / config["paths"]["results"] / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "hyperparameter_search.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [f"E{row['embedding_dim']}/H{row['hidden_dim']}/LR{row['learning_rate']}" for row in records]
    ax.bar(labels, [row["validation_loss"] for row in records])
    ax.set_title("Búsqueda reducida por validación — Content-NCF")
    ax.set_xlabel("Configuración")
    ax.set_ylabel("Validation loss")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(project_dir / config["paths"]["results"] / "figures" / "hyperparameter_search.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
