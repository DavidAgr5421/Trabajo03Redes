from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import matplotlib.pyplot as plt

from src.data_processing import build_mappings, combine_interactions, load_data, per_user_split
from src.neural_models import ContentNCFModel
from src.config import add_config_arguments, config_from_args, neural_kwargs, split_kwargs


def main() -> None:
    parser = argparse.ArgumentParser(description="Búsqueda reducida de hiperparámetros de Content-NCF (sin usar test)")
    add_config_arguments(parser)
    parser.add_argument("--epochs", type=int, help="atajo de --set hyperparameter_search.epochs=N")
    parser.add_argument("--seed", type=int, help="atajo de --set hyperparameter_search.seed=N")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    config = config_from_args(project_dir, args)
    search_config = config.get("hyperparameter_search", {})
    seed = args.seed if args.seed is not None else search_config.get("seed")
    seed = int(seed) if seed is not None else int(config["seed"])
    epochs = args.epochs if args.epochs is not None else search_config.get("epochs")
    epochs = int(epochs) if epochs is not None else int(config["neural"]["epochs"])
    data_dir = project_dir / config["paths"]["data"]
    data = load_data(data_dir)
    users = data["users"]
    destinations = data["destinations"]
    interactions = combine_interactions(data)
    train, val, test = per_user_split(
        interactions,
        seed=seed,
        **split_kwargs(config),
    )
    user_ids = sorted(users["UserID"].unique())
    destination_ids = sorted(destinations["DestinationID"].unique())
    user_to_idx, destination_to_idx, user_features, item_features = build_mappings(users, destinations)

    configurations = list(search_config["configurations"])
    if search_config.get("max_configurations") is not None:
        configurations = configurations[: int(search_config["max_configurations"])]

    started = time.perf_counter()
    records = []
    for candidate in configurations:
        # Cada candidata sobrescribe a la sección "neural"; lo no indicado se hereda de ella.
        merged = {**config["neural"], **candidate, "epochs": epochs}
        model = ContentNCFModel(**neural_kwargs(config, merged), seed=seed)
        model.fit(
            train, val, test,
            user_ids, destination_ids,
            user_to_idx, destination_to_idx,
            user_features, item_features,
        )
        history = model.history
        best = min(history, key=lambda row: row["val_loss"])
        records.append({
            **candidate,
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
