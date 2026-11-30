from __future__ import annotations

import time
import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from src.baseline_models import PopularityModel
from src.data_processing import combine_interactions, load_data, per_user_split
from src.evaluation import rank_for_user
from src.config import load_project_config


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/final.json")
    args=parser.parse_args()
    started = time.perf_counter()
    project_dir = Path(__file__).resolve().parent
    config=load_project_config(project_dir,args.config)
    data = load_data(project_dir / config["paths"]["data"])
    interactions = combine_interactions(data)
    train, _, _ = per_user_split(
        interactions,
        seed=int(config["seed"]),
        val_fraction=float(config["val_fraction"]),
        test_fraction=float(config["test_fraction"]),
    )

    destinations = data["destinations"]
    destination_ids = sorted(destinations["DestinationID"].unique())
    model = PopularityModel().fit(
        train,
        destination_ids,
        count_weight=float(config["popularity"]["count_weight"]),
        rating_weight=float(config["popularity"]["rating_weight"]),
    )
    candidates = destination_ids
    ranking = rank_for_user(model, int(data["users"]["UserID"].iloc[0]), candidates)[:int(config["evaluation_k"])]

    destination_index = destinations.set_index("DestinationID")
    rows = []
    for rank, (destination_id, score) in enumerate(ranking, start=1):
        rows.append({
            "rank": rank,
            "destination_id": int(destination_id),
            "name": str(destination_index.loc[destination_id, "Name"]),
            "score": round(float(score), 6),
        })

    demo_dir = project_dir / "results" / "demo"
    demo_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    names = [row["name"] for row in rows]
    scores = [row["score"] for row in rows]
    ax.barh(list(reversed(names)), list(reversed(scores)))
    ax.set_title("Demostración — Top-10 Popularidad")
    ax.set_xlabel("Puntuación")
    fig.tight_layout()
    figure_path = demo_dir / "demo_top10.png"
    fig.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    elapsed = time.perf_counter() - started
    print("Demostración ejecutada")
    print(f"Tiempo medido: {elapsed:.3f} segundos")
    for row in rows:
        print(f"{row['rank']:2d}. {row['name']} (ID {row['destination_id']}), score={row['score']}")
    print(f"Figura: {figure_path}")


if __name__ == "__main__":
    main()
