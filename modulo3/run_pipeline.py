from __future__ import annotations

import json
import random
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data_processing import (
    build_mappings,
    combine_interactions,
    inspect_data,
    load_data,
    per_user_split,
    verify_partition,
)
from src.baseline_models import ItemKNNModel, MatrixFactorizationModel, PopularityModel
from src.evaluation import catalog_metrics, precision_recall_ndcg, rank_for_user
from src.neural_models import ContentNCFModel
from src.config import load_project_config
from src.visualization import (
    plot_catalog_metrics,
    plot_destination_embeddings,
    plot_interaction_distributions,
    plot_neural_architecture,
    plot_popularity_frequency,
    plot_ranking_metrics,
)


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def profile_recommendation(
    user_row: pd.Series,
    destinations: pd.DataFrame,
    candidates: list[int],
    eval_k: int,
    profile_config: dict,
) -> list[tuple[int, float]]:
    preferences = str(user_row["Preferences"]).lower()
    adults = float(user_row["NumberOfAdults"])
    children = float(user_row["NumberOfChildren"])
    scores = []
    for item in candidates:
        row = destinations.set_index("DestinationID").loc[item]
        score = float(row["Popularity"])
        destination_type = str(row["Type"]).lower()
        state = str(row["State"]).lower()
        if destination_type in preferences or state in preferences:
            score += float(profile_config["type_or_state_bonus"])
        if adults + children >= int(profile_config["large_group_min_size"]) and destination_type in {"nature", "adventure"}:
            score += float(profile_config["large_group_bonus"])
        scores.append((item, score))
    return sorted(scores, key=lambda x: (-x[1], x[0]))[:eval_k]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/final.json")
    args = parser.parse_args()
    project_dir = Path(__file__).resolve().parent
    config = load_project_config(project_dir, args.config)
    seed = int(config["seed"])
    k_values = [int(k) for k in config["k_values"]]
    eval_k = int(config["evaluation_k"])
    neural_config = config["neural"]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    paths_config = config["paths"]
    data_dir = project_dir / paths_config["data"]
    results_dir = project_dir / paths_config["results"]
    figures_dir = results_dir / "figures"
    metrics_dir = results_dir / "metrics"
    recommendations_dir = results_dir / "recommendations"
    models_dir = results_dir / "models"
    for directory in (figures_dir, metrics_dir, recommendations_dir, models_dir):
        directory.mkdir(parents=True, exist_ok=True)

    data = load_data(data_dir)
    diagnosis = inspect_data(data)
    save_json(metrics_dir / "dataset_diagnosis.json", diagnosis)

    interactions = combine_interactions(data)
    interactions.to_csv(metrics_dir / "combined_interactions.csv", index=False)
    plot_interaction_distributions(interactions, figures_dir)

    train, val, test = per_user_split(
        interactions,
        seed=seed,
        val_fraction=float(config["val_fraction"]),
        test_fraction=float(config["test_fraction"]),
    )
    partition_verification = verify_partition(train, val, test)
    save_json(metrics_dir / "partition_verification.json", partition_verification)
    pd.concat([
        train.assign(split="train"),
        val.assign(split="validation"),
        test.assign(split="test"),
    ]).to_csv(metrics_dir / "data_split.csv", index=False)

    users = data["users"]
    destinations = data["destinations"]
    user_ids = sorted(users["UserID"].unique())
    destination_ids = sorted(destinations["DestinationID"].unique())
    user_to_idx, destination_to_idx, user_features, item_features = build_mappings(users, destinations)

    models = {
        "Popularity": PopularityModel().fit(
            train,
            destination_ids,
            count_weight=float(config["popularity"]["count_weight"]),
            rating_weight=float(config["popularity"]["rating_weight"]),
        ),
        "ItemKNN": ItemKNNModel(k=int(config["item_knn"]["k"])).fit(train, user_ids, destination_ids),
        "MatrixFactorization": MatrixFactorizationModel(factors=int(config["matrix_factorization"]["factors"])).fit(
            train, user_ids, destination_ids
        ),
        "ContentNCF": ContentNCFModel(
            embedding_dim=int(neural_config["embedding_dim"]),
            hidden_dim=int(neural_config["hidden_dim"]),
            learning_rate=float(neural_config["learning_rate"]),
            epochs=int(neural_config["epochs"]),
            negatives=int(neural_config["negatives"]),
            seed=seed,
            patience=int(neural_config["patience"]),
            batch_size=int(neural_config["batch_size"]),
            weight_decay=float(neural_config["weight_decay"]),
            dropout=float(neural_config["dropout"]),
        ).fit(
            train,
            val,
            test,
            user_ids,
            destination_ids,
            user_to_idx,
            destination_to_idx,
            user_features,
            item_features,
        ),
    }

    neural_model = models["ContentNCF"]
    neural_checkpoint = models_dir / "content_ncf.pt"
    neural_model.save(neural_checkpoint)
    loaded_neural = ContentNCFModel.load(neural_checkpoint, map_location="cpu")
    checkpoint_equivalence = np.array([
        np.allclose(
            neural_model.score(user_id, destination_ids[:100]),
            loaded_neural.score(user_id, destination_ids[:100]),
            rtol=1e-6,
            atol=1e-7,
        )
        for user_id in user_ids[:20]
    ])
    neural_info = {
        "checkpoint": str(neural_checkpoint),
        "trainable_parameters": neural_model.count_trainable_parameters(),
        "embedding_dim": neural_model.embedding_dim,
        "hidden_dim": neural_model.hidden_dim,
        "learning_rate": neural_model.learning_rate,
        "negatives_per_user": neural_model.negatives,
        "weight_decay": neural_model.weight_decay,
        "seed": neural_model.seed,
        "patience": neural_model.patience,
        "best_epoch": neural_model.best_epoch,
        "stopped_epoch": neural_model.stopped_epoch,
        "restored_best_state": neural_model.restored_best_state,
        "checkpoint_load_equivalent": bool(checkpoint_equivalence.all()),
    }
    save_json(metrics_dir / "neural_model_info.json", neural_info)
    plot_neural_architecture(
        user_feature_dim=user_features.shape[1],
        item_feature_dim=item_features.shape[1],
        embedding_dim=neural_model.embedding_dim,
        hidden_dim=neural_model.hidden_dim,
        trainable_parameters=neural_model.count_trainable_parameters(),
        figures_dir=figures_dir,
    )

    all_metrics = {}
    all_segments = {}
    all_catalog = {}
    all_ranking_recommendations = {}
    model_metric_rows = []
    seen = set(zip(train["UserID"], train["DestinationID"]))
    seen.update(zip(val["UserID"], val["DestinationID"]))
    relevant = {}
    for row in test.itertuples(index=False):
        if row.rating >= 4:
            relevant.setdefault(row.UserID, set()).add(row.DestinationID)

    for model_name, model in models.items():
        metrics, per_user, segments = precision_recall_ndcg(
            model,
            train,
            val,
            test,
            destination_ids,
            k_values,
        )
        all_metrics[model_name] = metrics
        all_segments[model_name] = segments

        recommendations = {}
        for user_id in sorted(relevant):
            candidates = [item for item in destination_ids if (user_id, item) not in seen]
            recommendations[user_id] = [
                item for item, _ in rank_for_user(model, user_id, candidates)[:eval_k]
            ]
        all_ranking_recommendations[model_name] = recommendations
        all_catalog[model_name] = catalog_metrics(recommendations, destination_ids, eval_k)
        for k, values in metrics.items():
            model_metric_rows.append({
                "model": model_name,
                "K": k,
                **values,
                "cold": all_segments[model_name]["cold"].get(k, {}),
                "warm": all_segments[model_name]["warm"].get(k, {}),
            })

    pd.DataFrame(model_metric_rows).to_csv(metrics_dir / "model_comparison.csv", index=False)
    save_json(metrics_dir / "model_comparison.json", all_metrics)
    save_json(metrics_dir / "segments.json", all_segments)
    save_json(metrics_dir / "catalog_metrics.json", all_catalog)
    plot_ranking_metrics(all_metrics, figures_dir)
    plot_catalog_metrics(all_catalog, destinations.set_index("DestinationID")["Popularity"], figures_dir)
    plot_popularity_frequency(
        all_ranking_recommendations,
        destinations.set_index("DestinationID")["Popularity"],
        figures_dir,
    )
    plot_destination_embeddings(
        destinations,
        neural_model.destination_embedding_matrix(),
        destination_ids,
        figures_dir,
    )

    neural_history = pd.DataFrame(models["ContentNCF"].history)
    if not neural_history.empty:
        neural_history.to_csv(metrics_dir / "neural_training_history.csv", index=False)
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(neural_history["epoch"], neural_history["train_loss"], marker="o", label="Train")
        ax.plot(neural_history["epoch"], neural_history["val_loss"], marker="o", label="Validation")
        ax.set_title("Pérdida binaria de Content-NCF")
        ax.set_xlabel("Época")
        ax.set_ylabel("Entropía cruzada binaria")
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures_dir / "neural_training.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    destination_index = destinations.set_index("DestinationID")
    five_profiles = users.head(5)
    user_profiles = []
    for row in five_profiles.itertuples(index=False):
        user_id = int(row.UserID)
        history = interactions[interactions["UserID"] == user_id].merge(
            destination_index.reset_index()[["DestinationID", "Name", "Type", "State"]],
            on="DestinationID",
            how="left",
        )
        profile = {
            "user_id": user_id,
            "profile": {
                "Preferences": row.Preferences,
                "Gender": row.Gender,
                "NumberOfAdults": int(row.NumberOfAdults),
                "NumberOfChildren": int(row.NumberOfChildren),
            },
            "history": history[
                ["DestinationID", "Name", "Type", "State", "rating", "source"]
            ].to_dict("records"),
            "recommendations": {},
        }
        candidates = [
            item for item in destination_ids
            if (user_id, item) not in seen
        ]
        for model_name, model in models.items():
            ranking = rank_for_user(model, user_id, candidates)[:eval_k]
            profile["recommendations"][model_name] = [
                {
                    "DestinationID": int(item),
                    "Name": str(destination_index.loc[item, "Name"]),
                    "score": round(score, 6),
                }
                for item, score in ranking
            ]
        profile["interpretation"] = {
            "potential_relevance": (
                "Las recomendaciones pueden ser potencialmente relevantes cuando coinciden con "
                f"las preferencias declaradas {row.Preferences} o con atributos presentes en el historial observado."
            ),
            "limitations": (
                "La coincidencia de atributos no demuestra preferencia real ni conversión. "
                "Los scores no son probabilidades calibradas."
            ),
            "preferred_types": [
                preference.strip()
                for preference in str(row.Preferences).split(",")
                if preference.strip()
            ],
        }
        user_profiles.append(profile)
    save_json(recommendations_dir / "five_user_profiles.json", {"users": user_profiles})

    cold_results = {}
    cold_test_users = sorted(relevant)
    popular_model = models["Popularity"]
    popular_success = []
    profile_success = []
    for user_id in cold_test_users:
        candidates = destination_ids.copy()
        popular_ranking = [item for item, _ in rank_for_user(popular_model, user_id, candidates)[:eval_k]]
        user_row = users.set_index("UserID").loc[user_id]
        profile_ranking = [
            item for item, _ in profile_recommendation(
                user_row,
                destinations,
                candidates,
                eval_k,
                config["profile_recommendation"],
            )
        ]
        popular_success.append(bool(relevant[user_id].intersection(popular_ranking)))
        profile_success.append(bool(relevant[user_id].intersection(profile_ranking)))
    cold_results["cold_users_evaluated"] = len(cold_test_users)
    cold_results["protocol"] = {
        "simulation": "All historical interactions are hidden when ranking, using only available user profile and test positive set.",
        "profile_preserved": ["Preferences", "Gender", "NumberOfAdults", "NumberOfChildren"],
        "hidden_information": ["All train, validation and test interaction history"],
        "candidate_universe": "All 1000 destinations",
        "positive_definition": "Test rating >= 4",
        "k": eval_k,
        "limitation": "This is a reproducible simulated cold start; it does not represent newly registered users with unknown profile fields.",
    }
    cold_results["Popularity"] = {
        "hit_rate_at_10": float(np.mean(popular_success)) if popular_success else None,
    }
    cold_results["ProfilePopularity"] = {
        "hit_rate_at_10": float(np.mean(profile_success)) if profile_success else None,
    }
    save_json(metrics_dir / "cold_start_comparison.json", cold_results)

    popularity = destinations.set_index("DestinationID")["Popularity"]
    campaign_destination = int(popularity.idxmax())
    campaign_row = destination_index.loc[campaign_destination]
    campaign_segment = users[
        users["Preferences"].str.lower().str.contains(
            str(campaign_row["Type"]).lower(), regex=False
        )
    ]
    campaign = {
        "destination_id": campaign_destination,
        "destination_name": str(campaign_row["Name"]),
        "destination_type": str(campaign_row["Type"]),
        "popularity_observed": float(campaign_row["Popularity"]),
        "segment_size": int(len(campaign_segment)),
        "model_score": float(campaign_row["Popularity"]),
        "scenario_assumptions": [
            "The available interactions do not contain marketing or conversion outcomes.",
            "The estimate is a hypothetical exposure scenario, not a probability of purchase.",
            "Potential conversions are omitted because no click, booking, cost, or campaign outcome is available.",
        ],
        "limitation": "This is not a calibrated conversion forecast.",
        "conversion_scenarios": [
            {
                "hypothetical_rate": rate,
                "hypothetical_conversions": round(len(campaign_segment) * rate),
                "type": "hypothetical",
            }
            for rate in config["marketing"]["hypothetical_rates"]
        ],
        "validation_method": "Run a randomized A/B pilot; estimate conversion on bookings or completed reservations, not recommendation scores.",
    }
    save_json(metrics_dir / "marketing_scenario.json", campaign)

    print("Dataset diagnosis:", json.dumps(diagnosis, ensure_ascii=False))
    print("Train/validation/test:", len(train), len(val), len(test))
    print("Model metrics:", json.dumps(all_metrics, ensure_ascii=False))
    print("Catalog metrics:", json.dumps(all_catalog, ensure_ascii=False))
    print("Cold start:", json.dumps(cold_results, ensure_ascii=False))
    print("Marketing scenario:", json.dumps(campaign, ensure_ascii=False))


if __name__ == "__main__":
    main()
