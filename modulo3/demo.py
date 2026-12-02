"""Demostración del Módulo 3 (< 2 min): entrena y evalúa los modelos con la configuración vigente.

Uso (desde la raíz o desde modulo3/):
    python modulo3/demo.py --set neural.embedding_dim=16 --set evaluation_k=5

Escribe en paths.demo (por defecto results/demo_run/, ignorada por git); no toca results/ final.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.baseline_models import ItemKNNModel, MatrixFactorizationModel, PopularityModel, profile_recommendation
from src.config import (
    add_config_arguments,
    config_from_args,
    evaluation_kwargs,
    neural_kwargs,
    split_kwargs,
)
from src.data_processing import build_mappings, combine_interactions, load_data, per_user_split
from src.evaluation import precision_recall_ndcg, rank_for_user
from src.neural_models import ContentNCFModel

MODEL_LABELS = {
    "popularity": "Popularity",
    "item_knn": "ItemKNN",
    "matrix_factorization": "MatrixFactorization",
    "content_ncf": "ContentNCF",
}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Demostración del Módulo 3 (< 2 min)")
    add_config_arguments(parser)
    args = parser.parse_args()
    started = time.perf_counter()
    project_dir = Path(__file__).resolve().parent
    config = config_from_args(project_dir, args)
    demo_cfg = config["demo"]
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    unknown = [m for m in demo_cfg["models"] if m not in MODEL_LABELS]
    if unknown:
        raise SystemExit(f"Error de configuración: demo.models desconocidos {unknown}; válidos: {list(MODEL_LABELS)}")

    out_dir = project_dir / config["paths"]["demo"]
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_data(project_dir / config["paths"]["data"])
    users, destinations = data["users"], data["destinations"]
    interactions = combine_interactions(data)
    train, val, test = per_user_split(interactions, seed=seed, **split_kwargs(config))
    user_ids = sorted(users["UserID"].unique())
    destination_ids = sorted(destinations["DestinationID"].unique())
    k_values = [int(k) for k in config["k_values"]]
    eval_k = int(config["evaluation_k"])
    top_n = int(demo_cfg["top_n"]) if demo_cfg["top_n"] is not None else eval_k
    demo_user = int(demo_cfg["user_id"]) if demo_cfg["user_id"] is not None else int(user_ids[0])
    if demo_user not in set(user_ids):
        raise SystemExit(f"Error de configuración: demo.user_id={demo_user} no existe")

    models = {}
    timings = {}
    for key in demo_cfg["models"]:
        t0 = time.perf_counter()
        if key == "popularity":
            models[key] = PopularityModel().fit(
                train, destination_ids,
                count_weight=float(config["popularity"]["count_weight"]),
                rating_weight=float(config["popularity"]["rating_weight"]),
            )
        elif key == "item_knn":
            models[key] = ItemKNNModel(k=int(config["item_knn"]["k"])).fit(train, user_ids, destination_ids)
        elif key == "matrix_factorization":
            models[key] = MatrixFactorizationModel(factors=int(config["matrix_factorization"]["factors"])).fit(
                train, user_ids, destination_ids)
        else:
            user_to_idx, destination_to_idx, user_features, item_features = build_mappings(users, destinations)
            models[key] = ContentNCFModel(**neural_kwargs(config), seed=seed).fit(
                train, val, test, user_ids, destination_ids,
                user_to_idx, destination_to_idx, user_features, item_features)
        timings[key] = round(time.perf_counter() - t0, 2)

    print("=== Parámetros efectivos (configs/final.json + --set) ===")
    print(f"seed={seed}  k_values={k_values}  evaluation_k={eval_k}  positive_rating_threshold={config['positive_rating_threshold']}")
    print(f"partición: val={config['val_fraction']} test={config['test_fraction']}  train/val/test={len(train)}/{len(val)}/{len(test)}")
    if "content_ncf" in models:
        m = models["content_ncf"]
        print(f"neural: embedding_dim={m.embedding_dim} hidden_dim={m.hidden_dim} hidden_layers={m.hidden_layers} "
              f"activation={m.activation} dropout={m.dropout} lr={m.learning_rate} weight_decay={m.weight_decay} "
              f"optimizer={m.optimizer_name} loss={m.loss_name} batch={m.batch_size} negatives={m.negatives} "
              f"epochs<={m.epochs} (parada en {m.stopped_epoch}, mejor {m.best_epoch}) patience={m.patience} "
              f"parámetros={m.count_trainable_parameters()}")
    print(f"item_knn.k={config['item_knn']['k']}  factors={config['matrix_factorization']['factors']}  "
          f"popularity={config['popularity']}")

    print(f"\n=== Métricas de ranking en test (positivo: calificación >= {config['positive_rating_threshold']:g}) ===")
    all_metrics = {}
    for key, model in models.items():
        metrics, _, _ = precision_recall_ndcg(model, train, val, test, destination_ids, k_values,
                                              **evaluation_kwargs(config))
        all_metrics[MODEL_LABELS[key]] = metrics
        for k, v in metrics.items():
            print(f"{MODEL_LABELS[key]:20s} K={k:<3d} P={v['precision']:.4f} R={v['recall']:.4f} "
                  f"NDCG={v['ndcg']:.4f} (usuarios={v['users_evaluated']})")

    seen = set(zip(train["UserID"], train["DestinationID"])) | set(zip(val["UserID"], val["DestinationID"]))
    candidates = [d for d in destination_ids if (demo_user, d) not in seen]
    names = destinations.set_index("DestinationID")["Name"]
    recommendations = {}
    print(f"\n=== Top-{top_n} para el usuario {demo_user} ===")
    for key, model in models.items():
        ranking = rank_for_user(model, demo_user, candidates)[:top_n]
        recommendations[MODEL_LABELS[key]] = [
            {"rank": i, "destination_id": d, "name": str(names.loc[d]), "score": round(s, 6)}
            for i, (d, s) in enumerate(ranking, start=1)
        ]
        print(f"{MODEL_LABELS[key]}: " + "; ".join(f"{r['name']} ({r['destination_id']})" for r in recommendations[MODEL_LABELS[key]]))

    profile_cfg = config["profile_recommendation"]
    user_row = users.set_index("UserID").loc[demo_user]
    profile_ranking = profile_recommendation(user_row, destinations, destination_ids, top_n, profile_cfg)
    recommendations["ProfilePopularity (arranque en frío)"] = [
        {"rank": i, "destination_id": int(d), "name": str(names.loc[d]), "score": round(float(s), 6)}
        for i, (d, s) in enumerate(profile_ranking, start=1)
    ]
    print(f"\nArranque en frío (bonus tipo/estado={profile_cfg['type_or_state_bonus']}, grupo>={profile_cfg['large_group_min_size']}"
          f" +{profile_cfg['large_group_bonus']}), preferencias={user_row['Preferences']}:")
    print("; ".join(f"{r['name']} (score {r['score']})" for r in recommendations["ProfilePopularity (arranque en frío)"]))

    plot_key = "content_ncf" if "content_ncf" in models else next(iter(models))
    plot_rows = recommendations[MODEL_LABELS[plot_key]]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh([r["name"] for r in reversed(plot_rows)], [r["score"] for r in reversed(plot_rows)])
    ax.set_title(f"Demostración — Top-{top_n} {MODEL_LABELS[plot_key]} (usuario {demo_user})")
    ax.set_xlabel("Puntuación")
    fig.tight_layout()
    figure_path = out_dir / "demo_top10.png"
    fig.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    elapsed = time.perf_counter() - started
    summary = {
        "elapsed_seconds": round(elapsed, 2),
        "model_fit_seconds": timings,
        "demo_user": demo_user,
        "metrics": all_metrics,
        "recommendations": recommendations,
        "effective_config": config,
    }
    (out_dir / "demo_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\nTiempo medido: {elapsed:.1f} segundos (ajuste por modelo: {timings})")
    print(f"Salidas en: {out_dir}")


if __name__ == "__main__":
    main()
