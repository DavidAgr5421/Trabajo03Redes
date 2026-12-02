from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.manifold import TSNE


sns.set_theme(style="whitegrid")


def plot_interaction_distributions(interactions: pd.DataFrame, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    user_counts = interactions.groupby("UserID").size()
    destination_counts = interactions.groupby("DestinationID").size()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(user_counts, bins=12, kde=False, ax=axes[0])
    axes[0].set_title("Distribución de interacciones por usuario")
    axes[0].set_xlabel("Número de interacciones")
    axes[0].set_ylabel("Cantidad de usuarios")
    sns.histplot(destination_counts, bins=20, kde=False, ax=axes[1])
    axes[1].set_title("Distribución de interacciones por destino")
    axes[1].set_xlabel("Número de interacciones")
    axes[1].set_ylabel("Cantidad de destinos")
    fig.tight_layout()
    fig.savefig(figures_dir / "interaction_distributions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_ranking_metrics(all_metrics: dict[str, dict], figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for metric_index, metric in enumerate(("precision", "recall", "ndcg")):
        ax = axes[metric_index]
        for model_name, metrics in all_metrics.items():
            ks = sorted(metrics)
            values = [metrics[k][metric] for k in ks]
            ax.plot(ks, values, marker="o", label=model_name)
        ax.set_title(f"{metric.upper()}@K por modelo")
        ax.set_xlabel("K")
        ax.set_ylabel(metric.upper())
        ax.set_xticks(ks)
        ax.grid(True, alpha=0.3)
    axes[-1].legend(loc="best")
    fig.tight_layout()
    fig.savefig(figures_dir / "ranking_metrics.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_catalog_metrics(all_catalog: dict[str, dict], destination_popularity: pd.Series, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    names = list(all_catalog)
    coverage = [all_catalog[name]["catalog_coverage"] for name in names]
    popular_share = [all_catalog[name]["top10_destination_share"] for name in names]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(names, coverage)
    axes[0].set_title("Cobertura del catálogo")
    axes[0].set_xlabel("Modelo")
    axes[0].set_ylabel("Fracción del catálogo")
    axes[0].tick_params(axis="x", rotation=25)
    axes[1].bar(names, popular_share)
    axes[1].set_title("Concentración en los 10 destinos más populares")
    axes[1].set_xlabel("Modelo")
    axes[1].set_ylabel("Participación de recomendaciones")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(figures_dir / "catalog_concentration.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_destination_embeddings(
    destinations: pd.DataFrame,
    item_features: np.ndarray,
    destination_ids: list[int],
    figures_dir: Path,
    perplexity: float | None = None,
    min_perplexity: int = 5,
    max_perplexity: int = 30,
    seed: int = 42,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    n_components = min(2, item_features.shape[1])
    if perplexity is None:
        perplexity = min(max_perplexity, max(min_perplexity, len(destination_ids) // 10))
    perplexity = min(float(perplexity), max(1.0, len(destination_ids) - 1.0))
    coordinates = TSNE(
        n_components=n_components,
        perplexity=perplexity,
        init="random",
        learning_rate="auto",
        random_state=seed,
    ).fit_transform(item_features)
    frame = destinations.set_index("DestinationID").loc[destination_ids]
    fig, ax = plt.subplots(figsize=(8, 6))
    for destination_type in sorted(frame["Type"].unique()):
        indices = np.flatnonzero(frame["Type"].to_numpy() == destination_type)
        ax.scatter(coordinates[indices, 0], coordinates[indices, 1], s=12, alpha=0.7, label=destination_type)
    ax.set_title("Proyección t-SNE de destinos según contenido")
    ax.set_xlabel("Dimensión t-SNE 1")
    ax.set_ylabel("Dimensión t-SNE 2")
    ax.legend(title="Tipo")
    fig.tight_layout()
    fig.savefig(figures_dir / "destination_tsne.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_popularity_frequency(
    recommendations: dict[str, dict[int, list[int]]],
    destination_popularity: pd.Series,
    figures_dir: Path,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(recommendations), figsize=(5 * len(recommendations), 4.5), squeeze=False)
    for column, (model_name, user_recommendations) in enumerate(recommendations.items()):
        frequencies = pd.Series(0, index=destination_popularity.index, dtype=int)
        for items in user_recommendations.values():
            for item in items:
                frequencies.loc[item] += 1
        ax = axes[0, column]
        ax.scatter(
            destination_popularity.reindex(frequencies.index),
            frequencies,
            s=14,
            alpha=0.55,
        )
        ax.set_title(f"Popularidad vs frecuencia — {model_name}")
        ax.set_xlabel("Popularidad histórica")
        ax.set_ylabel("Frecuencia en recomendaciones")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "popularity_frequency.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_neural_architecture(
    user_feature_dim: int,
    item_feature_dim: int,
    embedding_dim: int,
    hidden_dim: int,
    trainable_parameters: int,
    figures_dir: Path,
    hidden_layers: list[int] | None = None,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    hidden_layers = list(hidden_layers) if hidden_layers else [hidden_dim, hidden_dim // 2]
    labels = [
        f"User features\n{user_feature_dim}",
        f"User embedding\n{embedding_dim}",
        f"Item features\n{item_feature_dim}",
        f"Item embedding\n{embedding_dim}",
        f"Concatenate\n{embedding_dim * 4}",
        f"MLP hidden\n{hidden_dim}",
        f"MLP hidden\n{hidden_dim // 2}",
        "Logit\n1",
    ]
    fig, ax = plt.subplots(figsize=(12, 4))
    x = np.arange(len(labels))
    ax.bar(x, [1] * len(labels), color=["#8ecae6", "#219ebc", "#8ecae6", "#219ebc", "#ffb703", *["#fb8500"] * len(hidden_layers), "#d62828"])
    ax.set_xticks(x, labels)
    ax.set_yticks([])
    ax.set_title(f"Arquitectura Content-NCF — {trainable_parameters:,} parámetros entrenables")
    ax.set_xlabel("Transformaciones")
    for index in range(len(labels) - 1):
        ax.annotate(
            "",
            xy=(index + 0.45, 0.5),
            xytext=(index + 0.55, 0.5),
            arrowprops={"arrowstyle": "->"},
        )
    fig.tight_layout()
    fig.savefig(figures_dir / "neural_architecture.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
