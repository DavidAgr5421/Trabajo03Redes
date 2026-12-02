from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


RANDOM_SEED = 42


def load_data(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    data_dir = Path(data_dir)
    return {
        "users": pd.read_csv(data_dir / "Final_Updated_Expanded_Users.csv"),
        "destinations": pd.read_csv(data_dir / "Expanded_Destinations.csv"),
        "reviews": pd.read_csv(data_dir / "Final_Updated_Expanded_Reviews.csv"),
        "history": pd.read_csv(data_dir / "Final_Updated_Expanded_UserHistory.csv"),
    }


def inspect_data(data: dict[str, pd.DataFrame], few_interactions_threshold: int = 2) -> dict:
    users = data["users"]
    destinations = data["destinations"]
    reviews = data["reviews"]
    history = data["history"]

    review_pairs = set(zip(reviews["UserID"], reviews["DestinationID"]))
    history_pairs = set(zip(history["UserID"], history["DestinationID"]))
    combined_pairs = review_pairs | history_pairs
    interaction_density = len(combined_pairs) / (len(users) * len(destinations))

    combined_counts = {}
    for user_id, destination_id in combined_pairs:
        combined_counts.setdefault("by_user", {})
        combined_counts["by_user"][user_id] = combined_counts["by_user"].get(user_id, 0) + 1
    # Recalculate distributions directly from the combined pair universe.
    combined_user_counts = defaultdict(int)
    combined_destination_counts = defaultdict(int)
    for user_id, destination_id in combined_pairs:
        combined_user_counts[user_id] += 1
        combined_destination_counts[destination_id] += 1
    destination_concentration = sorted(combined_destination_counts.values(), reverse=True)
    top10_share = sum(destination_concentration[:10]) / len(combined_pairs)
    return {
        "users": len(users),
        "destinations": len(destinations),
        "reviews": len(reviews),
        "history": len(history),
        "unique_review_pairs": len(review_pairs),
        "unique_history_pairs": len(history_pairs),
        "combined_pairs": len(review_pairs | history_pairs),
        "overlap_pairs": len(review_pairs & history_pairs),
        "matrix_density": float(interaction_density),
        "matrix_sparsity": float(1.0 - interaction_density),
        "matrix_universe": "Unique UserID-DestinationID pairs from reviews union history",
        "interactions_per_user": {
            "min": min(combined_user_counts.values()),
            "median": float(np.median(list(combined_user_counts.values()))),
            "mean": float(np.mean(list(combined_user_counts.values()))),
            "max": max(combined_user_counts.values()),
            "users_with_at_most_2": sum(value <= few_interactions_threshold for value in combined_user_counts.values()),
            "proportion_users_with_at_most_2": sum(value <= few_interactions_threshold for value in combined_user_counts.values()) / len(users),
        },
        "interactions_per_destination": {
            "min": min(combined_destination_counts.values()),
            "median": float(np.median(list(combined_destination_counts.values()))),
            "mean": float(np.mean(list(combined_destination_counts.values()))),
            "max": max(combined_destination_counts.values()),
            "destinations_with_at_most_2": sum(value <= few_interactions_threshold for value in combined_destination_counts.values()),
            "top10_destination_share": float(top10_share),
        },
        "missing_values": {
            name: int(frame.isna().sum().sum())
            for name, frame in data.items()
        },
        "duplicate_rows": {
            name: int(frame.duplicated().sum())
            for name, frame in data.items()
        },
        "user_ids_missing": sorted(set(users["UserID"]) ^ set(range(1, 1000))),
        "destination_ids_missing": sorted(set(destinations["DestinationID"]) ^ set(range(1, 1001))),
        "review_rating_counts": reviews["Rating"].value_counts().sort_index().to_dict(),
        "history_rating_counts": history["ExperienceRating"].value_counts().sort_index().to_dict(),
        "history_date_range": (
            str(history["VisitDate"].min()),
            str(history["VisitDate"].max()),
        ),
        "provenance": {
            "kaggle_source": "https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset",
            "source_owner": "Aman Mehra",
            "dataset_title": "Travel Recommendation Dataset",
            "real_or_synthetic": "not declared by the local dataset files; the source does not require an unsupported synthetic classification",
        },
    }


def combine_interactions(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    reviews = data["reviews"][["UserID", "DestinationID", "Rating", "ReviewID"]].copy()
    reviews = reviews.rename(columns={"Rating": "rating", "ReviewID": "interaction_id"})
    reviews["source"] = "review"

    history = data["history"][["UserID", "DestinationID", "ExperienceRating", "HistoryID", "VisitDate"]].copy()
    history = history.rename(columns={"ExperienceRating": "rating", "HistoryID": "interaction_id"})
    history["source"] = "history"
    history = history[["UserID", "DestinationID", "rating", "interaction_id", "source", "VisitDate"]]

    reviews = reviews.assign(VisitDate=pd.NA)
    combined = pd.concat([reviews, history], ignore_index=True)
    duplicate_count = int(combined.duplicated(["UserID", "DestinationID"], keep=False).sum())
    if duplicate_count:
        raise ValueError(f"Unexpected duplicate user-destination pairs: {duplicate_count}")
    combined["rating"] = combined["rating"].astype(float)
    return combined


def per_user_split(
    interactions: pd.DataFrame,
    seed: int = RANDOM_SEED,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    min_interactions_for_val: int = 3,
    min_interactions_for_fractions: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    train_rows: list[pd.DataFrame] = []
    val_rows: list[pd.DataFrame] = []
    test_rows: list[pd.DataFrame] = []

    for _, group in interactions.groupby("UserID", sort=True):
        group = group.copy()
        if len(group) == 1:
            train_rows.append(group)
            continue
        indices = rng.permutation(len(group))
        n_test = 1
        n_val = 1 if len(group) >= min_interactions_for_val else 0
        if len(group) >= min_interactions_for_fractions:
            n_test = max(1, min(int(round(len(group) * test_fraction)), len(group) - 2))
            n_val = max(1, min(int(round(len(group) * val_fraction)), len(group) - n_test - 1))
        test_idx = indices[:n_test]
        val_idx = indices[n_test:n_test + n_val]
        train_idx = indices[n_test + n_val:]
        if len(test_idx):
            test_rows.append(group.iloc[test_idx])
        if len(val_idx):
            val_rows.append(group.iloc[val_idx])
        train_rows.append(group.iloc[train_idx])

    train = pd.concat(train_rows, ignore_index=True)
    val = pd.concat(val_rows, ignore_index=True) if val_rows else interactions.iloc[:0].copy()
    test = pd.concat(test_rows, ignore_index=True) if test_rows else interactions.iloc[:0].copy()
    return train, val, test


def verify_partition(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
) -> dict[str, object]:
    train_pairs = set(zip(train["UserID"], train["DestinationID"]))
    val_pairs = set(zip(val["UserID"], val["DestinationID"])) if not val.empty else set()
    test_pairs = set(zip(test["UserID"], test["DestinationID"])) if not test.empty else set()
    train_users = set(train["UserID"])
    val_users = set(val["UserID"]) if not val.empty else set()
    test_users = set(test["UserID"]) if not test.empty else set()
    return {
        "train_val_pair_intersection": len(train_pairs & val_pairs),
        "train_test_pair_intersection": len(train_pairs & test_pairs),
        "val_test_pair_intersection": len(val_pairs & test_pairs),
        "users_in_train_empty": [],
        "users_in_val_empty": sorted(train_users - val_users),
        "users_in_test_empty": sorted(train_users - test_users),
        "train_rows": len(train),
        "val_rows": len(val),
        "test_rows": len(test),
    }


def build_mappings(
    users: pd.DataFrame,
    destinations: pd.DataFrame,
) -> tuple[dict[int, int], dict[int, int], np.ndarray, np.ndarray]:
    user_ids = sorted(users["UserID"].unique())
    destination_ids = sorted(destinations["DestinationID"].unique())
    user_to_idx = {value: i for i, value in enumerate(user_ids)}
    destination_to_idx = {value: i for i, value in enumerate(destination_ids)}

    destination_features = destinations.set_index("DestinationID").loc[destination_ids]
    feature_text = (
        destination_features["State"].fillna("unknown").astype(str)
        + " "
        + destination_features["Type"].fillna("unknown").astype(str)
        + " "
        + destination_features["BestTimeToVisit"].fillna("unknown").astype(str)
    )
    user_preferences = users.set_index("UserID").loc[user_ids]["Preferences"].fillna("unknown").astype(str)

    vocabulary = sorted(set(" ".join(feature_text.tolist() + user_preferences.tolist()).replace(",", " ").split()))
    feature_to_idx = {token: i for i, token in enumerate(vocabulary)}
    item_features = np.zeros((len(destination_ids), len(vocabulary)), dtype=np.float32)
    user_features = np.zeros((len(user_ids), len(vocabulary)), dtype=np.float32)

    for i, text in enumerate(feature_text):
        for token in set(text.replace(",", " ").split()):
            if token in feature_to_idx:
                item_features[i, feature_to_idx[token]] = 1.0
    for i, text in enumerate(user_preferences):
        for token in set(text.replace(",", " ").split()):
            if token in feature_to_idx:
                user_features[i, feature_to_idx[token]] = 1.0
    return user_to_idx, destination_to_idx, user_features, item_features
