from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds


class PopularityModel:
    def fit(
        self,
        train: pd.DataFrame,
        destination_ids: list[int],
        count_weight: float = 0.7,
        rating_weight: float = 0.3,
    ) -> "PopularityModel":
        counts = train.groupby("DestinationID").size().reindex(destination_ids, fill_value=0)
        ratings = train.groupby("DestinationID")["rating"].mean().reindex(destination_ids)
        ratings = ratings.fillna(0.0)
        self.destination_ids = destination_ids
        self.scores = pd.Series(
            counts.values * count_weight + ratings.values * rating_weight,
            index=destination_ids,
        )
        return self

    def score(self, _user_id: int, destination_ids: list[int]) -> np.ndarray:
        return self.scores.reindex(destination_ids).fillna(0.0).to_numpy(dtype=float)


class ItemKNNModel:
    def __init__(self, k: int = 30, shrinkage: float = 10.0):
        self.k = k
        self.shrinkage = shrinkage

    def fit(
        self,
        train: pd.DataFrame,
        user_ids: list[int],
        destination_ids: list[int],
    ) -> "ItemKNNModel":
        self.user_ids = user_ids
        self.destination_ids = destination_ids
        umap = {value: i for i, value in enumerate(user_ids)}
        imap = {value: i for i, value in enumerate(destination_ids)}
        rows = [umap[user] for user in train["UserID"]]
        cols = [imap[item] for item in train["DestinationID"]]
        matrix = csr_matrix(
            (train["rating"].to_numpy(dtype=float), (rows, cols)),
            shape=(len(user_ids), len(destination_ids)),
        )
        co_counts_dense = matrix.T.dot(matrix).toarray()
        co_counts_dense = np.where(np.eye(len(destination_ids), dtype=bool), 0.0, co_counts_dense)
        norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=0)).ravel())
        cosine = np.zeros_like(co_counts_dense, dtype=float)
        common = co_counts_dense
        denominator = np.outer(norms, norms)
        np.divide(common, denominator, out=cosine, where=denominator > 0)
        cosine = np.nan_to_num(cosine)
        self.matrix = matrix
        self.similarity = cosine
        self.imap = imap
        return self

    def score(self, user_id: int, destination_ids: list[int]) -> np.ndarray:
        umap_index = getattr(self, "_umap", None)
        if umap_index is None:
            umap_index = {value: i for i, value in enumerate(self.user_ids)}
            self._umap = umap_index
        if user_id not in umap_index:
            return np.zeros(len(destination_ids), dtype=float)
        user_vector = self.matrix.getrow(umap_index[user_id]).toarray().ravel()
        predictions = np.zeros(len(destination_ids), dtype=float)
        for j, destination_id in enumerate(destination_ids):
            item_index = self.imap[destination_id]
            neighbor_indices = np.where(user_vector != 0)[0]
            if len(neighbor_indices):
                sims = self.similarity[item_index, neighbor_indices]
                top = np.argsort(-np.abs(sims))[:self.k]
                neighbor_indices = neighbor_indices[top]
                sims = self.similarity[item_index, neighbor_indices]
                weights = np.abs(sims)
                denominator = weights.sum()
                if denominator > 0:
                    predictions[j] = np.dot(weights, user_vector[neighbor_indices]) / denominator
        return predictions


class MatrixFactorizationModel:
    def __init__(self, factors: int = 20):
        self.factors = factors

    def fit(
        self,
        train: pd.DataFrame,
        user_ids: list[int],
        destination_ids: list[int],
    ) -> "MatrixFactorizationModel":
        self.user_ids = user_ids
        self.destination_ids = destination_ids
        umap = {value: i for i, value in enumerate(user_ids)}
        imap = {value: i for i, value in enumerate(destination_ids)}
        rows = [umap[user] for user in train["UserID"]]
        cols = [imap[item] for item in train["DestinationID"]]
        matrix = csr_matrix(
            (train["rating"].to_numpy(dtype=float), (rows, cols)),
            shape=(len(user_ids), len(destination_ids)),
        )
        dense = matrix.toarray().astype(float)
        mask = dense != 0
        row_means = np.divide(dense.sum(axis=1), mask.sum(axis=1), out=np.zeros(len(user_ids)), where=mask.sum(axis=1) > 0)
        centered = np.where(mask, dense - row_means[:, None], 0.0)
        k = min(self.factors, len(user_ids) - 1, len(destination_ids) - 1)
        k = max(1, k)
        u, sigma, vt = svds(centered, k=k)
        self.predictions = row_means[:, None] + (u * sigma) @ vt
        self.umap = umap
        self.imap = imap
        return self

    def score(self, user_id: int, destination_ids: list[int]) -> np.ndarray:
        if user_id not in self.umap:
            return np.zeros(len(destination_ids), dtype=float)
        user_index = self.umap[user_id]
        return np.asarray([self.predictions[user_index, self.imap[item]] for item in destination_ids])


def profile_recommendation(
    user_row: pd.Series,
    destinations: pd.DataFrame,
    candidates: list[int],
    eval_k: int,
    profile_config: dict,
) -> list[tuple[int, float]]:
    """Arranque en frío: popularidad + bonus por coincidencia con las preferencias declaradas.

    Parámetros (configs/final.json -> profile_recommendation): type_or_state_bonus,
    large_group_bonus, large_group_min_size, large_group_types.
    """
    preferences = str(user_row["Preferences"]).lower()
    adults = float(user_row["NumberOfAdults"])
    children = float(user_row["NumberOfChildren"])
    group_types = {str(t).lower() for t in profile_config.get("large_group_types", ["nature", "adventure"])}
    indexed = destinations if destinations.index.name == "DestinationID" else destinations.set_index("DestinationID")
    scores = []
    for item in candidates:
        row = indexed.loc[item]
        score = float(row["Popularity"])
        destination_type = str(row["Type"]).lower()
        state = str(row["State"]).lower()
        if destination_type in preferences or state in preferences:
            score += float(profile_config["type_or_state_bonus"])
        if adults + children >= int(profile_config["large_group_min_size"]) and destination_type in group_types:
            score += float(profile_config["large_group_bonus"])
        scores.append((item, score))
    return sorted(scores, key=lambda x: (-x[1], x[0]))[:eval_k]
