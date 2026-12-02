from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


def make_activation(name: str) -> nn.Module:
    activations = {
        "relu": nn.ReLU,
        "leaky_relu": nn.LeakyReLU,
        "tanh": nn.Tanh,
        "gelu": nn.GELU,
    }
    if name not in activations:
        raise ValueError(f"Activación desconocida '{name}'. Opciones: {sorted(activations)}")
    return activations[name]()


class SigmoidMSELoss(nn.Module):
    """Error cuadrático medio entre sigmoide(logit) y la etiqueta 0/1."""

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return nn.functional.mse_loss(torch.sigmoid(logits), target)


def make_loss(name: str) -> nn.Module:
    if name == "bce_with_logits":
        return nn.BCEWithLogitsLoss()
    if name == "mse":
        return SigmoidMSELoss()
    raise ValueError(f"Pérdida desconocida '{name}'. Opciones: ['bce_with_logits', 'mse']")


def make_optimizer(name: str, parameters, learning_rate: float, weight_decay: float):
    if name == "adam":
        return torch.optim.Adam(parameters, lr=learning_rate, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(parameters, lr=learning_rate, weight_decay=weight_decay, momentum=0.9)
    raise ValueError(f"Optimizador desconocido '{name}'. Opciones: ['adam', 'adamw', 'sgd']")


def build_negative_examples(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    user_ids: list[int],
    destination_ids: list[int],
    user_to_idx: dict[int, int],
    destination_to_idx: dict[int, int],
    negative_count: int,
    seed: int,
    positive_threshold: float = 4.0,
) -> list[tuple[int, int, float]]:
    observed_pairs = set(
        zip(train["UserID"], train["DestinationID"])
    )
    if not val.empty:
        observed_pairs.update(zip(val["UserID"], val["DestinationID"]))
    if not test.empty:
        observed_pairs.update(zip(test["UserID"], test["DestinationID"]))

    rng = np.random.default_rng(seed)
    examples: list[tuple[int, int, float]] = []
    for row in train.itertuples(index=False):
        label = 1.0 if float(row.rating) >= positive_threshold else 0.0
        examples.append((
            user_to_idx[row.UserID],
            destination_to_idx[row.DestinationID],
            label,
        ))

    for user_id in user_ids:
        eligible = [
            item for item in destination_ids
            if (int(user_id), int(item)) not in observed_pairs
        ]
        if eligible:
            selected = rng.choice(
                eligible,
                size=min(negative_count, len(eligible)),
                replace=False,
            )
            examples.extend(
                (user_to_idx[user_id], destination_to_idx[int(item)], 0.0)
                for item in selected
            )
    return examples


class ContentNCF(nn.Module):
    def __init__(
        self,
        num_users: int,
        num_items: int,
        user_feature_dim: int,
        item_feature_dim: int,
        embedding_dim: int = 16,
        hidden_dim: int = 32,
        dropout: float = 0.2,
        hidden_layers: list[int] | None = None,
        activation: str = "relu",
    ):
        super().__init__()
        units = list(hidden_layers) if hidden_layers else [hidden_dim, hidden_dim // 2]
        self.activation = make_activation(activation)
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.user_content = nn.Linear(user_feature_dim, embedding_dim)
        self.item_content = nn.Linear(item_feature_dim, embedding_dim)
        layers: list[nn.Module] = [
            nn.Linear(embedding_dim * 4, units[0]),
            make_activation(activation),
            nn.Dropout(dropout),
        ]
        for previous, current in zip(units[:-1], units[1:]):
            layers.extend([nn.Linear(previous, current), make_activation(activation)])
        layers.append(nn.Linear(units[-1], 1))
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        user_index: torch.Tensor,
        item_index: torch.Tensor,
        user_features: torch.Tensor,
        item_features: torch.Tensor,
    ) -> torch.Tensor:
        ue = self.user_embedding(user_index)
        uc = self.activation(self.user_content(user_features[user_index]))
        ie = self.item_embedding(item_index)
        ic = self.activation(self.item_content(item_features[item_index]))
        features = torch.cat([ue, uc, ie, ic], dim=1)
        return self.mlp(features).squeeze(-1)


class ContentNCFModel:
    def __init__(
        self,
        embedding_dim: int = 16,
        hidden_dim: int = 32,
        learning_rate: float = 0.001,
        epochs: int = 30,
        negatives: int = 4,
        seed: int = 42,
        patience: int = 4,
        weight_decay: float = 1e-5,
        batch_size: int = 512,
        dropout: float = 0.2,
        hidden_layers: list[int] | None = None,
        activation: str = "relu",
        optimizer: str = "adam",
        loss: str = "bce_with_logits",
        min_delta: float = 1e-5,
        device: str = "auto",
        positive_threshold: float = 4.0,
    ):
        self.hidden_layers = list(hidden_layers) if hidden_layers else None
        self.activation = activation
        self.optimizer_name = optimizer
        self.loss_name = loss
        self.min_delta = min_delta
        self.device_name = device
        self.positive_threshold = positive_threshold
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.negatives = negatives
        self.seed = seed
        self.patience = patience
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.dropout = dropout
        self.history: list[dict[str, float]] = []
        self.best_epoch: int | None = None
        self.stopped_epoch: int | None = None
        self.restored_best_state: bool = False

    def fit(
        self,
        train: pd.DataFrame,
        val: pd.DataFrame,
        test: pd.DataFrame,
        user_ids: list[int],
        destination_ids: list[int],
        user_to_idx: dict[int, int],
        destination_to_idx: dict[int, int],
        user_features: np.ndarray,
        item_features: np.ndarray,
    ) -> "ContentNCFModel":
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        self.user_ids = user_ids
        self.destination_ids = destination_ids
        self.user_to_idx = user_to_idx
        self.destination_to_idx = destination_to_idx

        if self.device_name == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(self.device_name)
        self.device = device
        self.user_feature_tensor = torch.tensor(user_features, dtype=torch.float32, device=device)
        self.item_feature_tensor = torch.tensor(item_features, dtype=torch.float32, device=device)
        self.model = ContentNCF(
            len(user_ids),
            len(destination_ids),
            user_features.shape[1],
            item_features.shape[1],
            self.embedding_dim,
            self.hidden_dim,
            self.dropout,
            self.hidden_layers,
            self.activation,
        ).to(device)
        optimizer = make_optimizer(
            self.optimizer_name,
            self.model.parameters(),
            self.learning_rate,
            self.weight_decay,
        )
        loss_fn = make_loss(self.loss_name)

        test = test if test is not None else train.iloc[:0].copy()
        base_examples = build_negative_examples(
            train=train,
            val=val,
            test=test,
            user_ids=user_ids,
            destination_ids=destination_ids,
            user_to_idx=user_to_idx,
            destination_to_idx=destination_to_idx,
            negative_count=self.negatives,
            seed=self.seed,
            positive_threshold=self.positive_threshold,
        )

        user_tensor = torch.tensor([x[0] for x in base_examples], dtype=torch.long, device=device)
        item_tensor = torch.tensor([x[1] for x in base_examples], dtype=torch.long, device=device)
        target_tensor = torch.tensor([x[2] for x in base_examples], dtype=torch.float32, device=device)

        best_loss = float("inf")
        best_state = copy.deepcopy(self.model.state_dict())
        best_epoch = 0
        epochs_without_improvement = 0
        for epoch in range(self.epochs):
            self.model.train()
            permutation = torch.randperm(len(base_examples), device=device)
            epoch_loss = 0.0
            batch_size = self.batch_size
            for start in range(0, len(permutation), batch_size):
                batch = permutation[start:start + batch_size]
                optimizer.zero_grad()
                logits = self.model(
                    user_tensor[batch],
                    item_tensor[batch],
                    self.user_feature_tensor,
                    self.item_feature_tensor,
                )
                loss = loss_fn(logits, target_tensor[batch])
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(batch)

            val_loss = self._validation_loss(val, loss_fn)
            epoch_loss /= len(base_examples)
            self.history.append({"epoch": float(epoch + 1), "train_loss": epoch_loss, "val_loss": val_loss})
            if val_loss < best_loss - self.min_delta:
                best_loss = val_loss
                best_state = copy.deepcopy(self.model.state_dict())
                best_epoch = epoch + 1
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.patience:
                    self.stopped_epoch = epoch + 1
                    break
        self.model.load_state_dict(best_state)
        self.model.eval()
        self.best_epoch = best_epoch
        self.restored_best_state = True
        if self.stopped_epoch is None:
            self.stopped_epoch = len(self.history)
        return self

    def _validation_loss(self, val: pd.DataFrame, loss_fn: nn.Module) -> float:
        if val.empty:
            return 0.0
        positive_pairs = set(zip(val["UserID"], val["DestinationID"]))
        examples: list[tuple[int, int, float]] = []
        for row in val.itertuples(index=False):
            examples.append((
                self.user_to_idx[row.UserID],
                self.destination_to_idx[row.DestinationID],
                1.0 if row.rating >= self.positive_threshold else 0.0,
            ))
        if not examples:
            return 0.0
        u = torch.tensor([x[0] for x in examples], dtype=torch.long, device=self.device)
        i = torch.tensor([x[1] for x in examples], dtype=torch.long, device=self.device)
        y = torch.tensor([x[2] for x in examples], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            logits = self.model(u, i, self.user_feature_tensor, self.item_feature_tensor)
            loss = loss_fn(logits, y)
        return float(loss.item())

    def count_trainable_parameters(self) -> int:
        if not hasattr(self, "model"):
            return 0
        return sum(parameter.numel() for parameter in self.model.parameters() if parameter.requires_grad)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "config": {
                    "embedding_dim": self.embedding_dim,
                    "hidden_dim": self.hidden_dim,
                    "learning_rate": self.learning_rate,
                    "epochs": self.epochs,
                    "negatives": self.negatives,
                    "seed": self.seed,
                    "patience": self.patience,
                    "weight_decay": self.weight_decay,
                    "batch_size": self.batch_size,
                    "dropout": self.dropout,
                    "hidden_layers": self.hidden_layers,
                    "activation": self.activation,
                    "optimizer": self.optimizer_name,
                    "loss": self.loss_name,
                    "min_delta": self.min_delta,
                    "positive_threshold": self.positive_threshold,
                },
                "user_ids": self.user_ids,
                "destination_ids": self.destination_ids,
                "user_to_idx": self.user_to_idx,
                "destination_to_idx": self.destination_to_idx,
                "user_features": self.user_feature_tensor.detach().cpu().numpy(),
                "item_features": self.item_feature_tensor.detach().cpu().numpy(),
                "history": self.history,
                "best_epoch": self.best_epoch,
                "stopped_epoch": self.stopped_epoch,
                "restored_best_state": self.restored_best_state,
                "trainable_parameters": self.count_trainable_parameters(),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, map_location: str = "cpu") -> "ContentNCFModel":
        path = Path(path)
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
        config = checkpoint["config"]
        instance = cls(
            embedding_dim=config["embedding_dim"],
            hidden_dim=config["hidden_dim"],
            learning_rate=config["learning_rate"],
            epochs=config["epochs"],
            negatives=config["negatives"],
            seed=config["seed"],
            patience=config["patience"],
            weight_decay=config["weight_decay"],
            batch_size=config.get("batch_size", 512),
            dropout=config.get("dropout", 0.2),
            hidden_layers=config.get("hidden_layers"),
            activation=config.get("activation", "relu"),
            optimizer=config.get("optimizer", "adam"),
            loss=config.get("loss", "bce_with_logits"),
            min_delta=config.get("min_delta", 1e-5),
            positive_threshold=config.get("positive_threshold", 4.0),
        )
        instance.user_ids = checkpoint["user_ids"]
        instance.destination_ids = checkpoint["destination_ids"]
        instance.user_to_idx = checkpoint["user_to_idx"]
        instance.destination_to_idx = checkpoint["destination_to_idx"]
        instance.history = checkpoint["history"]
        instance.best_epoch = checkpoint["best_epoch"]
        instance.stopped_epoch = checkpoint["stopped_epoch"]
        instance.restored_best_state = checkpoint["restored_best_state"]
        instance.device = torch.device(map_location)
        instance.user_feature_tensor = torch.tensor(checkpoint["user_features"], dtype=torch.float32, device=instance.device)
        instance.item_feature_tensor = torch.tensor(checkpoint["item_features"], dtype=torch.float32, device=instance.device)
        instance.model = ContentNCF(
            len(instance.user_ids),
            len(instance.destination_ids),
            instance.user_feature_tensor.shape[1],
            instance.item_feature_tensor.shape[1],
            instance.embedding_dim,
            instance.hidden_dim,
            instance.dropout,
            instance.hidden_layers,
            instance.activation,
        ).to(instance.device)
        instance.model.load_state_dict(checkpoint["model_state_dict"])
        instance.model.eval()
        return instance

    def destination_embedding_matrix(self) -> np.ndarray:
        with torch.no_grad():
            learned = self.model.item_embedding.weight.detach().cpu().numpy()
            content = self.model.activation(
                self.model.item_content(self.item_feature_tensor)
            ).detach().cpu().numpy()
        return np.concatenate([learned, content], axis=1)

    def score(self, user_id: int, destination_ids: list[int]) -> np.ndarray:
        if user_id not in self.user_to_idx:
            return np.zeros(len(destination_ids), dtype=float)
        valid_items = [(item, self.destination_to_idx[item]) for item in destination_ids if item in self.destination_to_idx]
        if not valid_items:
            return np.zeros(len(destination_ids), dtype=float)
        u = torch.full((len(valid_items),), self.user_to_idx[user_id], dtype=torch.long, device=self.device)
        i = torch.tensor([item_idx for _, item_idx in valid_items], dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits = self.model(u, i, self.user_feature_tensor, self.item_feature_tensor)
            values = torch.sigmoid(logits).detach().cpu().numpy()
        output = np.zeros(len(destination_ids), dtype=float)
        for pos, (item, _) in enumerate(valid_items):
            output[destination_ids.index(item)] = values[pos]
        return output
