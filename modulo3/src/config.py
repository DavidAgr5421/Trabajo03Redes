"""Carga, sobrescritura por línea de comandos y validación de la configuración.

Toda la configuración vive en ``configs/final.json``. Cualquier parámetro se
puede cambiar sin editar código con ``--set clave.con.puntos=valor`` (repetible).
Las claves que empiezan por ``_`` (``_documentacion``, ``_ayuda``) son
documentación y se ignoran al cargar.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = "configs/final.json"

REQUIRED_KEYS = {
    "seed",
    "k_values",
    "evaluation_k",
    "val_fraction",
    "test_fraction",
    "neural",
    "item_knn",
    "matrix_factorization",
    "seed_experiment",
    "paths",
}


# ----------------------------------------------------------------------------
# Rutas
# ----------------------------------------------------------------------------
def resolve_config_path(project_dir: str | Path, config_path: str | Path | None) -> Path:
    """Resuelve la ruta del JSON: absoluta, relativa al cwd o relativa al módulo.

    Así el mismo comando funciona desde la raíz del repositorio o desde ``modulo3/``.
    """
    project_dir = Path(project_dir).resolve()
    if config_path is None:
        return project_dir / DEFAULT_CONFIG
    path = Path(config_path)
    if path.is_absolute():
        return path
    for base in (Path.cwd(), project_dir, project_dir.parent):
        candidate = (base / path).resolve()
        if candidate.exists():
            return candidate
    return (project_dir / path).resolve()


# ----------------------------------------------------------------------------
# Claves "documentación" (empiezan por "_")
# ----------------------------------------------------------------------------
def strip_doc_keys(value: Any) -> Any:
    """Elimina recursivamente las claves que empiezan por ``_``."""
    if isinstance(value, dict):
        return {k: strip_doc_keys(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, list):
        return [strip_doc_keys(v) for v in value]
    return value


def leaf_keys(value: Any, prefix: str = "") -> list[str]:
    """Rutas con puntos de todos los parámetros (listas de escalares son hojas)."""
    keys: list[str] = []
    if isinstance(value, dict):
        for name, child in value.items():
            if str(name).startswith("_"):
                continue
            path = f"{prefix}.{name}" if prefix else str(name)
            if isinstance(child, dict):
                keys.extend(leaf_keys(child, path))
            else:
                keys.append(path)
    return keys


# ----------------------------------------------------------------------------
# Sobrescritura --set clave=valor
# ----------------------------------------------------------------------------
def parse_value(text: str) -> Any:
    """Interpreta el valor como JSON (``8``, ``0.001``, ``[5,10]``, ``null``); si falla, texto."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Lista laxa sin comillas internas (útil en PowerShell/cmd): [nature,beach] -> ["nature","beach"]
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        return [parse_value(item.strip()) for item in inner.split(",")] if inner else []
    return text


def _descend(node: Any, part: str) -> Any:
    if isinstance(node, dict):
        return node[part]
    if isinstance(node, list):
        return node[int(part)]
    raise KeyError(part)


def _compatible(old: Any, new: Any) -> bool:
    if old is None or new is None:
        return True
    if isinstance(old, bool):
        return isinstance(new, bool)
    if isinstance(old, (int, float)):
        return isinstance(new, (int, float)) and not isinstance(new, bool)
    if isinstance(old, str):
        return isinstance(new, str)
    if isinstance(old, list):
        return isinstance(new, list)
    if isinstance(old, dict):
        return isinstance(new, dict)
    return True


def apply_overrides(config: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Aplica ``clave=valor`` (clave con puntos) sobre una copia de la configuración.

    La clave debe existir (los índices de lista se escriben como número:
    ``hyperparameter_search.configurations.0.embedding_dim=32``). Si no existe se
    lanza ``ValueError`` con la lista de claves válidas.
    """
    result = copy.deepcopy(config)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Formato inválido '{item}': use --set clave=valor (p. ej. --set neural.dropout=0.3)")
        key, raw = item.split("=", 1)
        key = key.strip()
        value = parse_value(raw.strip())
        parts = key.split(".")
        try:
            parent = result
            for part in parts[:-1]:
                parent = _descend(parent, part)
            old = _descend(parent, parts[-1])
            if parts[-1].startswith("_"):
                raise KeyError(key)
        except (KeyError, IndexError, ValueError, TypeError):
            valid = "\n  ".join(leaf_keys(result))
            raise ValueError(f"Clave desconocida '{key}'. Claves válidas:\n  {valid}") from None
        if not _compatible(old, value):
            raise ValueError(
                f"Valor inválido para '{key}': se esperaba {type(old).__name__} "
                f"(valor actual {old!r}) y se recibió {value!r}"
            )
        if isinstance(parent, list):
            parent[int(parts[-1])] = value
        else:
            parent[parts[-1]] = value
    return result


# ----------------------------------------------------------------------------
# Validación de rangos
# ----------------------------------------------------------------------------
def validate_config(config: dict[str, Any]) -> None:
    errors: list[str] = []

    def need(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    k_values = config.get("k_values")
    need(isinstance(k_values, list) and bool(k_values) and all(isinstance(k, int) and k > 0 for k in k_values),
         "k_values debe ser una lista de enteros positivos, p. ej. [5,10,20]")
    need(isinstance(config.get("evaluation_k"), int) and config["evaluation_k"] > 0, "evaluation_k debe ser un entero positivo")
    val_f, test_f = config.get("val_fraction"), config.get("test_fraction")
    need(isinstance(val_f, (int, float)) and 0 < val_f < 1, "val_fraction debe estar en (0, 1)")
    need(isinstance(test_f, (int, float)) and 0 < test_f < 1, "test_fraction debe estar en (0, 1)")
    if isinstance(val_f, (int, float)) and isinstance(test_f, (int, float)):
        need(val_f + test_f < 1, "val_fraction + test_fraction debe ser menor que 1")
    need(config.get("positive_rating_threshold", 4.0) > 0, "positive_rating_threshold debe ser positivo")
    n = config.get("neural", {})
    for key in ("embedding_dim", "hidden_dim", "epochs", "batch_size", "patience"):
        need(isinstance(n.get(key), int) and n[key] >= 1, f"neural.{key} debe ser un entero >= 1")
    need(isinstance(n.get("negatives"), int) and n["negatives"] >= 0, "neural.negatives debe ser un entero >= 0")
    need(isinstance(n.get("learning_rate"), (int, float)) and n["learning_rate"] > 0, "neural.learning_rate debe ser > 0")
    need(isinstance(n.get("weight_decay"), (int, float)) and n["weight_decay"] >= 0, "neural.weight_decay debe ser >= 0")
    need(isinstance(n.get("dropout"), (int, float)) and 0 <= n["dropout"] < 1, "neural.dropout debe estar en [0, 1)")
    layers = n.get("hidden_layers")
    need(layers is None or (isinstance(layers, list) and bool(layers) and all(isinstance(u, int) and u >= 1 for u in layers)),
         "neural.hidden_layers debe ser null o una lista de enteros >= 1, p. ej. [16,8]")
    need(n.get("activation", "relu") in ACTIVATIONS, f"neural.activation debe ser uno de {ACTIVATIONS}")
    need(n.get("optimizer", "adam") in OPTIMIZERS, f"neural.optimizer debe ser uno de {OPTIMIZERS}")
    need(n.get("loss", "bce_with_logits") in LOSSES, f"neural.loss debe ser uno de {LOSSES}")
    need(n.get("device", "auto") in DEVICES, f"neural.device debe ser uno de {DEVICES}")
    need(config.get("item_knn", {}).get("k", 1) >= 1, "item_knn.k debe ser >= 1")
    need(config.get("matrix_factorization", {}).get("factors", 1) >= 1, "matrix_factorization.factors debe ser >= 1")
    need(config.get("seed_experiment", {}).get("count", 1) >= 1, "seed_experiment.count debe ser >= 1")
    split = config.get("split", {})
    need(split.get("strategy", "random_per_user") == "random_per_user", "split.strategy solo admite 'random_per_user'")
    need(config.get("item_knn", {}).get("similarity", "cosine") == "cosine", "item_knn.similarity solo admite 'cosine'")
    if errors:
        raise ValueError("Configuración inválida:\n  - " + "\n  - ".join(errors))


ACTIVATIONS = ["relu", "leaky_relu", "tanh", "gelu"]
OPTIMIZERS = ["adam", "adamw", "sgd"]
LOSSES = ["bce_with_logits", "mse"]
DEVICES = ["auto", "cpu", "cuda"]


# ----------------------------------------------------------------------------
# API pública
# ----------------------------------------------------------------------------
def load_project_config(
    project_dir: str | Path,
    config_path: str | Path | None = None,
    overrides: list[str] | None = None,
) -> dict[str, Any]:
    project_dir = Path(project_dir).resolve()
    path = resolve_config_path(project_dir, config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuración no encontrada: {path}")

    config = strip_doc_keys(json.loads(path.read_text(encoding="utf-8")))
    missing = sorted(REQUIRED_KEYS - config.keys())
    if missing:
        raise ValueError(f"Claves faltantes en configuración: {', '.join(missing)}")
    config = apply_overrides(config, overrides)
    validate_config(config)
    return config


def add_config_arguments(parser: argparse.ArgumentParser) -> None:
    """Agrega ``--config`` y ``--set`` (repetible) a un parser."""
    parser.add_argument("--config", default=DEFAULT_CONFIG,
                        help="archivo JSON de configuración (por defecto configs/final.json)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="CLAVE=VALOR",
                        help="sobrescribe un parámetro, p. ej. --set neural.embedding_dim=16 (repetible; "
                             "el valor se interpreta como JSON y, si falla, como texto)")


def config_from_args(project_dir: str | Path, args: argparse.Namespace) -> dict[str, Any]:
    """Carga la configuración aplicando ``--config`` y ``--set``; sale con mensaje claro si hay error."""
    try:
        return load_project_config(project_dir, args.config, args.overrides)
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(f"Error de configuración: {error}") from None


def overrides_to_argv(overrides: list[str] | None) -> list[str]:
    """Convierte ['a=1','b=2'] en ['--set','a=1','--set','b=2'] para reenviar a subprocesos."""
    argv: list[str] = []
    for item in overrides or []:
        argv.extend(["--set", item])
    return argv


def neural_kwargs(config: dict[str, Any], neural: dict[str, Any] | None = None) -> dict[str, Any]:
    """Argumentos de ``ContentNCFModel`` derivados de la configuración.

    ``neural`` permite pasar una sección ya mezclada (p. ej. una configuración
    de la búsqueda de hiperparámetros sobre la base ``config['neural']``).
    """
    n = neural if neural is not None else config["neural"]
    return {
        "embedding_dim": int(n["embedding_dim"]),
        "hidden_dim": int(n["hidden_dim"]),
        "learning_rate": float(n["learning_rate"]),
        "epochs": int(n["epochs"]),
        "negatives": int(n["negatives"]),
        "patience": int(n["patience"]),
        "batch_size": int(n["batch_size"]),
        "weight_decay": float(n["weight_decay"]),
        "dropout": float(n["dropout"]),
        "hidden_layers": n.get("hidden_layers"),
        "activation": str(n.get("activation", "relu")),
        "optimizer": str(n.get("optimizer", "adam")),
        "loss": str(n.get("loss", "bce_with_logits")),
        "min_delta": float(n.get("min_delta", 1e-5)),
        "device": str(n.get("device", "auto")),
        "positive_threshold": float(config.get("positive_rating_threshold", 4.0)),
    }


def split_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    """Argumentos de ``per_user_split`` derivados de la configuración."""
    split = config.get("split", {})
    return {
        "val_fraction": float(config["val_fraction"]),
        "test_fraction": float(config["test_fraction"]),
        "min_interactions_for_val": int(split.get("min_interactions_for_val", 3)),
        "min_interactions_for_fractions": int(split.get("min_interactions_for_fractions", 4)),
    }


def evaluation_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    """Argumentos de ``precision_recall_ndcg`` (umbral positivo y umbral de pocas interacciones)."""
    return {
        "positive_threshold": float(config.get("positive_rating_threshold", 4.0)),
        "cold_threshold": int(config.get("evaluation", {}).get("few_interactions_threshold", 2)),
    }
