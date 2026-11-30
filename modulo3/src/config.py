from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_project_config(project_dir: str | Path, config_path: str | Path | None = None) -> dict[str, Any]:
    project_dir = Path(project_dir).resolve()
    if config_path is None:
        path = project_dir / "configs" / "final.json"
    else:
        path = Path(config_path)
        if not path.is_absolute():
            path = project_dir / path

    if not path.exists():
        raise FileNotFoundError(f"Configuración no encontrada: {path}")

    config = json.loads(path.read_text(encoding="utf-8"))
    required = {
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
    missing = sorted(required - config.keys())
    if missing:
        raise ValueError(f"Claves faltantes en configuración: {', '.join(missing)}")
    return config
