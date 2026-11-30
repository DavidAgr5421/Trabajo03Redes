"""Utilidades comunes para el Módulo 2 (Conducción Distractiva - Parte B)."""
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

RAIZ_MOD = Path(__file__).resolve().parents[1]
RAIZ_REPO = RAIZ_MOD.parent


def leer_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def guardar_yaml(data, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def guardar_json(data, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def fijar_semilla(semilla: int):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)


def obtener_dispositivo(pref="auto"):
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda" or (pref == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")


def cargar_configs(raiz=RAIZ_MOD):
    raiz = Path(raiz)
    datos = leer_yaml(raiz / "config" / "datos.yaml")
    modelos = leer_yaml(raiz / "config" / "modelos.yaml")
    alertas = leer_yaml(raiz / "config" / "alertas.yaml")
    return datos, modelos, alertas


def normalizar_nombre_clase(nombre_carpeta: str) -> str:
    """Normaliza nombres de carpetas del dataset Afridi et al. a las 5 clases canónicas."""
    s = nombre_carpeta.strip().lower().replace("_", " ").replace("-", " ")
    if "safe" in s:
        return "Safe Driving"
    if "turn" in s:
        return "Turning"
    if "text" in s:
        return "Texting on Phone"
    if "talk" in s:
        return "Talking on the Phone"
    if "other" in s:
        return "Other"
    raise ValueError(f"Clase no reconocida: {nombre_carpeta}")
