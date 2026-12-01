"""Capa de servicio del Módulo 3: recomendación de destinos turísticos.

Usa el modelo Content-NCF ya entrenado (`modulo3/results/models/content_ncf.pt`) y
los CSV de `modulo3/data/`. No reentrena nada.

Decisiones (fuentes en el repositorio):
  - Usuarios existentes: se puntúan los 1000 destinos con `ContentNCFModel.score`
    (probabilidad de calificación >= 4) y se excluyen todos los destinos que el usuario ya
    calificó (reseñas + historial, `data_processing.combine_interactions`).
  - Perfil nuevo (arranque en frío): el Content-NCF aprende un embedding por ID de usuario,
    que un usuario nuevo no tiene, y sus variables de contenido de usuario son solo las
    preferencias declaradas. La simulación de arranque en frío de `run_pipeline.py`
    (`results/metrics/cold_start_comparison.json`) compara Popularidad y Perfil-Popularidad
    (hit-rate@10 = 0,0087 en ambas; el modelo neuronal no se evaluó en frío). Se usa
    Perfil-Popularidad, la estrategia diseñada para ese caso: puntaje = popularidad del
    destino + bono (`type_or_state_bonus` = 2,0) si su tipo o estado coincide con las
    preferencias + bono de grupo grande (0,5 si adultos + niños >= 4 y destino de naturaleza
    o aventura). Réplica exacta de `run_pipeline.profile_recommendation` y de
    `configs/final.json -> profile_recommendation`.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ_APP = Path(__file__).resolve().parent
RAIZ_M3 = RAIZ_APP.parent / "modulo3"

# Tipos de destino / preferencias: etiqueta en español -> token del dataset.
_TIPOS_ES = {
    "Playas": "Beaches",
    "Histórico": "Historical",
    "Naturaleza": "Nature",
    "Aventura": "Adventure",
    "Ciudad": "City",
}
_TIPO_DEST_ES = {"Beach": "Playa", "Historical": "Histórico", "Nature": "Naturaleza",
                 "Adventure": "Aventura", "City": "Ciudad"}

_cache: dict = {}


def _importar(nombre: str):
    """Importa modulo3/src/<nombre>.py sin chocar con otros paquetes `src`."""
    ruta = RAIZ_M3 / "src" / f"{nombre}.py"
    spec = importlib.util.spec_from_file_location(f"m3_{nombre}", ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cargar() -> dict:
    """Carga (una sola vez) datos, modelo Content-NCF y mapeos.

    Devuelve dict con: usuarios, destinos, interacciones, modelo, config_perfil,
    vistos (user_id -> set de destinos), vocabulario.
    """
    if "datos" in _cache:
        return _cache["datos"]
    dp = _importar("data_processing")
    nm = _importar("neural_models")
    datos = dp.load_data(RAIZ_M3 / "data")
    inter = dp.combine_interactions(datos)
    modelo = nm.ContentNCFModel.load(RAIZ_M3 / "results" / "models" / "content_ncf.pt",
                                     map_location="cpu")
    cfg = json.loads((RAIZ_M3 / "configs" / "final.json").read_text(encoding="utf-8"))
    vistos = inter.groupby("UserID")["DestinationID"].agg(set).to_dict()
    destinos = datos["destinos" if "destinos" in datos else "destinations"].copy()
    _cache["datos"] = {
        "usuarios": datos["users"],
        "destinos": destinos,
        "interacciones": inter,
        "modelo": modelo,
        "config_perfil": cfg["profile_recommendation"],
        "vistos": vistos,
    }
    return _cache["datos"]


def usuarios() -> pd.DataFrame:
    """Usuarios existentes con resumen de perfil (sin correo)."""
    d = cargar()
    u = d["usuarios"]
    n = d["interacciones"].groupby("UserID").size()
    out = pd.DataFrame({
        "UserID": u["UserID"],
        "Nombre": u["Name"],
        "Preferencias": u["Preferences"],
        "Género": u["Gender"].map({"Male": "Masculino", "Female": "Femenino"}).fillna(u["Gender"]),
        "Adultos": u["NumberOfAdults"],
        "Niños": u["NumberOfChildren"],
        "Interacciones": u["UserID"].map(n).fillna(0).astype(int),
    })
    return out.reset_index(drop=True)


def _formato_destinos(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "DestinoID": df["DestinationID"].to_numpy(),
        "Destino": df["Name"].to_numpy(),
        "Tipo": df["Type"].map(_TIPO_DEST_ES).fillna(df["Type"]).to_numpy(),
        "Estado": df["State"].to_numpy(),
        "Popularidad": df["Popularity"].round(2).to_numpy(),
        "Mejor temporada": df["BestTimeToVisit"].to_numpy(),
    })


def historial(user_id: int) -> pd.DataFrame:
    """Destinos ya calificados por el usuario (nombre, tipo, estado, calificación, fecha)."""
    d = cargar()
    h = d["interacciones"]
    h = h[h["UserID"] == user_id].merge(d["destinos"], on="DestinationID", how="left")
    out = _formato_destinos(h).drop(columns=["Popularidad"])
    out["Calificación"] = h["rating"].astype(int).to_numpy()
    out["Fecha"] = h["VisitDate"].astype("string").fillna("").to_numpy()
    return out.sort_values("Calificación", ascending=False).reset_index(drop=True)


def recomendar(user_id: int, k: int = 10) -> pd.DataFrame:
    """Top-k destinos no vistos para un usuario existente, con Content-NCF.

    La columna `Score` es la probabilidad estimada de calificación >= 4 (no calibrada).
    """
    d = cargar()
    if user_id not in d["modelo"].user_to_idx:
        raise KeyError(f"Usuario inexistente: {user_id}")
    ids = [int(i) for i in d["destinos"]["DestinationID"]]
    scores = d["modelo"].score(int(user_id), ids)
    vistos = d["vistos"].get(user_id, set())
    df = d["destinos"].assign(_s=scores)
    df = df[~df["DestinationID"].isin(vistos)]
    df = df.sort_values(["_s", "DestinationID"], ascending=[False, True]).head(k)
    out = _formato_destinos(df)
    out["Score"] = df["_s"].round(4).to_numpy()
    return out.reset_index(drop=True)


def opciones_preferencias() -> dict:
    """Valores válidos para crear un perfil nuevo.

    Claves: 'tipos' (preferencias de tipo de destino), 'genero', 'adultos', 'ninos',
    'estados' (estados con destinos; preferencia opcional). Todo en español.
    """
    d = cargar()
    u = d["usuarios"]
    return {
        "tipos": list(_TIPOS_ES),
        "genero": ["Masculino", "Femenino"],
        "adultos": sorted(int(x) for x in u["NumberOfAdults"].unique()),
        "ninos": sorted(int(x) for x in u["NumberOfChildren"].unique()),
        "estados": sorted(d["destinos"]["State"].unique().tolist()),
    }


def recomendar_perfil_nuevo(preferencias: dict, k: int = 10) -> pd.DataFrame:
    """Top-k destinos para un usuario sin historial (arranque en frío).

    Estrategia: Perfil-Popularidad (ver docstring del módulo). `preferencias` admite:
    'tipos' (lista de etiquetas de `opciones_preferencias()['tipos']`), 'estados' (lista
    opcional), 'adultos' (int), 'ninos' (int), 'genero' (informativo, el modelo no lo usa).
    Por qué no el Content-NCF: requiere el embedding de un ID de usuario que el nuevo
    usuario no tiene, y no fue evaluado en arranque en frío por el Módulo 3.
    """
    d = cargar()
    cfg = d["config_perfil"]
    tipos = {_TIPOS_ES.get(t, t).lower() for t in preferencias.get("tipos", [])}
    estados = {str(e).lower() for e in preferencias.get("estados", [])}
    prefs_txt = " ".join(tipos | estados)  # mismo criterio: subcadena en el texto de preferencias
    grupo = int(preferencias.get("adultos", 1)) + int(preferencias.get("ninos", 0))
    dest = d["destinos"]
    score = dest["Popularity"].astype(float).copy()
    tipo = dest["Type"].str.lower()
    estado = dest["State"].str.lower()
    coincide = np.array([(t in prefs_txt) or (s in prefs_txt) for t, s in zip(tipo, estado)])
    score = score + coincide * float(cfg["type_or_state_bonus"])
    if grupo >= int(cfg["large_group_min_size"]):
        score = score + tipo.isin(["nature", "adventure"]).to_numpy() * float(cfg["large_group_bonus"])
    df = dest.assign(_s=score.to_numpy())
    df = df.sort_values(["_s", "DestinationID"], ascending=[False, True]).head(k)
    out = _formato_destinos(df)
    out["Score"] = df["_s"].round(3).to_numpy()
    return out.reset_index(drop=True)
