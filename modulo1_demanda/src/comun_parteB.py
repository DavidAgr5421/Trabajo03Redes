"""Utilidades compartidas por valor_pronostico.py y figuras_parteB.py (solo lectura de insumos).

Formato de predicciones: modelo, ruta_id, origen, fecha, h, y, mu, q90 (+ semilla en las redes).
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import metricas as M  # noqa: E402
import particiones as P  # noqa: E402
from configuracion import *  # noqa: E402,F401,F403  (aplicar_sets, cargar_configs, ...)

COLS_PRED = ["ruta_id", "origen", "fecha", "h", "y", "mu"]


class FaltaInsumo(Exception):
    """Falta un archivo requerido (se reporta con mensaje claro)."""


def exigir(ruta, que=""):
    ruta = Path(ruta)
    if not ruta.exists():
        raise FaltaInsumo(f"No existe {ruta}" + (f" ({que})" if que else ""))
    return ruta


def leer_yaml(ruta):
    with open(exigir(ruta), encoding="utf-8") as f:
        return yaml.safe_load(f)


def primer_origen_prueba(raiz):
    return pd.Timestamp(P.cargar_config(Path(raiz) / "config" / "evaluacion.yaml")["prueba"]["primer_origen"])


def sufijar(nombre, sufijo=""):
    """'a/b.csv' + '_demo' -> 'a/b_demo.csv' (el sufijo va antes de la extensión)."""
    p = Path(nombre)
    return str(p.with_name(p.stem + (sufijo or "") + p.suffix))


def cargar_series(raiz):
    return pd.read_parquet(exigir(Path(raiz) / "data" / "processed" / "series_diarias.parquet", "ejecute preparar_series.py"))


def cargar_rutas(raiz):
    return pd.read_parquet(exigir(Path(raiz) / "data" / "processed" / "rutas.parquet", "ejecute preparar_series.py"))


def _normalizar(df, nombre_modelo=None):
    df = df.copy()
    if "q90" not in df.columns:
        qs = [c for c in df.columns if re.fullmatch(r"q\d+", c)]
        df["q90"] = df[qs[0]] if qs else np.nan
    faltan = [c for c in COLS_PRED if c not in df.columns]
    if faltan:
        raise FaltaInsumo(f"Predicciones sin columnas {faltan}; tiene {list(df.columns)}")
    if "modelo" not in df.columns or nombre_modelo:
        df["modelo"] = nombre_modelo or "modelo"
    for c in ("origen", "fecha"):
        df[c] = pd.to_datetime(df[c])
    return df


def filtrar_prueba(df, raiz):
    """Solo orígenes de prueba y rutas de evaluación; descarta y NaN."""
    df = df[df["origen"] >= primer_origen_prueba(raiz)]
    try:
        rt = cargar_rutas(raiz)
        if "evaluar" in rt:
            df = df[df["ruta_id"].isin(rt.loc[rt["evaluar"].astype(bool), "ruta_id"])]
    except FaltaInsumo:
        pass
    return df[df["y"].notna()].reset_index(drop=True)


def cargar_referencias(raiz, sufijo=""):
    p = exigir(Path(raiz) / "resultados" / f"pred_referencias{sufijo}.parquet", "ejecute referencias.py")
    df = filtrar_prueba(_normalizar(pd.read_parquet(p)), raiz)
    df["semilla"] = -1
    return df


def cargar_redes(raiz, familias=("mlp", "rnn"), sufijo=""):
    """{familia: DataFrame con columna semilla} para las familias cuyo archivo existe."""
    out = {}
    for fam in familias:
        p = Path(raiz) / "resultados" / f"pred_{fam}_semillas_prueba{sufijo}.parquet"
        if not p.exists():
            continue
        df = _normalizar(pd.read_parquet(p), fam)
        if "semilla" not in df.columns:
            df["semilla"] = 0
        out[fam] = filtrar_prueba(df, raiz)
    return out


def mae_medio(df):
    """MAE en prueba; para redes, media entre semillas del MAE de cada semilla."""
    return float(df.groupby("semilla").apply(lambda g: M.mae(g["y"], g["mu"]), include_groups=False).mean())


def mejor_referencia(refs):
    maes = {m: M.mae(g["y"], g["mu"]) for m, g in refs.groupby("modelo")}
    return min(maes, key=maes.get), maes


def mejor_red(redes):
    maes = {f: mae_medio(d) for f, d in redes.items()}
    return (min(maes, key=maes.get) if maes else None), maes


def escalas_mase(series, raiz):
    """Escala MASE por ruta: MAE in-sample del naive estacional (m=7) hasta el primer origen de prueba."""
    corte = primer_origen_prueba(raiz)
    p = series.pivot(index="ruta_id", columns="fecha", values="pasajeros").sort_index(axis=1)
    p = p.loc[:, p.columns <= corte]
    return pd.Series(M.escala_naive(p.values), index=p.index)


def mase_agregado(df, escalas):
    por = [M.mae(g["y"], g["mu"]) / escalas[r] for r, g in df.groupby("ruta_id") if r in escalas.index and escalas[r] > 0]
    return float(np.mean(por)) if por else np.nan


def metricas_por_semilla(df, escalas):
    filas = [dict(semilla=s, MAE=M.mae(g["y"], g["mu"]), MASE=mase_agregado(g, escalas)) for s, g in df.groupby("semilla")]
    return pd.DataFrame(filas)
