"""Orígenes rodantes de validación y prueba, y utilidades para la matriz (rutas x fechas).

Origen T: se usa información hasta T (incluido) y se pronostica T+1..T+H (H=30).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

RAIZ_MOD = Path(__file__).resolve().parents[1]
CFG_EVAL = RAIZ_MOD / "config" / "evaluacion.yaml"
SERIES = RAIZ_MOD / "data" / "processed" / "series_diarias.parquet"


_CFG_ACTIVA = None


def fijar_config(cfg):
    """Fija la config de evaluación activa (con --set aplicados); la usan origenes(), metricas, etc."""
    global _CFG_ACTIVA
    import metricas as M
    _CFG_ACTIVA = cfg
    M.BLOQUES = [tuple(b) for b in cfg["bloques_horizonte"]]
    M.MASE_M = int(cfg.get("mase_m", 7))


def cargar_config(path=CFG_EVAL, activa=True):
    """config/evaluacion.yaml; si hay una config activa (fijar_config) y se pide la de por defecto, esa."""
    if activa and _CFG_ACTIVA is not None and Path(path).resolve() == CFG_EVAL.resolve():
        return _CFG_ACTIVA
    return yaml.safe_load(open(path, encoding="utf-8"))


def bloques():
    return [tuple(b) for b in cargar_config()["bloques_horizonte"]]


def cargar_series(path=SERIES):
    """Contrato 1 (formato largo)."""
    return pd.read_parquet(path)


def matriz_pasajeros(series: pd.DataFrame):
    """Devuelve (rutas, fechas, Y) con Y de forma (rutas, fechas); NaN en días no confiables."""
    w = series.pivot(index="ruta_id", columns="fecha", values="pasajeros").sort_index().sort_index(axis=1)
    return list(w.index), pd.DatetimeIndex(w.columns), w.to_numpy(dtype=float)


def dias_incompletos(series: pd.DataFrame) -> pd.DatetimeIndex:
    """Fechas marcadas incompletas (el hueco es global, así que basta cualquier ruta)."""
    return pd.DatetimeIndex(sorted(series.loc[series["dia_incompleto"], "fecha"].unique()))


def ultimo_dia_confiable(series_fechas) -> pd.Timestamp:
    """Último día no marcado como incompleto.

    `series_fechas`: DataFrame con columnas fecha y dia_incompleto (contrato 1) o una Serie
    booleana de dia_incompleto indexada por fecha. Si es un DatetimeIndex, se toma el último día.
    """
    if isinstance(series_fechas, pd.DataFrame):
        ok = series_fechas.loc[~series_fechas["dia_incompleto"], "fecha"]
        return pd.Timestamp(ok.max())
    if isinstance(series_fechas, pd.Series):
        return pd.Timestamp(series_fechas.index[~series_fechas.astype(bool).values].max())
    return pd.Timestamp(pd.DatetimeIndex(series_fechas).max())


def origenes(serie_fechas, tipo, cfg=None, verbose=True) -> pd.DatetimeIndex:
    """Orígenes semanales (domingos) de 'validacion' o 'prueba'.

    validacion: T..T+30 con horizonte T+1..T+30 dentro de [horizonte_desde, horizonte_hasta].
    prueba: domingos desde `primer_origen` con T+30 <= último día confiable. Si ninguno es válido,
    se retrocede el primer origen semana a semana hasta que haya alguno (y se imprime la decisión).
    """
    cfg = cfg or cargar_config()
    H = cfg["horizonte"]
    dow = cfg["origen_dia_semana"]
    if tipo == "validacion":
        d, h = pd.Timestamp(cfg["validacion"]["horizonte_desde"]), pd.Timestamp(cfg["validacion"]["horizonte_hasta"])
        cand = pd.date_range(d - pd.Timedelta(days=1), h - pd.Timedelta(days=H), freq="D")
        return cand[cand.day_of_week == dow]
    if tipo == "prueba":
        ultimo = ultimo_dia_confiable(serie_fechas)
        primero = pd.Timestamp(cfg["prueba"]["primer_origen"])
        original = primero
        while True:
            cand = pd.date_range(primero, ultimo - pd.Timedelta(days=H), freq="D")
            cand = cand[cand.day_of_week == dow]
            if len(cand) or primero < pd.Timestamp(cfg["prueba"].get("limite_retroceso", "2025-06-01")):
                break
            primero -= pd.Timedelta(days=7)
        if verbose and primero != original:
            print(f"[particiones] sin origen de prueba válido desde {original.date()}; "
                  f"primer origen ajustado a {primero.date()}")
        if verbose:
            print(f"[particiones] prueba: último día confiable {ultimo.date()}, "
                  f"{len(cand)} orígenes {cand.min().date() if len(cand) else '-'}.."
                  f"{cand.max().date() if len(cand) else '-'}")
        return cand
    raise ValueError("tipo debe ser 'validacion' o 'prueba'")


def particion_de_origen(origen, cfg, primer_prueba) -> str:
    """Etiqueta del bloque al que pertenece un origen."""
    return "prueba" if pd.Timestamp(origen) >= pd.Timestamp(primer_prueba) else "validacion"


if __name__ == "__main__":
    s = cargar_series()
    for t in ("validacion", "prueba"):
        o = origenes(s, t)
        print(t, [str(x.date()) for x in o])
