"""Métricas de pronóstico. Todas ignoran los NaN del objetivo.

Formato estándar `pred` (DataFrame largo): modelo, ruta_id, origen, fecha, h, y, mu, q90
(q90 puede ser NaN). MASE usa la escala = MAE in-sample del naive estacional m=7 en el
entrenamiento de cada ruta (ver `escala_naive`).
"""
import numpy as np
import pandas as pd

BLOQUES = [(1, 7), (8, 14), (15, 30)]  # se reemplaza por evaluacion.bloques_horizonte (particiones.fijar_config)
MASE_M = 7  # periodo estacional del naive de la escala MASE; se reemplaza por evaluacion.mase_m


def _validos(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    m = ~np.isnan(y) & ~np.isnan(yhat)
    return y[m], yhat[m]


def mae(y, yhat):
    y, p = _validos(y, yhat)
    return float(np.mean(np.abs(y - p))) if len(y) else np.nan


def rmse(y, yhat):
    y, p = _validos(y, yhat)
    return float(np.sqrt(np.mean((y - p) ** 2))) if len(y) else np.nan


def escala_naive(Y_train, m=None):
    """MAE in-sample del naive estacional (y_t vs y_{t-m}) por ruta. Y_train: (rutas, tiempo) con NaN."""
    m = MASE_M if m is None else int(m)
    Y = np.asarray(Y_train, float)
    d = np.abs(Y[:, m:] - Y[:, :-m])
    return np.nanmean(d, axis=1)


def mase(y, yhat, escala):
    """MASE = MAE / escala (escala > 0)."""
    return mae(y, yhat) / escala if escala and escala > 0 else np.nan


def pinball(y, q, tau=0.9):
    y, q = _validos(y, q)
    if not len(y):
        return np.nan
    d = y - q
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def cobertura(y, q):
    """Proporción de observaciones con y <= q."""
    y, q = _validos(y, q)
    return float(np.mean(y <= q)) if len(y) else np.nan


def _fila(g, escala, tau):
    return dict(n=int((~g["y"].isna() & ~g["mu"].isna()).sum()),
                MAE=mae(g["y"], g["mu"]), RMSE=rmse(g["y"], g["mu"]),
                MASE=mase(g["y"], g["mu"], escala),
                pinball=pinball(g["y"], g["q90"], tau), cobertura=cobertura(g["y"], g["q90"]))


def resumen_por_horizonte(pred, escalas, bloques=None, tau=0.9):
    """Métricas por modelo x bloque de horizonte x ruta, más agregado ('TODAS').

    escalas: Serie {ruta_id: escala MASE}. Agregado: MAE/RMSE/pinball/cobertura sobre todas las
    observaciones; MASE = media de los MASE por ruta.
    """
    bloques = BLOQUES if bloques is None else bloques
    etq_total = f"h1-{int(pred['h'].max())}" if len(pred) else "h1-30"
    filas = []
    for modelo, gm in pred.groupby("modelo"):
        for (a, b) in bloques:
            gb = gm[(gm["h"] >= a) & (gm["h"] <= b)]
            etiqueta = f"h{a}-{b}"
            por_ruta = []
            for ruta, gr in gb.groupby("ruta_id"):
                f = _fila(gr, escalas.get(ruta, np.nan), tau)
                filas.append(dict(modelo=modelo, bloque=etiqueta, ruta_id=ruta, **f))
                por_ruta.append(f["MASE"])
            f = _fila(gb, np.nan, tau)
            f["MASE"] = float(np.nanmean(por_ruta)) if por_ruta else np.nan
            filas.append(dict(modelo=modelo, bloque=etiqueta, ruta_id="TODAS", **f))
        f = {}
        por_ruta = []
        for ruta, gr in gm.groupby("ruta_id"):
            fr = _fila(gr, escalas.get(ruta, np.nan), tau)
            filas.append(dict(modelo=modelo, bloque=etq_total, ruta_id=ruta, **fr))
            por_ruta.append(fr["MASE"])
        f = _fila(gm, np.nan, tau)
        f["MASE"] = float(np.nanmean(por_ruta)) if por_ruta else np.nan
        filas.append(dict(modelo=modelo, bloque=etq_total, ruta_id="TODAS", **f))
    return pd.DataFrame(filas)
