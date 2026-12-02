"""Construcción de ejemplos para las redes a partir del contrato 1 (series_diarias) y del calendario.

Un ejemplo = (ruta r, origen T):
  X_pasado  (L, 2 + C): [log1p(y_imputado / escala_ruta), bandera_faltante, calendario(T-L+1..T)]
  X_futuro  (H, C)    : calendario(T+1..T+H)
  ruta_idx, escala_ruta, Y (H,) con NaN -> máscara.
Sin fuga: las entradas usan solo días <= T (la imputación mira únicamente semanas anteriores; el
calendario es conocido de antemano). La escala de ruta usa solo datos de entrenamiento (<= fecha_corte).

Para eficiencia el `Panel` guarda las matrices completas (rutas x fechas) en el dispositivo y los
ejemplos se ensamblan por lotes con indexación (no se materializa el tensor de ventanas).
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

H_DEF = 30
N_LAGS_IMPUTACION = 12  # semanas hacia atrás para imputar el mismo día de la semana


def calendario_basico(fechas):
    """Calendario mínimo de respaldo (solo si no existe src/calendario.py)."""
    dow = fechas.dayofweek.values
    doy = fechas.dayofyear.values
    return pd.DataFrame({"dow_sin": np.sin(2 * np.pi * dow / 7), "dow_cos": np.cos(2 * np.pi * dow / 7),
                         "doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25)},
                        index=fechas)


def _calendario_fn_defecto():
    try:
        from calendario import calendario
        return calendario
    except ImportError:
        return calendario_basico


@dataclass
class Panel:
    rutas: list
    fechas: pd.DatetimeIndex          # D fechas observadas
    Y: np.ndarray                     # (R, D+H) pasajeros con NaN; las H últimas columnas son relleno NaN
    Z: np.ndarray                     # (R, D, 2) [log1p(y_imp/escala), bandera_faltante]
    cal: np.ndarray                   # (D+H, C) calendario estandarizado (fechas + H días futuros)
    escala: np.ndarray                # (R,)
    H: int = H_DEF
    evaluar: np.ndarray = None        # (R,) bool: rutas sobre las que se reporta (las demas solo entrenan)
    fecha_corte: pd.Timestamp = None
    _dev: dict = field(default_factory=dict, repr=False)

    @property
    def n_rutas(self):
        return len(self.rutas)

    @property
    def dims(self):
        return {"Fp": 2 + self.cal.shape[1], "Fc": self.cal.shape[1], "H": self.H}

    def tensores(self, dev):
        dev = torch.device(dev)
        if dev not in self._dev:
            f = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)
            self._dev[dev] = dict(Y=f(self.Y), Z=f(self.Z), cal=f(self.cal), esc=f(self.escala))
        return self._dev[dev]


def construir_panel(series, fecha_corte, calendario_fn=None, H=H_DEF, rutas_evaluar=None,
                    rutas_entrenamiento="todas", lags_imputacion=N_LAGS_IMPUTACION, escala_minima=1.0):
    """`series`: DataFrame del contrato 1 o ruta al parquet. `fecha_corte`: último día usado
    para calcular la escala de cada ruta (media de entrenamiento sin NaN).
    `rutas_evaluar`: ids con evaluar=True (None = todas). `rutas_entrenamiento`: 'todas' usa todas las
    rutas de `series` para entrenar; 'evaluacion' descarta las demas antes de construir el panel."""
    if not isinstance(series, pd.DataFrame):
        series = pd.read_parquet(series)
    if rutas_evaluar is not None and rutas_entrenamiento == "evaluacion":
        series = series[series["ruta_id"].isin(set(rutas_evaluar))]
    calendario_fn = calendario_fn or _calendario_fn_defecto()
    M = series.pivot(index="ruta_id", columns="fecha", values="pasajeros").sort_index()
    fechas = pd.date_range(M.columns.min(), M.columns.max(), freq="D")
    M = M.reindex(columns=fechas)
    rutas = list(M.index)
    evaluar = np.ones(len(rutas), bool) if rutas_evaluar is None else np.array([r in set(rutas_evaluar) for r in rutas])
    Y = M.to_numpy(dtype=np.float64)
    R, D = Y.shape
    corte = pd.Timestamp(fecha_corte)

    # escala de ruta: media de pasajeros de entrenamiento (sin NaN) hasta el corte
    ent = Y[:, fechas <= corte]
    with np.errstate(all="ignore"):
        escala = np.nanmean(ent, axis=1)
    escala = np.where(np.isfinite(escala), escala, 1.0)
    escala = np.maximum(escala, escala_minima)

    # imputación causal: mismo día de la semana anterior disponible; si no, media de la ruta
    Yi = Y.copy()
    for k in range(1, int(lags_imputacion) + 1):
        lag = np.full_like(Y, np.nan)
        lag[:, 7 * k:] = Y[:, :-7 * k]
        m = np.isnan(Yi) & ~np.isnan(lag)
        Yi[m] = lag[m]
    falt = np.isnan(Y)
    Yi = np.where(np.isnan(Yi), escala[:, None], Yi)
    Z = np.stack([np.log1p(Yi / escala[:, None]), falt.astype(np.float64)], axis=-1)

    # calendario (conocido de antemano) para fechas + H días futuros, estandarizado
    fechas_ext = pd.date_range(fechas[0], periods=D + H, freq="D")
    cal = calendario_fn(fechas_ext).reindex(fechas_ext).to_numpy(dtype=np.float64)
    mu, sd = cal.mean(0), cal.std(0)
    cal = (cal - mu) / np.where(sd < 1e-8, 1.0, sd)

    Yp = np.concatenate([Y, np.full((R, H), np.nan)], axis=1)
    return Panel(rutas, fechas, Yp.astype(np.float32), Z.astype(np.float32), cal.astype(np.float32),
                 escala.astype(np.float32), H, evaluar, corte)


class Ejemplos:
    """Conjunto de ejemplos (r, t): índices de ruta y de origen (posición en panel.fechas)."""

    def __init__(self, panel, L, r, t):
        self.panel, self.L = panel, L
        self.r = np.asarray(r, dtype=np.int64)
        self.t = np.asarray(t, dtype=np.int64)
        self._idx = {}

    def __len__(self):
        return len(self.r)

    @property
    def origenes(self):
        return self.panel.fechas[self.t]

    def indices_dev(self, dev):
        dev = torch.device(dev)
        if dev not in self._idx:
            self._idx[dev] = (torch.as_tensor(self.r, device=dev), torch.as_tensor(self.t, device=dev))
        return self._idx[dev]

    def lote(self, idx, dev):
        """Ensambla el lote `idx` (tensor de posiciones en el dispositivo).
        Devuelve xp (B,L,2+C), xf (B,H,C), ruta (B,), escala (B,1), y (B,H) con NaN."""
        T = self.panel.tensores(dev)
        R, Tt = self.indices_dev(dev)
        r, t = R[idx], Tt[idx]
        H, L = self.panel.H, self.L
        dev_ = T["Y"].device
        ip = t[:, None] + torch.arange(-L + 1, 1, device=dev_)
        ifu = t[:, None] + torch.arange(1, H + 1, device=dev_)
        xp = torch.cat([T["Z"][r[:, None], ip], T["cal"][ip]], dim=-1)
        xf = T["cal"][ifu]
        y = T["Y"][r[:, None], ifu]
        return xp, xf, r, T["esc"][r][:, None], y


def _origenes_validos(panel, L, t_max):
    """Máscara (R, nT) de pares (r, t), t = L-1..t_max, con algún objetivo observado."""
    H = panel.H
    ts = np.arange(L - 1, t_max + 1)
    win = np.lib.stride_tricks.sliding_window_view(panel.Y, H, axis=1)  # (R, D, H); win[:, j] = Y[:, j:j+H]
    hay = ~np.isnan(win[:, ts + 1, :]).all(axis=2)
    return ts, hay


def ejemplos_entrenamiento(panel, L, fecha_corte, objetivo_despues_de=None):
    """Todos los orígenes diarios T con T+H <= fecha_corte y no todos los objetivos NaN.
    `objetivo_despues_de`: si se da, exige además T+H > esa fecha (para separar validación interna)."""
    D, H = len(panel.fechas), panel.H
    i_corte = panel.fechas.searchsorted(pd.Timestamp(fecha_corte), side="right") - 1
    t_max = min(i_corte - H, D - 1)
    ts, hay = _origenes_validos(panel, L, t_max)
    if objetivo_despues_de is not None:
        i_d = panel.fechas.searchsorted(pd.Timestamp(objetivo_despues_de), side="right") - 1
        hay = hay & ((ts + H) > i_d)[None, :]
    r, k = np.nonzero(hay)
    return Ejemplos(panel, L, r, ts[k])


def ejemplos_en_origenes(panel, L, lista_origenes, solo_evaluacion=True):
    """Rutas (por defecto solo las de evaluacion) en cada origen dado (incluso si sus objetivos
    son NaN: se enmascaran)."""
    t = panel.fechas.get_indexer(pd.DatetimeIndex(lista_origenes))
    if (t < 0).any():
        raise ValueError("origen fuera del rango de fechas del panel")
    if (t < L - 1).any():
        raise ValueError("origen sin L días de historia")
    rs = np.flatnonzero(panel.evaluar) if solo_evaluacion else np.arange(panel.n_rutas)
    return Ejemplos(panel, L, np.repeat(rs, len(t)), np.tile(t, len(rs)))
