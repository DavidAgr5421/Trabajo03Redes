"""Capa de servicio del Módulo 1 (pronóstico de pasajeros por ruta a 30 días con banda P90).

Usa los modelos ya entrenados (modulo1_demanda/modelos/{rnn,mlp}_final.pt) SIN reentrenar y reutiliza
las funciones del repositorio (datos_red.construir_panel, Ejemplos.lote, modelos.crear_modelo) para
construir exactamente las mismas entradas que en el entrenamiento.

Entrada de un pronóstico (ruta r, origen T):
  - Panel construido con la misma serie y la misma fecha de corte del modelo (2026-02-08): la escala de
    cada ruta es la media de entrenamiento hasta ese corte (no se recalcula con datos posteriores) y el
    calendario se estandariza igual que en el entrenamiento.
  - Ventana pasada de L días (L=42 RNN, L=28 MLP) que termina en T: [log1p(y_imputado/escala), bandera
    de faltante, calendario]; los días no confiables se imputan con el mismo día de la semana anterior.
  - Calendario de T+1..T+30 y embedding de la ruta.
Salida: mu (media) y q90 relativos al naive estacional (media de las 4 últimas semanas del mismo día).
"""
import functools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

RAIZ = Path(__file__).resolve().parents[1]
MOD1 = RAIZ / "modulo1_demanda"
sys.path.insert(0, str(MOD1 / "src"))
import datos_red as dr  # noqa: E402
import entrenar as en  # noqa: E402
import modelos as mod  # noqa: E402
import particiones as P  # noqa: E402
from calendario import calendario as _calendario  # noqa: E402

MODELOS = {"rnn": "rnn_final", "mlp": "mlp_final"}
H = 30
_MINUSCULAS = {"DE", "DEL", "LA", "LAS", "LOS", "Y", "EL"}


def _nombre_legible(s):
    out = []
    for i, w in enumerate(str(s).split(" ")):
        if w.upper() in ("D.C.", "D.C.,"):
            out.append(w.upper())
        elif i > 0 and w.upper() in _MINUSCULAS:
            out.append(w.lower())
        else:
            out.append(w.capitalize())
    return " ".join(out)


def _leer_modelo(clave):
    base = MOD1 / "modelos" / MODELOS[clave]
    try:
        ck = torch.load(f"{base}.pt", map_location="cpu")
    except Exception:  # versiones con weights_only estricto
        ck = torch.load(f"{base}.pt", map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"], dispositivo="cpu")
    m = mod.crear_modelo(cfg, ck["n_rutas"], ck["dims"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    with open(f"{base}.json", encoding="utf-8") as f:
        meta = json.load(f)
    meta.pop("historial", None)
    return {"modelo": m, "cfg": cfg, "dims": ck["dims"], "rutas": list(ck["rutas"]),
            "corte": pd.Timestamp(ck["fecha_corte"]), "meta": meta, "semilla": meta.get("semilla", 0)}


@functools.lru_cache(maxsize=1)
def cargar():
    """Carga (una sola vez) series, rutas, calendario, panel y los dos modelos finales en CPU.
    Devuelve un dict: series, rutas, calendario, panel, modelos{'rnn','mlp'}, ultimo_confiable."""
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    ruta_series = MOD1 / "data" / "processed" / "series_diarias.parquet"
    series = pd.read_parquet(ruta_series)
    rutas = pd.read_parquet(MOD1 / "data" / "processed" / "rutas.parquet")
    rutas["nombre_origen"] = rutas["nombre_origen"].map(_nombre_legible)
    rutas["nombre_destino"] = rutas["nombre_destino"].map(_nombre_legible)
    rutas["nombre"] = rutas["nombre_origen"] + " → " + rutas["nombre_destino"]
    modelos = {k: _leer_modelo(k) for k in MODELOS}
    corte = modelos["rnn"]["corte"]
    rev = en.rutas_evaluacion(ruta_series)
    # mismo panel que entrenar_prueba: construir(cfg, series, rev, corte)
    panel = en.construir(modelos["rnn"]["cfg"], series, rev, corte)
    for k, m in modelos.items():
        assert m["rutas"] == panel.rutas and m["corte"] == corte, f"panel incompatible con {k}"
    fechas_cal = pd.date_range(panel.fechas[0], panel.fechas[-1] + pd.Timedelta(days=H), freq="D")
    return {"series": series, "rutas": rutas, "calendario": _calendario(fechas_cal), "panel": panel,
            "modelos": modelos, "ultimo_confiable": P.ultimo_dia_confiable(series)}


def rutas_disponibles():
    """DataFrame (ruta_id, nombre 'Origen → Destino', evaluar, ...) ordenado por demanda media diaria."""
    r = cargar()["rutas"]
    return (r[["ruta_id", "nombre", "evaluar", "nombre_origen", "nombre_destino", "dist_km",
               "pasajeros_media_dia"]].sort_values("pasajeros_media_dia", ascending=False)
            .reset_index(drop=True))


def ultimo_origen_valido():
    """Última fecha T con ventana de entrada construible y confiable: último día no marcado como
    incompleto (misma regla que particiones.ultimo_dia_confiable). Con los datos actuales es
    2026-04-06: la serie llega al 2026-04-07 (incompleto) y los días 31-mar..5-abr también lo son; datos_red
    los trata como NaN (se imputan con el mismo día de la semana anterior y llevan bandera de faltante)."""
    return pd.Timestamp(cargar()["ultimo_confiable"])


def fin_datos():
    """Última fecha de la serie (incluye días incompletos)."""
    return pd.Timestamp(cargar()["panel"].fechas[-1])


def _ejemplo(c, ruta_id, L, T):
    panel = c["panel"]
    if ruta_id not in panel.rutas:
        raise KeyError(f"ruta desconocida: {ruta_id}")
    t = panel.fechas.get_indexer([pd.Timestamp(T)])[0]
    if t < 0:
        raise ValueError(f"origen {pd.Timestamp(T).date()} fuera del rango de datos")
    if t < L - 1:
        raise ValueError("origen sin suficiente historia")
    return dr.Ejemplos(panel, L, [panel.rutas.index(ruta_id)], [t])


@torch.no_grad()
def pronosticar(ruta_id, modelo="rnn", origen=None):
    """Pronóstico a 30 días desde el origen T (por defecto el último válido).
    DataFrame: fecha, h, mu, q90, base_naive (naive estacional que usa la red como base: media de las
    4 últimas semanas del mismo día de la semana, con mínimo del 5 % de la escala de la ruta)."""
    c = cargar()
    m = c["modelos"][modelo]
    T = ultimo_origen_valido() if origen is None else pd.Timestamp(origen).normalize()
    ej = _ejemplo(c, ruta_id, m["cfg"]["L"], T)
    xp, xf, r, esc, _ = ej.lote(torch.zeros(1, dtype=torch.long), "cpu")
    mu, q, _ = m["modelo"](xp, xf, r, esc)
    base = m["modelo"]._base(xp, esc)
    h = np.arange(1, H + 1)
    return pd.DataFrame({"fecha": T + pd.to_timedelta(h, unit="D"), "h": h, "mu": mu[0].numpy().astype(float),
                         "q90": q[0].numpy().astype(float), "base_naive": base[0].numpy().astype(float)})


def historia(ruta_id, dias=120):
    """Últimos `dias` días de la serie hasta el fin de los datos: fecha, pasajeros (NaN si no confiable),
    confiable (bool)."""
    s = cargar()["series"]
    s = s[s["ruta_id"] == ruta_id].sort_values("fecha").tail(int(dias))
    return pd.DataFrame({"fecha": s["fecha"].values, "pasajeros": s["pasajeros"].values,
                         "confiable": ~s["dia_incompleto"].values}).reset_index(drop=True)


@functools.lru_cache(maxsize=4)
def _pred_prueba(modelo):
    fam = "mlp" if modelo == "mlp" else "rnn"
    p = pd.read_parquet(MOD1 / "resultados" / f"pred_{fam}_semillas_prueba.parquet")
    return p, pd.read_parquet(MOD1 / "resultados" / "pred_referencias.parquet")


def pronostico_prueba(ruta_id, modelo="rnn", origen=None):
    """Pronóstico vs real en el bloque de prueba: por (origen, fecha) media entre las 30 semillas de
    mu y q90 y el mínimo/máximo entre semillas. Columnas: origen, fecha, h, y, mu, q90, mu_min, mu_max,
    q90_min, q90_max, n_semillas, naive (naive estacional de referencia). origen=None: todos los orígenes."""
    p, refs = _pred_prueba(modelo)
    p = p[p["ruta_id"] == ruta_id]
    if origen is not None:
        p = p[p["origen"] == pd.Timestamp(origen)]
    g = p.groupby(["origen", "fecha", "h"], as_index=False).agg(
        y=("y", "first"), mu=("mu", "mean"), q90=("q90", "mean"), mu_min=("mu", "min"), mu_max=("mu", "max"),
        q90_min=("q90", "min"), q90_max=("q90", "max"), n_semillas=("semilla", "nunique"))
    nv = refs[(refs["ruta_id"] == ruta_id) & (refs["modelo"] == "naive_estacional")][["origen", "fecha", "mu"]]
    g = g.merge(nv.rename(columns={"mu": "naive"}), on=["origen", "fecha"], how="left")
    return g.sort_values(["origen", "h"]).reset_index(drop=True)


def origenes_prueba():
    p, _ = _pred_prueba("rnn")
    return pd.DatetimeIndex(sorted(p["origen"].unique()))


def metricas_prueba():
    """Tabla de comparación en prueba (resultados/tabla_comparacion_prueba.csv)."""
    return pd.read_csv(MOD1 / "resultados" / "tabla_comparacion_prueba.csv")
