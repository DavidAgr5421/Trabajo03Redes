"""Tabla única de comparación (regla de comparación justa) para el bloque de prueba.

Todas las métricas se calculan aquí con las MISMAS escalas MASE, orígenes, rutas y días válidos
para referencias y redes (las redes: media ± sd, mín y máx entre semillas).
Salidas:
  - resultados/tabla_comparacion_prueba.csv (agregado por bloque de horizonte)
  - resultados/tabla_comparacion_por_ruta_prueba.csv (desglose por ruta en h1-30)
Uso: python modulo1_demanda/src/tabla_comparacion.py [--set clave=valor ...] [--pred-sufijo _demo] [--sufijo _x]
(bloques de horizonte y primer origen de prueba: config/evaluacion.yaml)
"""
from pathlib import Path

import numpy as np
import pandas as pd

import argparse

import comun_parteB as C
import entrenar as en
import metricas as M

RAIZ = Path(__file__).resolve().parents[1]
COLS_MET = ["MAE", "RMSE", "MASE", "pinball", "cobertura"]
ESTADS = (("media", np.mean), ("sd", lambda x: np.std(x, ddof=1)), ("min", np.min), ("max", np.max))


def metricas_modelo(pred, escalas):
    m = M.resumen_por_horizonte(pred, escalas)
    return m[m["ruta_id"] == "TODAS"].set_index("bloque")[COLS_MET]


def metricas_por_ruta(pred, escalas):
    m = M.resumen_por_horizonte(pred, escalas)
    return m[(m["bloque"] == f"h1-{int(pred['h'].max())}") & (m["ruta_id"] != "TODAS")].set_index("ruta_id")[COLS_MET]


def _nombres_rutas(raiz):
    try:
        rt = C.cargar_rutas(raiz).set_index("ruta_id")
        return rt[["nombre_origen", "nombre_destino"]].to_dict("index")
    except C.FaltaInsumo:
        return {}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.anadir_args_comunes(ap)
    ap.add_argument("--pred-sufijo", default="", dest="pred_sufijo", help="sufijo de las predicciones de las redes")
    a = ap.parse_args(argv)
    C.cargar_configs("tabla_comparacion", a.set, None, RAIZ, a.config)
    suf = a.sufijo if a.sufijo is not None else ("_mod" if a.set else "")
    series = C.cargar_series(RAIZ)
    p0 = C.primer_origen_prueba(RAIZ)
    esc = en.escalas_mase(series, p0)
    nombres = _nombres_rutas(RAIZ)
    filas, filas_ruta = [], []

    def _nom(rid):
        info = nombres.get(rid, {})
        return info.get("nombre_origen", rid), info.get("nombre_destino", rid)

    refs = C.filtrar_prueba(C.cargar_referencias(RAIZ), RAIZ)
    for mod, g in refs.groupby("modelo"):
        t = metricas_modelo(g, esc)
        for b, r in t.iterrows():
            filas.append(dict(modelo=mod, bloque=b, estad="valor", **r.to_dict()))
        tr = metricas_por_ruta(g, esc)
        for rid, r in tr.iterrows():
            no, nd = _nom(rid)
            filas_ruta.append(dict(ruta_id=rid, nombre_origen=no, nombre_destino=nd,
                                   modelo=mod, estad="valor", **r.to_dict()))

    for fam, df in C.cargar_redes(RAIZ, sufijo=a.pred_sufijo).items():
        df = C.filtrar_prueba(df, RAIZ)
        por_sem, por_sem_ruta = [], []
        for s, g in df.groupby("semilla"):
            g = g.assign(modelo=fam)
            por_sem.append(metricas_modelo(g, esc).assign(semilla=s))
            por_sem_ruta.append(metricas_por_ruta(g, esc).assign(semilla=s))
        ps = pd.concat(por_sem).reset_index()
        for b, g in ps.groupby("bloque"):
            for est, fn in ESTADS:
                filas.append(dict(modelo=fam, bloque=b, estad=est,
                                  **{k: fn(g[k].values) for k in COLS_MET}))
        psr = pd.concat(por_sem_ruta).reset_index()
        for rid, g in psr.groupby("ruta_id"):
            no, nd = _nom(rid)
            for est, fn in ESTADS:
                filas_ruta.append(dict(ruta_id=rid, nombre_origen=no, nombre_destino=nd,
                                       modelo=fam, estad=est, **{k: fn(g[k].values) for k in COLS_MET}))

    t = pd.DataFrame(filas)
    t.to_csv(RAIZ / "resultados" / f"tabla_comparacion_prueba{suf}.csv", index=False)
    tr_df = pd.DataFrame(filas_ruta)
    tr_df.to_csv(RAIZ / "resultados" / f"tabla_comparacion_por_ruta_prueba{suf}.csv", index=False)

    pd.set_option("display.width", 200)
    print(t[t["estad"].isin(["valor", "media", "sd"])].round(3).to_string(index=False))
    print("\nPor ruta (h1-30, valor / media):")
    print(tr_df[tr_df["estad"].isin(["valor", "media"])][
        ["ruta_id", "nombre_origen", "nombre_destino", "modelo", "MAE", "RMSE", "MASE"]
    ].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
