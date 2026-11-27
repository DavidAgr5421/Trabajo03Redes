"""Tabla única de comparación (regla de comparación justa) para el bloque de prueba.

Todas las métricas se calculan aquí con las MISMAS escalas MASE, orígenes, rutas y días válidos
para referencias y redes (las redes: media ± sd, mín y máx entre semillas).
Salida: resultados/tabla_comparacion_prueba.csv
Uso: python modulo1_demanda/src/tabla_comparacion.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import comun_parteB as C
import entrenar as en
import metricas as M

RAIZ = Path(__file__).resolve().parents[1]
BLOQUES = [(1, 7), (8, 14), (15, 30), (1, 30)]


def metricas_modelo(pred, escalas):
    m = M.resumen_por_horizonte(pred, escalas, BLOQUES[:3])
    return m[m["ruta_id"] == "TODAS"].set_index("bloque")[["MAE", "RMSE", "MASE", "pinball", "cobertura"]]


def main():
    series = C.cargar_series(RAIZ)
    p0 = C.primer_origen_prueba(RAIZ)
    esc = en.escalas_mase(series, p0)
    filas = []
    refs = C.filtrar_prueba(C.cargar_referencias(RAIZ), RAIZ)
    for mod, g in refs.groupby("modelo"):
        t = metricas_modelo(g, esc)
        for b, r in t.iterrows():
            filas.append(dict(modelo=mod, bloque=b, estad="valor", **r.to_dict()))
    for fam, df in C.cargar_redes(RAIZ).items():
        df = C.filtrar_prueba(df, RAIZ)
        por_sem = []
        for s, g in df.groupby("semilla"):
            g = g.assign(modelo=fam)
            por_sem.append(metricas_modelo(g, esc).assign(semilla=s))
        ps = pd.concat(por_sem).reset_index()
        for b, g in ps.groupby("bloque"):
            for est, fn in (("media", np.mean), ("sd", lambda x: np.std(x, ddof=1)), ("min", np.min), ("max", np.max)):
                filas.append(dict(modelo=fam, bloque=b, estad=est,
                                  **{k: fn(g[k].values) for k in ["MAE", "RMSE", "MASE", "pinball", "cobertura"]}))
    t = pd.DataFrame(filas)
    t.to_csv(RAIZ / "resultados" / "tabla_comparacion_prueba.csv", index=False)
    pd.set_option("display.width", 200)
    print(t[t["estad"].isin(["valor", "media", "sd"])].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
