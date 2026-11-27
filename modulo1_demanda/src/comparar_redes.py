"""Compara mlp/lstm/gru con salida relativa|absoluta y perdida poisson|negbin (una semilla) contra las
referencias, en rutas de evaluacion, para los bloques validacion y prueba (h1-30).

Uso: python modulo1_demanda/src/comparar_redes.py [--set k=v ...] [--bloques validacion prueba]
Escribe resultados/comparacion_redes.csv y (si existe) imprime las referencias al lado.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import datos_red as dr  # noqa: E402
import entrenar as en  # noqa: E402
import metricas as M  # noqa: E402
import particiones as P  # noqa: E402


def escalas_mase(series, rutas, corte):
    """Misma escala MASE que referencias.py: MAE in-sample del naive estacional hasta el corte."""
    r, f, Y = P.matriz_pasajeros(series)
    t0 = int(f.get_loc(corte))
    return pd.Series(M.escala_naive(Y[:, :t0 + 1]), index=r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bloques", nargs="+", default=["validacion", "prueba"])
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--modelos", nargs="+", default=["mlp", "lstm", "gru"])
    ap.add_argument("--salidas", nargs="+", default=["relativa", "absoluta"])
    ap.add_argument("--perdidas", nargs="+", default=["poisson", "negbin"])
    a = ap.parse_args()
    datos = P.SERIES
    series = pd.read_parquet(datos)
    rev = en.rutas_evaluacion(datos)
    filas = []
    for bloque in a.bloques:
        origenes = P.origenes(series, bloque, verbose=False)
        corte = origenes.min()
        esc_m = escalas_mase(series, rev, corte)
        for m in a.modelos:
            for sal in a.salidas:
                for per in a.perdidas:
                    tipo = "mlp" if m == "mlp" else "rnn"
                    sets = list(a.set) + [f"salida={sal}", f"perdida={per}"] + ([f"cell={m}"] if tipo == "rnn" else [])
                    cfg = en.cargar_cfg(tipo, sets)
                    panel = dr.construir_panel(series, corte, H=cfg["H"], rutas_evaluar=rev,
                                               rutas_entrenamiento=cfg["rutas_entrenamiento"])
                    tr, va = en.dividir_train_val(panel, cfg["L"], corte)
                    t0 = time.time()
                    modelo, info = en.entrenar(cfg, tr, va, verbose=False)
                    pred = en.predecir(modelo, dr.ejemplos_en_origenes(panel, cfg["L"], origenes), m)
                    met = M.resumen_por_horizonte(pred, esc_m, [(1, 7), (8, 14), (15, 30)], cfg["tau"])
                    g = met[(met.ruta_id == "TODAS") & (met.bloque == "h1-30")].iloc[0]
                    filas.append(dict(bloque=bloque, modelo=m, salida=sal, perdida=per, MAE=g.MAE, MASE=g.MASE,
                                      cobertura=g.cobertura, pinball=g.pinball, epoca=info["mejor_epoca"],
                                      n_train=info["n_train"], seg=round(time.time() - t0, 1)))
                    print(filas[-1], flush=True)
    df = pd.DataFrame(filas)
    out = P.RAIZ_MOD / "resultados" / "comparacion_redes.csv"
    df.to_csv(out, index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    ref = P.RAIZ_MOD / "resultados" / "metricas_referencias.csv"
    if ref.exists():
        r = pd.read_csv(ref)
        print("\nReferencias (h1-30, TODAS):")
        print(r[(r.ruta_id == "TODAS") & (r.bloque == "h1-30")][["particion", "modelo", "MAE", "MASE", "cobertura"]]
              .to_string(index=False))


if __name__ == "__main__":
    main()
