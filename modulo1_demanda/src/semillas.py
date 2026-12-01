"""Repite la configuracion final de una familia (config/mejor_<familia>.yaml) con N semillas.

Para cada semilla k = 0..N-1:
  1. entrena en el bloque VALIDACION con parada temprana interna (obtiene mejor_epoca, mejor_paso, historial);
  2. reentrena para el bloque PRUEBA con todos los ejemplos hasta el corte y un numero fijo de pasos
     de gradiente = mejor_paso de (1) (ver entrenar.py);
  3. predice los origenes de prueba (y de validacion con el modelo de (1)) en rutas de evaluacion.
Guarda resultados/pred_<familia>_semillas_prueba.parquet, resultados/semillas_<familia>.csv,
resultados/historial_<familia>_semilla<k>.json y modelos/<familia>_final.pt/.json (semilla 0, para la app).

Uso: python modulo1_demanda/src/semillas.py --familia mlp|rnn --n_semillas 30 [--demo] [--set clave=valor ...]
(--demo: 3 semillas y max_epocas=6, para probar en < 2 min; no sobreescribe los resultados finales)
"""
import argparse
import yaml
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import datos_red as dr  # noqa: E402
import entrenar as en  # noqa: E402
import particiones as P  # noqa: E402

BASE = P.RAIZ_MOD


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--familia", choices=["mlp", "rnn"], required=True)
    ap.add_argument("--n_semillas", type=int, default=30)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="clave=valor",
                    help="sobreescribe un hiperparámetro de config/mejor_<familia>.yaml (repetible)")
    a = ap.parse_args(argv)
    n = 3 if a.demo else a.n_semillas
    # con --set (modificación en vivo) no se sobreescriben los resultados finales
    suf = "_demo" if a.demo else ("_mod" if a.set else "")
    res, mods = BASE / "resultados", BASE / "modelos"
    res.mkdir(exist_ok=True)
    mods.mkdir(exist_ok=True)

    cfg0 = en.cargar_mejor(a.familia)
    if a.demo:
        cfg0["max_epocas"] = 6
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg0[k] = yaml.safe_load(v)
        print(f"  --set {k} = {cfg0[k]!r}")
    etq = en.etiqueta_modelo(cfg0)
    series = pd.read_parquet(P.SERIES)
    rev = en.rutas_evaluacion(P.SERIES)
    o_val, o_pru = P.origenes(series, "validacion", verbose=False), P.origenes(series, "prueba")
    esc_val, esc_pru = en.escalas_mase(series, o_val.min()), en.escalas_mase(series, o_pru.min())

    filas, preds = [], []
    t_ini = time.time()
    for k in range(n):
        t0 = time.time()
        cfg = dict(cfg0, semilla=k)
        m_val, iv, pan_val = en.entrenar_validacion(cfg, series, rev, o_val)
        pv = en.predecir(m_val, dr.ejemplos_en_origenes(pan_val, cfg["L"], o_val), etq)
        m_pru, ip, pan_pru = en.entrenar_prueba(cfg, series, rev, o_pru, iv["mejor_paso"])
        pp = en.predecir(m_pru, dr.ejemplos_en_origenes(pan_pru, cfg["L"], o_pru), etq)
        pp["semilla"] = k
        preds.append(pp)
        seg = time.time() - t0
        for part, pr, es in (("validacion", pv, esc_val), ("prueba", pp, esc_pru)):
            mt = en.metricas_pred(pr.drop(columns=[c for c in ("semilla",) if c in pr]), es, cfg["tau"])
            mt.insert(0, "particion", part)
            mt.insert(0, "semilla", k)
            mt["mejor_epoca"], mt["mejor_paso"] = iv["mejor_epoca"], iv["mejor_paso"]
            mt["n_parametros"], mt["tiempo_s"] = iv["n_parametros"], round(seg, 1)
            filas.append(mt)
        with open(res / f"historial_{a.familia}_semilla{k}{suf}.json", "w", encoding="utf-8") as f:
            json.dump({"semilla": k, "validacion": iv["historial"], "mejor_epoca": iv["mejor_epoca"],
                       "mejor_paso": iv["mejor_paso"], "prueba_pasos": ip["historial"]}, f, indent=1)
        if k == 0:
            torch.save({"state_dict": m_pru.state_dict(), "cfg": cfg, "dims": pan_pru.dims, "n_rutas": pan_pru.n_rutas,
                        "rutas": pan_pru.rutas, "fecha_corte": str(o_pru.min().date())}, mods / f"{a.familia}_final{suf}.pt")
            with open(mods / f"{a.familia}_final{suf}.json", "w", encoding="utf-8") as f:
                json.dump({"cfg": cfg, "corte": str(o_pru.min().date()), "semilla": 0, "pasos": iv["mejor_paso"],
                           "n_parametros": ip["n_parametros"], "historial": iv["historial"]}, f, indent=1, default=str)
        g = filas[-1][filas[-1]["bloque"] == "h1-30"].iloc[0]
        print(f"semilla {k:2d}: prueba h1-30 MAE {g.MAE:7.1f} MASE {g.MASE:.3f} cob {g.cobertura:.3f} | "
              f"ep {iv['mejor_epoca']} pasos {iv['mejor_paso']} | {seg:.0f}s", flush=True)

    df = pd.concat(filas, ignore_index=True)
    df.to_csv(res / f"semillas_{a.familia}{suf}.csv", index=False, float_format="%.5g")
    pd.concat(preds, ignore_index=True).to_parquet(res / f"pred_{a.familia}_semillas_prueba{suf}.parquet", index=False)
    print(f"\nTotal {n} semillas en {time.time() - t_ini:.0f} s ({etq}, {iv['n_parametros']} parametros)")
    for part in ("validacion", "prueba"):
        t = df[(df.particion == part) & (df.bloque == "h1-30")]
        print(f"[{part}] h1-30  (media ± sd, [min, max])")
        for c in ("MAE", "RMSE", "MASE", "pinball", "cobertura"):
            print(f"  {c:9s} {t[c].mean():9.3f} ± {t[c].std():.3f}  [{t[c].min():.3f}, {t[c].max():.3f}]")


if __name__ == "__main__":
    main()
