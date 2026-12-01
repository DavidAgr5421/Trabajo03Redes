"""Prueba de la capa de servicio del Módulo 1: python app/prueba_demanda.py"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import servicios_demanda as sd  # noqa: E402

fallos = []


def chequeo(nombre, cond, detalle=""):
    print(("OK   " if cond else "FAIL ") + nombre + (f" | {detalle}" if detalle else ""))
    if not cond:
        fallos.append(nombre)


t0 = time.time()
sd.cargar()
print(f"carga: {time.time() - t0:.2f} s")
rutas = sd.rutas_disponibles()
chequeo("rutas_disponibles", len(rutas) == 100 and rutas["evaluar"].sum() == 10, f"{len(rutas)} rutas")
print(rutas.head(3)[["ruta_id", "nombre", "evaluar"]].to_string())
T = sd.ultimo_origen_valido()
chequeo("ultimo_origen_valido", T == pd.Timestamp("2026-04-06"), str(T.date()))

for rid in rutas["ruta_id"].iloc[[0, 4]]:
    for m in ("rnn", "mlp"):
        sd.pronosticar(rid, m)  # calentamiento
        t0 = time.time()
        f = sd.pronosticar(rid, m)
        dt = time.time() - t0
        ok = (len(f) == 30 and (f["q90"] >= f["mu"]).all() and (f["mu"] >= 0).all()
              and f["fecha"].min() == T + pd.Timedelta(days=1) and np.isfinite(f[["mu", "q90", "base_naive"]].values).all())
        chequeo(f"pronosticar {rid} {m}", ok and dt < 3, f"{dt * 1000:.0f} ms, mu medio {f['mu'].mean():.0f}")
    h = sd.historia(rid, 120)
    chequeo(f"historia {rid}", len(h) == 120 and set(h.columns) == {"fecha", "pasajeros", "confiable"})
    pr = sd.pronostico_prueba(rid, "rnn")
    chequeo(f"pronostico_prueba {rid}", len(pr) > 0 and (pr["q90"] >= pr["mu"]).all(), f"{pr['origen'].nunique()} orígenes")

# equivalencia con la semilla 0 de los parquet de prueba (el .pt guardado es la semilla 0)
for m in ("rnn", "mlp"):
    p, _ = sd._pred_prueba(m)
    p0 = p[p["semilla"] == 0]
    mx = {"mu": 0.0, "q90": 0.0}
    n = 0
    rel = 0.0
    for rid in rutas["ruta_id"][rutas["evaluar"]].iloc[[0, 3, 7]]:
        for o in sd.origenes_prueba()[[0, 3, -1]]:
            f = sd.pronosticar(rid, m, o)
            ref = p0[(p0["ruta_id"] == rid) & (p0["origen"] == o)].sort_values("h")
            n += 1
            for k in mx:
                mx[k] = max(mx[k], float(np.abs(f[k].values - ref[k].values).max()))
                rel = max(rel, float((np.abs(f[k].values - ref[k].values) / ref[k].values).max()))
    chequeo(f"equivalencia semilla 0 {m} ({n} casos)", rel < 1e-3,
            f"dif máx mu {mx['mu']:.2e}, q90 {mx['q90']:.2e} pasajeros; relativa máx {rel:.1e} (ruido float32 CPU vs GPU)")

mt = sd.metricas_prueba()
chequeo("metricas_prueba", len(mt) > 0)
print("\nRESULTADO:", "OK" if not fallos else f"FAIL {fallos}")
sys.exit(1 if fallos else 0)
