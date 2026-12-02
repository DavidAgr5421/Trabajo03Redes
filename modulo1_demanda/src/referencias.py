"""Modelos de referencia: naive estacional y regresión Poisson global directa por horizonte.

Uso: python modulo1_demanda/src/referencias.py [--rutas_entrenamiento todas|evaluacion] [--set k=v ...] [--sufijo _x]
(todos los parámetros de las referencias están en config/evaluacion.yaml, sección referencias; ver su encabezado)
rutas_entrenamiento=todas (defecto): el ajuste/calibracion usa todas las rutas de series_diarias
(evaluar True y False); evaluacion: solo las rutas con evaluar=True. En ambos casos las
predicciones y metricas guardadas cubren SOLO las rutas con evaluar=True.
Salidas: resultados/pred_referencias.parquet y resultados/metricas_referencias.csv

Esquema de evaluación (DISENO_PARTE_B.md): un ajuste por bloque con datos hasta el primer origen
del bloque (validación: 2025-08-31; prueba: primer origen de prueba), aplicado a todos los orígenes
del bloque usando solo información <= cada origen.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun_parteB as C  # noqa: E402
import metricas as M  # noqa: E402
import particiones as P  # noqa: E402
from calendario import calendario  # noqa: E402

RES = P.RAIZ_MOD / "resultados"
# Valores por defecto; main() los reemplaza con config/evaluacion.yaml (+ --set) mediante configurar().
L = 28            # rezagos usados
DIAS_CALIB = 56   # validación interna para calibrar el cuantil 0.9
TAU = 0.9
ALPHA = 0.1      # regularizacion L2 del PoissonRegressor (se elige en la mini-busqueda)
GRID_ALPHA = [0.001, 0.01, 0.03, 0.1, 0.3, 1.0]
GRID_L = [14, 28]
MAX_ITER = 500
MIN_FILAS = 30
MIN_RAZONES = 30
ORIGEN_NAIVE0 = 13


def configurar(cfg):
    """Fija los parámetros de las referencias desde config/evaluacion.yaml (cfg completo)."""
    global L, DIAS_CALIB, TAU, ALPHA, GRID_ALPHA, GRID_L, MAX_ITER, MIN_FILAS, MIN_RAZONES, ORIGEN_NAIVE0
    r = cfg["referencias"]
    L, DIAS_CALIB, TAU, ALPHA = int(r["L"]), int(r["dias_calib"]), float(cfg["tau"]), float(r["alpha"])
    GRID_ALPHA, GRID_L = list(r["grid_alpha"]), list(r["grid_L"])
    MAX_ITER, MIN_FILAS, MIN_RAZONES, ORIGEN_NAIVE0 = (int(r["max_iter"]), int(r["min_filas_ajuste"]),
                                                       int(r["min_razones_factor"]), int(r["primer_origen_naive"]))
# Modelo (b): PoissonRegressor (enlace log, deviance Poisson) sobre pasajeros escalados por la
# media de la ruta. Se elige sobre Ridge-log1p porque pronostica la media (no una mediana
# sesgada tras expm1), respeta no-negatividad y es la misma familia de la pérdida de las redes.


# ---------------------------------------------------------------- naive estacional
def pred_naive(Y, fechas, t, h_max=30):
    """ŷ_{T+h} (rutas, h_max): mismo día de la semana de la última semana completa confiable <= T."""
    R, _ = Y.shape
    out = np.full((R, h_max), np.nan)
    dow = fechas.day_of_week.values
    for r in range(R):
        e = t
        while e >= 6 and np.isnan(Y[r, e - 6:e + 1]).any():
            e -= 1
        if e < 6:
            continue
        ult = {dow[k]: Y[r, k] for k in range(e - 6, e + 1)}
        for h in range(1, h_max + 1):
            out[r, h - 1] = ult[(dow[t] + h) % 7]
    return out


def factor_q90_naive(Y, fechas, t_fin, H=30):
    """Cuantil 0.9 por ruta del cociente y/ŷ al simular el naive en orígenes (domingos) del entrenamiento."""
    R = Y.shape[0]
    razones = [[] for _ in range(R)]
    for t in range(ORIGEN_NAIVE0, t_fin - H + 1):
        if fechas[t].day_of_week != 6:
            continue
        p = pred_naive(Y, fechas, t, H)
        y = Y[:, t + 1:t + H + 1]
        for r in range(R):
            m = ~np.isnan(y[r]) & ~np.isnan(p[r]) & (p[r] > 0)
            razones[r].extend((y[r][m] / p[r][m]).tolist())
    return _factores(razones)


def _factores(razones):
    """Cuantil 0.9 por ruta (>=1); si hay pocas razones usa el agregado de todas las rutas."""
    todos = np.concatenate([np.array(x) for x in razones if len(x)])
    glob = np.quantile(todos, TAU)
    f = [max(1.0, np.quantile(x, TAU)) if len(x) >= MIN_RAZONES else max(1.0, glob) for x in razones]
    return np.array(f)


# ---------------------------------------------------------------- regresión Poisson global
def imputar_causal(Y, escala):
    """Cada NaN se reemplaza por el valor imputado 7 días antes (causal); al inicio, por la media de ruta."""
    imp = np.empty_like(Y)
    for i in range(Y.shape[1]):
        malo = np.isnan(Y[:, i])
        previo = imp[:, i - 7] if i >= 7 else escala
        imp[:, i] = np.where(malo, previo, Y[:, i])
    return imp


def features(imp_esc, cal, r_idx, t_idx, h, n_rutas):
    """Matriz de entrada: log1p de 28 rezagos escalados + calendario del día objetivo + one-hot de ruta."""
    cols = t_idx[:, None] + np.arange(-L + 1, 1)[None, :]
    lags = np.log1p(imp_esc[r_idx[:, None], cols])
    calx = cal[t_idx + h]
    oh = np.eye(n_rutas)[r_idx]
    return np.hstack([lags, calx, oh])


def ajustar_poisson(Y, imp_esc, esc, cal, j_max, H=30):
    """Un PoissonRegressor por horizonte, con objetivos hasta el índice j_max (inclusive)."""
    R, N = Y.shape
    modelos = {}
    for h in range(1, H + 1):
        j = np.arange(L - 1 + h, j_max + 1)
        rr, jj = np.meshgrid(np.arange(R), j, indexing="ij")
        rr, jj = rr.ravel(), jj.ravel()
        ok = ~np.isnan(Y[rr, jj])
        rr, jj = rr[ok], jj[ok]
        if len(rr) < MIN_FILAS:
            continue
        X = features(imp_esc, cal, rr, jj - h, h, R)
        y = Y[rr, jj] / esc[rr]
        m = make_pipeline(StandardScaler(), PoissonRegressor(alpha=ALPHA, max_iter=MAX_ITER))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(X, y)
        modelos[h] = m
    return modelos


def predecir_poisson(modelos, imp_esc, esc, cal, t, H=30):
    R = imp_esc.shape[0]
    out = np.full((R, H), np.nan)
    r_idx = np.arange(R)
    for h, m in modelos.items():
        X = features(imp_esc, cal, r_idx, np.full(R, t), h, R)
        out[:, h - 1] = m.predict(X) * esc
    return out


def factor_q90_poisson(Y, imp_esc, esc, cal, t0, H=30):
    """Cuantil 0.9 por ruta de y/ŷ en validación interna (últimos DIAS_CALIB días, modelo ajustado antes)."""
    j_corte = t0 - DIAS_CALIB
    modelos = ajustar_poisson(Y, imp_esc, esc, cal, j_corte, H)
    R = Y.shape[0]
    razones = [[] for _ in range(R)]
    for h, m in modelos.items():
        for j in range(j_corte + 1, t0 + 1):
            t = j - h
            if t < L - 1:
                continue
            X = features(imp_esc, cal, np.arange(R), np.full(R, t), h, R)
            p = m.predict(X) * esc
            for r in range(R):
                if not np.isnan(Y[r, j]) and p[r] > 0:
                    razones[r].append(Y[r, j] / p[r])
    return _factores(razones)


# ---------------------------------------------------------------- orquestación
def evaluar_bloque(Y, rutas, fechas, cal, orig, H=30):
    """Predice con ambos modelos todos los orígenes del bloque. Devuelve (DataFrame pred, escalas)."""
    t0 = int(fechas.get_loc(orig.min()))
    Ytr = Y.copy()
    Ytr[:, t0 + 1:] = np.nan  # solo información <= primer origen para ajustar/calibrar
    esc = np.nanmean(Ytr, axis=1)
    escalas = pd.Series(M.escala_naive(Ytr[:, :t0 + 1]), index=rutas)

    f_naive = factor_q90_naive(Ytr, fechas, t0, H)
    imp = imputar_causal(Y, esc)       # causal: imp[:, i] solo usa datos <= i
    imp_esc = imp / esc[:, None]
    modelos = ajustar_poisson(Ytr, imp_esc, esc, cal, t0, H)
    f_pois = factor_q90_poisson(Ytr, imp_esc, esc, cal, t0, H)
    print(f"  factores q90 naive: {np.round(f_naive, 2)}\n  factores q90 poisson: {np.round(f_pois, 2)}")

    filas = []
    for o in orig:
        t = int(fechas.get_loc(o))
        preds = {"naive_estacional": (pred_naive(Y, fechas, t, H), f_naive),
                 "regresion_poisson": (predecir_poisson(modelos, imp_esc, esc, cal, t, H), f_pois)}
        for nombre, (mu, f) in preds.items():
            q = mu * f[:, None]
            for h in range(1, H + 1):
                j = t + h
                filas.append(pd.DataFrame({
                    "modelo": nombre, "ruta_id": rutas, "origen": o, "fecha": fechas[j], "h": h,
                    "y": Y[:, j], "mu": mu[:, h - 1], "q90": q[:, h - 1]}))
    return pd.concat(filas, ignore_index=True), escalas


def buscar_poisson(Y, rutas, fechas, cal, o_val, evalset, H=30):
    """Mini-busqueda justa de la regresion Poisson: alpha x n_rezagos sobre los MISMOS origenes de validacion
    (mismo objetivo que las redes: MAE h1-30 en rutas de evaluacion). Devuelve DataFrame y deja ALPHA/L
    globales en la mejor configuracion."""
    global ALPHA, L
    t0 = int(fechas.get_loc(o_val.min()))
    Ytr = Y.copy()
    Ytr[:, t0 + 1:] = np.nan
    esc = np.nanmean(Ytr, axis=1)
    imp_esc = imputar_causal(Y, esc) / esc[:, None]
    ev = np.array([r in evalset for r in rutas])
    filas = []
    ts_all = time.time()
    for l_ in GRID_L:
        for al in GRID_ALPHA:
            L, ALPHA = l_, al
            t1 = time.time()
            modelos = ajustar_poisson(Ytr, imp_esc, esc, cal, t0, H)
            err = []
            for o in o_val:
                t = int(fechas.get_loc(o))
                mu = predecir_poisson(modelos, imp_esc, esc, cal, t, H)
                y = Y[:, t + 1:t + H + 1]
                err.append(np.abs(y - mu)[ev])
            filas.append(dict(n_rezagos=l_, alpha=al, MAE_validacion=float(np.nanmean(np.concatenate(err))),
                              tiempo_s=round(time.time() - t1, 1)))
    df = pd.DataFrame(filas)
    mejor = df.loc[df["MAE_validacion"].idxmin()]
    L, ALPHA = int(mejor["n_rezagos"]), float(mejor["alpha"])
    df["mejor"] = (df["n_rezagos"] == L) & (df["alpha"] == ALPHA)
    df["n_configuraciones"] = len(df)
    df["tiempo_total_s"] = round(time.time() - ts_all, 1)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rutas_entrenamiento", choices=["todas", "evaluacion"], default=None)
    C.anadir_args_comunes(ap)
    a = ap.parse_args()
    cfg = C.cargar_configs("referencias", a.set, None, P.RAIZ_MOD, a.config)["evaluacion"]
    configurar(cfg)
    modo = a.rutas_entrenamiento or cfg.get("referencias", {}).get("rutas_entrenamiento", "todas")
    sufijo = a.sufijo if a.sufijo is not None else ("" if modo == "todas" else "_evalsolo")
    if a.sufijo is None and a.set:
        sufijo += "_mod"  # modificación en vivo: no sobreescribe los resultados finales
    H = cfg["horizonte"]
    bloques = [tuple(b) for b in cfg["bloques_horizonte"]]
    s = P.cargar_series()
    rutas, fechas, Y = P.matriz_pasajeros(s)
    meta = pd.read_parquet(P.RAIZ_MOD / "data" / "processed" / "rutas.parquet")
    evalset = set(meta.loc[meta["evaluar"], "ruta_id"]) if "evaluar" in meta else set(rutas)
    if modo == "evaluacion":
        keep = [i for i, r in enumerate(rutas) if r in evalset]
        rutas, Y = [rutas[i] for i in keep], Y[keep]
    print(f"Modo rutas_entrenamiento={modo}: {len(rutas)} rutas de ajuste, {len(evalset)} de evaluacion")
    cal = calendario(fechas).to_numpy(dtype=float)
    o_val, o_pru = P.origenes(s, "validacion", cfg), P.origenes(s, "prueba", cfg)
    print("Orígenes validación:", [str(x.date()) for x in o_val])
    print("Orígenes prueba:", [str(x.date()) for x in o_pru])

    if cfg["referencias"]["buscar"]:
        bus = buscar_poisson(Y, rutas, fechas, cal, o_val, evalset, H)
    else:
        bus = pd.DataFrame([dict(n_rezagos=L, alpha=ALPHA, MAE_validacion=np.nan, tiempo_s=0.0, mejor=True,
                                 n_configuraciones=1, tiempo_total_s=0.0)])
    RES.mkdir(exist_ok=True)
    bus.to_csv(RES / f"busqueda_referencias{sufijo}.csv", index=False, float_format="%.4f")
    print(f"Mini-busqueda Poisson: {len(bus)} configuraciones en {bus['tiempo_total_s'].iloc[0]} s; "
          f"mejor n_rezagos={L}, alpha={ALPHA}")
    preds, mets = [], []
    for nombre, orig in (("validacion", o_val), ("prueba", o_pru)):
        print(f"[{nombre}] {len(orig)} orígenes")
        p, escalas = evaluar_bloque(Y, rutas, fechas, cal, orig, H)
        p = p[p["ruta_id"].isin(evalset)]  # se reporta solo sobre rutas de evaluacion
        preds.append(p)
        m = M.resumen_por_horizonte(p, escalas, bloques, cfg["tau"])
        m.insert(0, "particion", nombre)
        mets.append(m)
    pred = pd.concat(preds, ignore_index=True)
    met = pd.concat(mets, ignore_index=True)
    RES.mkdir(exist_ok=True)
    pred.to_parquet(RES / f"pred_referencias{sufijo}.parquet", index=False)
    met.to_csv(RES / f"metricas_referencias{sufijo}.csv", index=False, float_format="%.4f")

    pd.set_option("display.width", 200)
    tab = met[met["ruta_id"] == "TODAS"].drop(columns="ruta_id")
    print("\nMétricas agregadas (todas las rutas):")
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
