"""Busqueda de hiperparametros (Optuna, sampler TPE con semilla fija) para la familia mlp o rnn.

Por que TPE y no grid: el espacio mezcla 13 dimensiones (categoricas, enteras y continuas en escala log);
una malla completa tendria cientos de miles de puntos y, con un presupuesto fijo de ~40 entrenamientos,
la busqueda aleatoria/TPE explora mejor las dimensiones que realmente importan (Bergstra y Bengio 2012);
el Tree-structured Parzen Estimator modela p(x|bueno) y p(x|malo) y concentra las pruebas en regiones
prometedoras con costo despreciable (Bergstra et al., 2011, "Algorithms for Hyper-Parameter
Optimization"; implementacion de Optuna: Akiba et al., 2019). El presupuesto (n_trials) se registra y se
da el mismo orden de magnitud de busqueda a la regresion Poisson de referencia (referencias.py).

Objetivo: MAE medio sobre los origenes del bloque VALIDACION (rutas de evaluacion, h1-30) de la red
entrenada con el protocolo de validacion (parada temprana interna, corte = primer origen de validacion).
Se registran pinball y cobertura q90 como atributos (no entran en el objetivo). La prueba NO se usa.

Salidas: resultados/busqueda_<familia>.csv (todas las trials) y config/mejor_<familia>.yaml.
El espacio de búsqueda, n_trials y el sampler están en config/busqueda.yaml (cámbielos con --set).
Uso: python modulo1_demanda/src/busqueda.py --familia mlp|rnn [--n_trials 40] [--demo] [--set k=v ...] [--sufijo _x]
(--demo: demo.n_trials y demo.max_epocas de config/demo.yaml; salida resultados/busqueda_<fam>_demo.csv y
resultados/mejor_<fam>_demo.yaml, sin tocar config/mejor_<familia>.yaml ni los resultados finales)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import datos_red as dr  # noqa: E402
import comun_parteB as C  # noqa: E402
import entrenar as en  # noqa: E402
import metricas as M  # noqa: E402
import particiones as P  # noqa: E402

BASE = P.RAIZ_MOD


def _sugerir(trial, nombre, e):
    """Una dimensión del espacio (config/busqueda.yaml -> espacio.<grupo>.<param>)."""
    t = e["tipo"]
    if t == "categorical":
        return trial.suggest_categorical(nombre, list(e["valores"]))
    if t == "int":
        return trial.suggest_int(nombre, int(e["bajo"]), int(e["alto"]))
    if t == "float":
        return trial.suggest_float(nombre, float(e["bajo"]), float(e["alto"]), log=bool(e.get("log", False)))
    raise ValueError(f"espacio.{nombre}.tipo debe ser categorical | int | float (recibido {t!r})")


def muestrear(trial, familia, base_cfg, bus):
    """Muestrea una configuración según el espacio de `bus` (config/busqueda.yaml). Orden: ventana, familia,
    entrenamiento (conserva la reproducibilidad del TPE de la versión con espacio fijo en código)."""
    cfg = dict(base_cfg)
    esp = bus["espacio"]
    for grupo in ("ventana", familia, "entrenamiento"):
        for nombre, e in (esp.get(grupo) or {}).items():
            cfg[nombre] = _sugerir(trial, nombre, e)
    cfg.update(bus.get("fijos") or {})
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--familia", choices=["mlp", "rnn"], required=True)
    ap.add_argument("--n_trials", type=int, default=None, help="defecto: busqueda.yaml -> n_trials")
    ap.add_argument("--semilla", type=int, default=None,
                    help="semilla del sampler (y de las redes); defecto: busqueda.yaml -> semilla_sampler")
    ap.add_argument("--demo", action="store_true")
    C.anadir_args_comunes(ap)
    a = ap.parse_args(argv)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    cfgs = C.cargar_configs("busqueda", a.set, a.familia, BASE, a.config)
    bus = cfgs["busqueda"]
    demo = C.leer_yaml(BASE / "config" / "demo.yaml")["demo"]
    n_trials = a.n_trials or (demo["n_trials"] if a.demo else bus["n_trials"])
    semilla = a.semilla if a.semilla is not None else bus["semilla_sampler"]
    suf = a.sufijo if a.sufijo is not None else (demo["sufijo"] if a.demo else ("_mod" if a.set else ""))
    base_cfg = en.sincronizar_H(cfgs["redes"], a.set)
    base_cfg["semilla"] = semilla
    if a.demo and not any(x.split("=", 1)[0].strip() == "max_epocas" for x in a.set):
        base_cfg["max_epocas"] = demo["max_epocas"]
    series = pd.read_parquet(P.SERIES)
    rev = en.rutas_evaluacion(P.SERIES)
    orig = P.origenes(series, "validacion", verbose=False)
    esc = en.escalas_mase(series, orig.min())
    registro = []

    def objetivo(trial):
        cfg = muestrear(trial, a.familia, base_cfg, bus)
        t0 = time.time()
        modelo, info, panel = en.entrenar_validacion(cfg, series, rev, orig)
        pred = en.predecir(modelo, dr.ejemplos_en_origenes(panel, cfg["L"], orig), en.etiqueta_modelo(cfg))
        d = pred.dropna(subset=["y"])
        mae = M.mae(d["y"], d["mu"])
        if not np.isfinite(mae):
            raise optuna.TrialPruned()
        trial.set_user_attr("pinball", M.pinball(d["y"], d["q90"], cfg["tau"]))
        trial.set_user_attr("cobertura", M.cobertura(d["y"], d["q90"]))
        trial.set_user_attr("mejor_epoca", info["mejor_epoca"])
        trial.set_user_attr("n_parametros", info["n_parametros"])
        trial.set_user_attr("tiempo_s", time.time() - t0)
        registro.append(cfg)
        print(f"trial {trial.number:3d} MAE {mae:8.1f} cob {trial.user_attrs['cobertura']:.2f} "
              f"ep {info['mejor_epoca']:2d} {time.time() - t0:5.1f}s", flush=True)
        return mae

    t0 = time.time()
    Sampler = {"tpe": optuna.samplers.TPESampler, "random": optuna.samplers.RandomSampler}[bus["sampler"]]
    estudio = optuna.create_study(direction="minimize", sampler=Sampler(seed=semilla))
    estudio.optimize(objetivo, n_trials=n_trials, catch=(RuntimeError, ValueError))
    total = time.time() - t0

    filas = []
    for t in estudio.trials:
        if t.state.name != "COMPLETE":
            continue
        filas.append({"trial": t.number, **t.params, "MAE": t.value, **t.user_attrs})
    df = pd.DataFrame(filas).sort_values("MAE")
    (BASE / "resultados").mkdir(exist_ok=True)
    df.to_csv(BASE / "resultados" / f"busqueda_{a.familia}{suf}.csv", index=False, float_format="%.5g")
    mejor = estudio.best_trial
    cfg_mejor = muestrear(optuna.trial.FixedTrial(mejor.params), a.familia, base_cfg, bus)
    cfg_mejor["tipo"] = a.familia
    cfg_mejor["busqueda"] = {"n_trials": n_trials, "tiempo_total_s": round(total, 1), "MAE_validacion": mejor.value,
                             "semilla_sampler": semilla}
    plantilla = BASE / "config" / f"mejor_{a.familia}.yaml"
    destino = plantilla if not suf else BASE / "resultados" / f"mejor_{a.familia}{suf}.yaml"
    C.escribir_yaml_comentado(destino, cfg_mejor, plantilla)
    print(f"Configuración guardada en {destino}")
    print(f"\nMejor trial {mejor.number}: MAE validacion {mejor.value:.1f}\n{mejor.params}")
    print(f"Busqueda {a.familia}: {len(filas)} trials completos en {total:.0f} s")


if __name__ == "__main__":
    main()
