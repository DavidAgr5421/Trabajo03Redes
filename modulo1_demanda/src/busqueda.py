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
Uso: python modulo1_demanda/src/busqueda.py --familia mlp|rnn --n_trials 40 [--set k=v ...]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import datos_red as dr  # noqa: E402
import entrenar as en  # noqa: E402
import metricas as M  # noqa: E402
import particiones as P  # noqa: E402

BASE = P.RAIZ_MOD


def muestrear(trial, familia, base_cfg):
    cfg = dict(base_cfg)
    cfg["L"] = trial.suggest_categorical("L", [14, 21, 28, 42])
    if familia == "mlp":
        cfg["capas"] = trial.suggest_int("capas", 1, 3)
        cfg["unidades"] = trial.suggest_categorical("unidades", [32, 64, 128, 256])
    else:
        cfg["cell"] = trial.suggest_categorical("cell", ["lstm", "gru"])
        cfg["capas"] = trial.suggest_int("capas", 1, 3)
        cfg["unidades"] = trial.suggest_categorical("unidades", [32, 64, 128])
        cfg["capas_densas"] = trial.suggest_int("capas_densas", 1, 2)
        cfg["unidades_densas"] = trial.suggest_categorical("unidades_densas", [32, 64, 128, 256])
    cfg["dropout"] = trial.suggest_float("dropout", 0.0, 0.5)
    cfg["weight_decay"] = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    cfg["lr"] = trial.suggest_float("lr", 1e-4, 3e-3, log=True)
    cfg["batch_size"] = trial.suggest_categorical("batch_size", [64, 128, 256])
    cfg["perdida"] = trial.suggest_categorical("perdida", ["poisson", "negbin"])
    cfg["salida"] = trial.suggest_categorical("salida", ["relativa", "absoluta"])
    cfg["base"] = trial.suggest_categorical("base", ["semana", "media4"])
    cfg["lambda_cuantil"] = trial.suggest_float("lambda_cuantil", 0.3, 3.0)
    cfg["dim_embedding_ruta"] = trial.suggest_categorical("dim_embedding_ruta", [4, 8, 16])
    cfg["rutas_entrenamiento"] = "todas"
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--familia", choices=["mlp", "rnn"], required=True)
    ap.add_argument("--n_trials", type=int, default=40)
    ap.add_argument("--semilla", type=int, default=0, help="semilla del sampler TPE (y de las redes)")
    ap.add_argument("--set", action="append", default=[], metavar="clave=valor")
    a = ap.parse_args(argv)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    base_cfg = en.cargar_cfg(a.familia, a.set)
    base_cfg["semilla"] = a.semilla
    series = pd.read_parquet(P.SERIES)
    rev = en.rutas_evaluacion(P.SERIES)
    orig = P.origenes(series, "validacion", verbose=False)
    esc = en.escalas_mase(series, orig.min())
    registro = []

    def objetivo(trial):
        cfg = muestrear(trial, a.familia, base_cfg)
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
    estudio = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=a.semilla))
    estudio.optimize(objetivo, n_trials=a.n_trials, catch=(RuntimeError, ValueError))
    total = time.time() - t0

    filas = []
    for t in estudio.trials:
        if t.state.name != "COMPLETE":
            continue
        filas.append({"trial": t.number, **t.params, "MAE": t.value, **t.user_attrs})
    df = pd.DataFrame(filas).sort_values("MAE")
    (BASE / "resultados").mkdir(exist_ok=True)
    df.to_csv(BASE / "resultados" / f"busqueda_{a.familia}.csv", index=False, float_format="%.5g")
    mejor = estudio.best_trial
    cfg_mejor = muestrear(optuna.trial.FixedTrial(mejor.params), a.familia, base_cfg)
    cfg_mejor["tipo"] = a.familia
    cfg_mejor["busqueda"] = {"n_trials": a.n_trials, "tiempo_total_s": round(total, 1), "MAE_validacion": mejor.value,
                             "semilla_sampler": a.semilla}
    with open(BASE / "config" / f"mejor_{a.familia}.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg_mejor, f, sort_keys=False, allow_unicode=True)
    print(f"\nMejor trial {mejor.number}: MAE validacion {mejor.value:.1f}\n{mejor.params}")
    print(f"Busqueda {a.familia}: {len(filas)} trials completos en {total:.0f} s")


if __name__ == "__main__":
    main()
