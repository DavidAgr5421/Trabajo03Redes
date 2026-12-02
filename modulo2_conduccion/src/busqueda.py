"""Búsqueda de hiperparámetros con Optuna TPE (comparación justa entre CNN y Transfer Learning).

Mismo presupuesto (n_trials), misma semilla de sampler (0), mismo objetivo (val_f1_macro)
y mismas particiones sin fuga. Los espacios de búsqueda están en config/modelos.yaml (busqueda:).

Uso:
  python modulo2_conduccion/src/busqueda.py --familia transfer|cnn|ambas [--trials 12] [--demo]
         [--set clave=valor ...] [--config otro.yaml]
Sin imágenes (modo cabeza) solo se busca sobre la cabeza del Transfer con las características guardadas.
"""
import argparse
import sys
import time
from pathlib import Path

import optuna
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import caracteristicas as K  # noqa: E402
import comun_m2 as C  # noqa: E402
import datos_imagen as D  # noqa: E402
import entrenar as E  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Hiperparámetros que afectan a la cabeza densa (modo "cabeza": backbone congelado y sin aumentos)
CLAVES_CABEZA = {"dropout", "lr_head", "weight_decay", "batch_size", "label_smoothing", "optimizador",
                 "unidades_cabeza", "dropout2_factor"}


def modo_entrenamiento(cfg) -> str:
    """'imagenes' o 'cabeza' según comun.modo_entrenamiento y la disponibilidad de imágenes."""
    modo = C.elegir(str(cfg["modelos"]["comun"].get("modo_entrenamiento", "auto")),
                    ("auto", "imagenes", "cabeza"), "modo_entrenamiento")
    if modo == "auto":
        return "imagenes" if cfg["_hay_imagenes"] else "cabeza"
    if modo == "imagenes" and not cfg["_hay_imagenes"]:
        raise SystemExit("ERROR: modo_entrenamiento=imagenes pero no hay imágenes en esta máquina "
                         "(data/raw o data/processed/images_256). Usa --set modo_entrenamiento=cabeza o auto.")
    return modo


def sugerir(trial, nombre, spec):
    """Traduce una especificación del YAML a una sugerencia de Optuna."""
    if isinstance(spec, dict) and "valores" in spec:
        return trial.suggest_categorical(nombre, list(spec["valores"]))
    if isinstance(spec, dict):
        bajo, alto, log = spec["bajo"], spec["alto"], bool(spec.get("log", False))
        if spec.get("entero"):
            return trial.suggest_int(nombre, int(bajo), int(alto), log=log)
        return trial.suggest_float(nombre, float(bajo), float(alto), log=log)
    if isinstance(spec, list):
        return trial.suggest_categorical(nombre, spec)
    return spec  # valor fijo


def buscar_familia(familia: str, cfg: dict, n_trials: int, raiz: Path, demo: bool = False, modo: str = "imagenes"):
    cfg_datos, cfg_modelos = cfg["datos"], cfg["modelos"]
    cfg_comun = cfg_modelos["comun"]
    semilla = int(cfg_comun["semilla_busqueda"])
    max_ep = int(cfg_comun["max_epocas_busqueda"])
    nw = int(cfg_comun.get("num_workers", 0))
    espacio = cfg_modelos["busqueda"][familia]
    base = dict(cfg[familia])
    feats = K.cargar(cfg_datos, raiz, demo=demo) if modo == "cabeza" else None

    # Cachear dataloaders por (batch_size, aug_strength) para no recrearlos innecesariamente
    cache_dl = {}

    def get_loaders(bs, aug):
        key = (bs, aug)
        if key not in cache_dl:
            cache_dl[key] = D.crear_dataloaders(cfg_datos, batch_size=bs, aug_strength=aug, num_workers=nw)
        return cache_dl[key]

    filas = []
    t_all = time.time()

    def objective(trial: optuna.Trial):
        cfg_t = {}
        for nombre, spec in espacio.items():
            if modo == "cabeza" and nombre not in CLAVES_CABEZA:
                cfg_t[nombre] = base.get(nombre)   # no aplica sin imágenes: se deja el valor base
            else:
                cfg_t[nombre] = sugerir(trial, nombre, spec)
        cfg_train = {**base, **cfg_t}

        if modo == "cabeza":
            res, _ = E.entrenar_cabeza(cfg_train, cfg_datos, cfg_comun, feats, semilla=semilla,
                                       max_epocas=max_ep, guardar_dir=None, evaluar_test=False)
        else:
            res, _ = E.entrenar_una_corrida(
                familia=familia, cfg_modelo=cfg_train, cfg_datos=cfg_datos, cfg_comun=cfg_comun,
                semilla=semilla, max_epocas=max_ep, guardar_dir=None, evaluar_test=False,
                loaders=get_loaders(int(cfg_train["batch_size"]), cfg_train["aug_strength"]),
            )
        fila = {"trial": trial.number, **cfg_t, "val_f1_macro": res["val_f1_macro"],
                "val_acc": res["val_acc"], "mejor_epoca": res["mejor_epoca"],
                "parametros_entrenables": res["parametros_entrenables"],
                "tiempo_s": res["tiempo_s"]}
        filas.append(fila)
        print(f"  [{familia}/{modo}] trial {trial.number+1}/{n_trials}: val_f1={res['val_f1_macro']:.4f} "
              f"val_acc={res['val_acc']:.4f} ({res['tiempo_s']:.1f}s)  "
              + " ".join(f"{k}={cfg_t[k]:.4g}" for k in ("dropout", "lr", "lr_head", "weight_decay", "label_smoothing")
                         if isinstance(cfg_t.get(k), float)),
              flush=True)
        return res["val_f1_macro"]

    nombre_sampler = C.elegir(str(cfg_modelos["busqueda"].get("sampler", "tpe")), ("tpe", "random"), "sampler")
    sampler = (optuna.samplers.TPESampler(seed=semilla) if nombre_sampler == "tpe"
               else optuna.samplers.RandomSampler(seed=semilla))
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    tiempo_total = round(time.time() - t_all, 2)
    df = pd.DataFrame(filas)
    df["mejor"] = df["trial"] == study.best_trial.number
    df["tiempo_total_busqueda_s"] = tiempo_total

    res_dir = C.dir_salida(raiz, "resultados", demo)
    df.to_csv(res_dir / f"busqueda_{familia}.csv", index=False)

    mejor_cfg = dict(df.loc[df["mejor"]].iloc[0].to_dict())
    for k in ["trial", "val_f1_macro", "val_acc", "mejor_epoca", "parametros_entrenables",
              "tiempo_s", "mejor", "tiempo_total_busqueda_s"]:
        mejor_cfg.pop(k, None)
    # Convertir tipos numpy a python nativos
    for k, v in list(mejor_cfg.items()):
        if hasattr(v, "item"):
            mejor_cfg[k] = v.item()
    destino = (res_dir / f"mejor_{familia}.yaml") if demo else (Path(raiz) / "config" / f"mejor_{familia}.yaml")
    encabezado = (f"Mejor configuracion de {familia} encontrada por Optuna ({'DEMO, modo ' + modo if demo else 'busqueda completa'}).\n"
                  f"Sobrescribe los valores base de modelos.yaml; ver modelos.yaml para el significado de cada clave.\n"
                  f"Cambio sin editar codigo: --set {familia}.<clave>=<valor> (p. ej. --set {familia}.dropout=0.4)")
    C.guardar_yaml(mejor_cfg, destino, encabezado)
    print(f"[{familia}] Búsqueda terminada en {tiempo_total:.1f}s. Mejor val_f1={study.best_value:.4f}: {mejor_cfg}")
    return df, mejor_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--familia", choices=["cnn", "transfer", "ambas"], default="ambas")
    ap.add_argument("--trials", type=int, default=None, help="Equivale a --set n_trials=N")
    C.agregar_args_cfg(ap)
    args = ap.parse_args()
    fams = ["cnn", "transfer"] if args.familia == "ambas" else [args.familia]
    sets = list(args.set) + ([f"modelos.comun.n_trials={args.trials}"] if args.trials else [])
    args.set = sets
    cfg = C.cfg_desde_args(args, familias=fams)
    modo = modo_entrenamiento(cfg)
    n_trials = int(cfg["modelos"]["comun"]["n_trials"])
    print(f"Modo de entrenamiento: {modo} | trials={n_trials} | demo={args.demo}")
    for fam in fams:
        if modo == "cabeza" and fam == "cnn":
            print("[cnn] Se omite: sin imágenes no se puede entrenar la CNN (se usan los resultados finales guardados).")
            continue
        buscar_familia(fam, cfg, n_trials, Path(args.raiz), demo=args.demo, modo=modo)


if __name__ == "__main__":
    main()
