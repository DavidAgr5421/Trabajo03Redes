"""Búsqueda de hiperparámetros con Optuna TPE (comparación justa entre CNN y Transfer Learning).

Mismo presupuesto (n_trials), misma semilla de sampler (0), mismo objetivo (val_f1_macro)
y mismas particiones sin fuga.

Uso: python modulo2_conduccion/src/busqueda.py --familia transfer|cnn|ambas [--trials 12]
"""
import argparse
import sys
import time
from pathlib import Path

import optuna
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun_m2 as C  # noqa: E402
import datos_imagen as D  # noqa: E402
import entrenar as E  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)


def buscar_familia(familia: str, cfg_datos: dict, cfg_modelos: dict, n_trials: int, raiz: Path):
    cfg_comun = cfg_modelos["comun"]
    semilla = int(cfg_comun["semilla_busqueda"])
    max_ep = int(cfg_comun["max_epocas_busqueda"])
    nw = int(cfg_comun.get("num_workers", 4))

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
        if familia == "cnn":
            cfg = {
                "canales_base": trial.suggest_categorical("canales_base", [16, 24, 32]),
                "n_bloques": trial.suggest_categorical("n_bloques", [3, 4]),
                "dropout": trial.suggest_float("dropout", 0.1, 0.5),
                "lr": trial.suggest_float("lr", 2e-4, 3e-3, log=True),
                "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
                "batch_size": trial.suggest_categorical("batch_size", [32, 64]),
                "optimizador": "adamw",
                "aug_strength": trial.suggest_categorical("aug_strength", ["light", "medium", "strong"]),
                "label_smoothing": trial.suggest_categorical("label_smoothing", [0.0, 0.05]),
            }
        else:  # transfer
            cfg = {
                "backbone": trial.suggest_categorical("backbone", ["resnet18", "mobilenet_v3_small", "efficientnet_b0"]),
                "unfreeze_blocks": trial.suggest_categorical("unfreeze_blocks", [1, 2, -1]),
                "dropout": trial.suggest_float("dropout", 0.1, 0.5),
                "lr_head": trial.suggest_float("lr_head", 2e-4, 3e-3, log=True),
                "lr_backbone": trial.suggest_float("lr_backbone", 2e-5, 3e-4, log=True),
                "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
                "batch_size": trial.suggest_categorical("batch_size", [32, 64]),
                "optimizador": "adamw",
                "aug_strength": trial.suggest_categorical("aug_strength", ["light", "medium", "strong"]),
                "label_smoothing": trial.suggest_categorical("label_smoothing", [0.0, 0.05, 0.1]),
            }

        loaders = get_loaders(cfg["batch_size"], cfg["aug_strength"])
        res, _ = E.entrenar_una_corrida(
            familia=familia,
            cfg_modelo=cfg,
            cfg_datos=cfg_datos,
            cfg_comun=cfg_comun,
            semilla=semilla,
            max_epocas=max_ep,
            guardar_dir=None,
            evaluar_test=False,
            loaders=loaders,
        )
        fila = {"trial": trial.number, **cfg, "val_f1_macro": res["val_f1_macro"],
                "val_acc": res["val_acc"], "mejor_epoca": res["mejor_epoca"],
                "parametros_entrenables": res["parametros_entrenables"],
                "tiempo_s": res["tiempo_s"]}
        filas.append(fila)
        print(f"  [{familia}] trial {trial.number+1}/{n_trials}: val_f1={res['val_f1_macro']:.4f} "
              f"val_acc={res['val_acc']:.4f} ({res['tiempo_s']:.1f}s)")
        return res["val_f1_macro"]

    sampler = optuna.samplers.TPESampler(seed=semilla)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    tiempo_total = round(time.time() - t_all, 2)
    df = pd.DataFrame(filas)
    df["mejor"] = df["trial"] == study.best_trial.number
    df["tiempo_total_busqueda_s"] = tiempo_total

    res_dir = raiz / "resultados"
    res_dir.mkdir(exist_ok=True)
    df.to_csv(res_dir / f"busqueda_{familia}.csv", index=False)

    mejor_cfg = dict(df.loc[df["mejor"]].iloc[0].to_dict())
    for k in ["trial", "val_f1_macro", "val_acc", "mejor_epoca", "parametros_entrenables",
              "tiempo_s", "mejor", "tiempo_total_busqueda_s"]:
        mejor_cfg.pop(k, None)
    # Convertir tipos numpy a python nativos
    for k, v in list(mejor_cfg.items()):
        if hasattr(v, "item"):
            mejor_cfg[k] = v.item()
    C.guardar_yaml(mejor_cfg, raiz / "config" / f"mejor_{familia}.yaml")
    print(f"[{familia}] Búsqueda terminada en {tiempo_total:.1f}s. Mejor val_f1={study.best_value:.4f}: {mejor_cfg}")
    return df, mejor_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--familia", choices=["cnn", "transfer", "ambas"], default="ambas")
    ap.add_argument("--trials", type=int, default=None)
    ap.add_argument("--raiz", default=str(C.RAIZ_MOD))
    args = ap.parse_args()
    raiz = Path(args.raiz)
    cfg_datos, cfg_modelos, _ = C.cargar_configs(raiz)
    n_trials = args.trials or int(cfg_modelos["comun"]["n_trials"])
    fams = ["cnn", "transfer"] if args.familia == "ambas" else [args.familia]
    for fam in fams:
        buscar_familia(fam, cfg_datos, cfg_modelos, n_trials, raiz)


if __name__ == "__main__":
    main()
