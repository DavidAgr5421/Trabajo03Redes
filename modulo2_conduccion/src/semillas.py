"""Entrenamiento de N semillas distintas para CNN desde cero y Transfer Learning.

Cumple la regla de comparación justa: mismas particiones, misma configuración final
de Optuna, semillas consecutivas y registro completo de tiempos y métricas.

Uso:
  python modulo2_conduccion/src/semillas.py --familia transfer|cnn|ambas [--n-semillas 30] [--demo]
         [--set clave=valor ...]      p. ej. --set transfer.dropout=0.4 --set max_epocas_final=3
Sin imágenes (modo cabeza) entrena solo la cabeza del Transfer sobre las características guardadas.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import busqueda as B  # noqa: E402
import caracteristicas as K  # noqa: E402
import comun_m2 as C  # noqa: E402
import datos_imagen as D  # noqa: E402
import entrenar as E  # noqa: E402


def correr_semillas(familia: str, cfg: dict, n_semillas: int, raiz: Path, demo: bool = False, modo: str = "imagenes"):
    cfg_datos, cfg_modelos = cfg["datos"], cfg["modelos"]
    cfg_comun = cfg_modelos["comun"]
    cfg_mod = dict(cfg[familia])
    s0 = int(cfg_comun.get("semilla_inicial", 0))
    sufijo = "transfer_cabeza" if modo == "cabeza" else familia   # nombre de los pesos guardados

    if modo == "cabeza":
        feats = K.cargar(cfg_datos, raiz, demo=demo)
        loaders = None
    else:
        feats = None
        loaders = D.crear_dataloaders(
            cfg_datos,
            batch_size=int(cfg_mod["batch_size"]),
            aug_strength=cfg_mod.get("aug_strength", "medium"),
            num_workers=int(cfg_comun.get("num_workers", 0)),
        )

    modelos_dir = C.dir_salida(raiz, "modelos", demo)
    res_dir = C.dir_salida(raiz, "resultados", demo)

    filas = []
    probs_semillas = []
    y_true_ref = None
    mejor_test_f1 = -1.0
    mejor_semilla = 0

    t0_all = time.time()
    for i in range(n_semillas):
        s = s0 + i
        # Guardar pesos solo para la primera semilla y para la mejor semilla (para ahorrar disco)
        guardar = modelos_dir if i == 0 else None
        if modo == "cabeza":
            res, model = E.entrenar_cabeza(cfg_mod, cfg_datos, cfg_comun, feats, semilla=s,
                                           max_epocas=int(cfg_comun["max_epocas_final"]),
                                           guardar_dir=guardar, evaluar_test=True)
        else:
            res, model = E.entrenar_una_corrida(
                familia=familia, cfg_modelo=cfg_mod, cfg_datos=cfg_datos, cfg_comun=cfg_comun,
                semilla=s, max_epocas=int(cfg_comun["max_epocas_final"]),
                guardar_dir=guardar, evaluar_test=True, loaders=loaders)
        if i == 0:
            # Historial de la primera semilla también en resultados para curvas de aprendizaje
            C.guardar_json(res["historial"], res_dir / f"curva_{familia}_semilla0.json")

        if res["test_f1_macro"] > mejor_test_f1:
            mejor_test_f1 = res["test_f1_macro"]
            mejor_semilla = i
            torch.save(model.state_dict(), modelos_dir / f"{sufijo}_mejor.pt")
            C.guardar_json(res["historial"], res_dir / f"curva_{familia}_mejor.json")

        if y_true_ref is None:
            y_true_ref = res["test_y"]
        probs_semillas.append(res["test_prob"].astype(np.float32))

        filas.append({
            "familia": familia,
            "semilla": s,
            "parametros_entrenables": res["parametros_entrenables"],
            "parametros_totales": res["parametros_totales"],
            "mejor_epoca": res["mejor_epoca"],
            "epocas_corridas": res["epocas_corridas"],
            "val_f1_macro": res["val_f1_macro"],
            "val_acc": res["val_acc"],
            "test_acc": res["test_acc"],
            "test_f1_macro": res["test_f1_macro"],
            "tiempo_s": res["tiempo_s"],
        })
        print(f"  [{familia}/{modo}] semilla {s:02d} ({i + 1}/{n_semillas}): val_f1={res['val_f1_macro']:.4f} "
              f"test_acc={res['test_acc']:.4f} test_f1={res['test_f1_macro']:.4f} "
              f"épocas={res['epocas_corridas']} ({res['tiempo_s']:.1f}s)", flush=True)

    tiempo_total = round(time.time() - t0_all, 2)
    df = pd.DataFrame(filas)
    df.to_csv(res_dir / f"semillas_{familia}.csv", index=False)

    # Guardar probabilidades de todas las semillas en NPZ comprimido
    np.savez_compressed(
        res_dir / f"pred_{familia}_test_semillas.npz",
        y_true=y_true_ref,
        probs=np.stack(probs_semillas, axis=0),  # (n_semillas, N_test, n_clases)
        mejor_semilla=mejor_semilla,
    )
    sd = df["test_f1_macro"].std(ddof=1) if len(df) > 1 else 0.0
    print(f"[{familia}] {n_semillas} semillas listas en {tiempo_total:.1f}s. "
          f"Test F1={df['test_f1_macro'].mean():.4f} ± {sd:.4f} (mejor semilla={mejor_semilla})")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--familia", choices=["cnn", "transfer", "ambas"], default="ambas")
    ap.add_argument("--n-semillas", type=int, default=None, help="Equivale a --set n_semillas=N")
    C.agregar_args_cfg(ap)
    args = ap.parse_args()
    fams = ["cnn", "transfer"] if args.familia == "ambas" else [args.familia]
    if args.n_semillas:
        args.set = list(args.set) + [f"modelos.comun.n_semillas={args.n_semillas}"]
    cfg = C.cfg_desde_args(args, familias=fams)
    modo = B.modo_entrenamiento(cfg)
    n_sem = int(cfg["modelos"]["comun"]["n_semillas"])
    print(f"Modo de entrenamiento: {modo} | semillas={n_sem} | demo={args.demo}")
    for fam in fams:
        if modo == "cabeza" and fam == "cnn":
            print("[cnn] Se omite: sin imágenes no se puede entrenar la CNN (se usan los resultados finales guardados).")
            continue
        correr_semillas(fam, cfg, n_sem, Path(args.raiz), demo=args.demo, modo=modo)


if __name__ == "__main__":
    main()
