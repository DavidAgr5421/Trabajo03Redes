"""Entrenamiento de 30 semillas distintas para CNN desde cero y Transfer Learning.

Cumple la regla de comparación justa: mismas particiones, misma configuración final
de Optuna, semillas 0..N-1 y registro completo de tiempos y métricas.

Uso: python modulo2_conduccion/src/semillas.py --familia transfer|cnn|ambas [--n-semillas 30]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun_m2 as C  # noqa: E402
import datos_imagen as D  # noqa: E402
import entrenar as E  # noqa: E402


def correr_semillas(familia: str, cfg_datos: dict, cfg_modelos: dict, n_semillas: int, raiz: Path):
    cfg_comun = cfg_modelos["comun"]
    mejor_path = raiz / "config" / f"mejor_{familia}.yaml"
    if mejor_path.exists():
        cfg_mod = C.leer_yaml(mejor_path)
    else:
        cfg_mod = cfg_modelos["cnn_desde_cero" if familia == "cnn" else "transfer_learning"]

    loaders = D.crear_dataloaders(
        cfg_datos,
        batch_size=int(cfg_mod["batch_size"]),
        aug_strength=cfg_mod.get("aug_strength", "medium"),
        num_workers=int(cfg_comun.get("num_workers", 4)),
    )

    modelos_dir = raiz / "modelos"
    res_dir = raiz / "resultados"
    res_dir.mkdir(exist_ok=True)
    modelos_dir.mkdir(exist_ok=True)

    filas = []
    probs_semillas = []
    y_true_ref = None
    mejor_test_f1 = -1.0
    mejor_semilla = 0

    t0_all = time.time()
    for s in range(n_semillas):
        # Guardar pesos solo para semilla 0 y para la mejor semilla (para ahorrar disco)
        res, model = E.entrenar_una_corrida(
            familia=familia,
            cfg_modelo=cfg_mod,
            cfg_datos=cfg_datos,
            cfg_comun=cfg_comun,
            semilla=s,
            max_epocas=int(cfg_comun["max_epocas_final"]),
            guardar_dir=modelos_dir if s == 0 else None,
            evaluar_test=True,
            loaders=loaders,
        )
        if s == 0:
            # Guardar historial de semilla 0 también en resultados para curvas de aprendizaje
            C.guardar_json(res["historial"], res_dir / f"curva_{familia}_semilla0.json")

        if res["test_f1_macro"] > mejor_test_f1:
            mejor_test_f1 = res["test_f1_macro"]
            mejor_semilla = s
            import torch
            torch.save(model.state_dict(), modelos_dir / f"{familia}_mejor.pt")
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
        print(f"  [{familia}] semilla {s:02d}/{n_semillas}: val_f1={res['val_f1_macro']:.4f} "
              f"test_acc={res['test_acc']:.4f} test_f1={res['test_f1_macro']:.4f} ({res['tiempo_s']:.1f}s)")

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
    print(f"[{familia}] {n_semillas} semillas listas en {tiempo_total:.1f}s. "
          f"Test F1={df['test_f1_macro'].mean():.4f} ± {df['test_f1_macro'].std(ddof=1):.4f} "
          f"(mejor semilla={mejor_semilla})")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--familia", choices=["cnn", "transfer", "ambas"], default="ambas")
    ap.add_argument("--n-semillas", type=int, default=None)
    ap.add_argument("--raiz", default=str(C.RAIZ_MOD))
    args = ap.parse_args()
    raiz = Path(args.raiz)
    cfg_datos, cfg_modelos, _ = C.cargar_configs(raiz)
    n_sem = args.n_semillas or int(cfg_modelos["comun"]["n_semillas"])
    fams = ["cnn", "transfer"] if args.familia == "ambas" else [args.familia]
    for fam in fams:
        correr_semillas(fam, cfg_datos, cfg_modelos, n_sem, raiz)


if __name__ == "__main__":
    main()
