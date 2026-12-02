"""Evaluación en prueba: métricas agregadas, por clase, matriz de confusión y 10+10 ejemplos.

Uso: python modulo2_conduccion/src/evaluar.py [--demo] [--set n_ejemplos=6]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun_m2 as C  # noqa: E402


def evaluar_familia(familia: str, clases: list[str], npz_path: Path):
    npz = np.load(npz_path)
    y_true = npz["y_true"]
    probs_all = npz["probs"]  # (S, N, C)
    mejor_s = int(npz["mejor_semilla"])

    # Métricas por semilla
    accs, f1ms = [], []
    prec_mat, rec_mat, f1_mat = [], [], []
    for s in range(probs_all.shape[0]):
        y_pred = probs_all[s].argmax(axis=1)
        accs.append(accuracy_score(y_true, y_pred))
        f1ms.append(f1_score(y_true, y_pred, average="macro", zero_division=0))
        rep = classification_report(y_true, y_pred, target_names=clases, output_dict=True, zero_division=0)
        prec_mat.append([rep[c]["precision"] for c in clases])
        rec_mat.append([rep[c]["recall"] for c in clases])
        f1_mat.append([rep[c]["f1-score"] for c in clases])

    # Matriz de confusión de la mejor semilla (y promedio)
    y_pred_mejor = probs_all[mejor_s].argmax(axis=1)
    cm_mejor = confusion_matrix(y_true, y_pred_mejor)

    resumen = {
        "familia": familia,
        "n_semillas": int(probs_all.shape[0]),
        "acc_media": float(np.mean(accs)),
        "acc_sd": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
        "f1_macro_media": float(np.mean(f1ms)),
        "f1_macro_sd": float(np.std(f1ms, ddof=1)) if len(f1ms) > 1 else 0.0,
        "mejor_semilla": mejor_s,
        "mejor_semilla_acc": float(accs[mejor_s]),
        "mejor_semilla_f1_macro": float(f1ms[mejor_s]),
    }

    df_clase = pd.DataFrame({
        "familia": familia,
        "clase": clases,
        "precision_media": np.mean(prec_mat, axis=0),
        "precision_sd": np.std(prec_mat, axis=0, ddof=1) if len(accs) > 1 else 0.0,
        "sensibilidad_media": np.mean(rec_mat, axis=0),
        "sensibilidad_sd": np.std(rec_mat, axis=0, ddof=1) if len(accs) > 1 else 0.0,
        "f1_media": np.mean(f1_mat, axis=0),
        "f1_sd": np.std(f1_mat, axis=0, ddof=1) if len(accs) > 1 else 0.0,
    })

    return resumen, df_clase, cm_mejor, probs_all[mejor_s], y_true, y_pred_mejor


def seleccionar_ejemplos(df_test: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray,
                         probs: np.ndarray, clases: list[str], n_each: int = 10,
                         aciertos_por_clase: int = 2, errores_por_clase: int = 2):
    """Selecciona n_each aciertos representativos (variadas clases) y n_each errores."""
    df = df_test.reset_index(drop=True).copy()
    df["y_true"] = y_true
    df["y_pred"] = y_pred
    df["clase_real"] = [clases[i] for i in y_true]
    df["clase_pred"] = [clases[i] for i in y_pred]
    df["confianza_pred"] = probs[np.arange(len(y_pred)), y_pred]
    df["prob_real"] = probs[np.arange(len(y_true)), y_true]
    df["correcto"] = y_true == y_pred

    # 10 aciertos: 2 por cada una de las 5 clases (los de mayor confianza)
    aciertos_list = []
    for c_idx in range(len(clases)):
        sub = df[(df["correcto"]) & (df["y_true"] == c_idx)].sort_values("confianza_pred", ascending=False)
        aciertos_list.append(sub.head(aciertos_por_clase))
    aciertos = pd.concat(aciertos_list, ignore_index=True).head(n_each)

    # 10 errores: los de mayor confianza equivocada (más informativos) y variados en clase real
    errores_df = df[~df["correcto"]].sort_values("confianza_pred", ascending=False)
    errores_list = []
    for c_idx in range(len(clases)):
        sub = errores_df[errores_df["y_true"] == c_idx]
        if len(sub):
            errores_list.append(sub.head(errores_por_clase))
    errores = pd.concat(errores_list, ignore_index=True) if errores_list else errores_df.head(0)
    if len(errores) < n_each:
        faltan = n_each - len(errores)
        extra = errores_df[~errores_df["ruta_rel"].isin(errores["ruta_rel"])].head(faltan)
        errores = pd.concat([errores, extra], ignore_index=True)
    errores = errores.head(n_each)
    return aciertos, errores


def main():
    ap = argparse.ArgumentParser()
    C.agregar_args_cfg(ap)
    args = ap.parse_args()
    cfg = C.cfg_desde_args(args)
    raiz, demo = Path(args.raiz), args.demo
    cfg_datos, ev = cfg["datos"], cfg["evaluacion"]["evaluacion"]
    clases = cfg_datos["clases"]
    res_dir = C.dir_salida(raiz, "resultados", demo)
    proc_dir = C.RAIZ_REPO / cfg_datos["dataset"]["processed_dir"]
    df_part = pd.read_csv(proc_dir / "particiones.csv")
    df_test = df_part[df_part["particion"] == "test"].reset_index(drop=True)

    resumenes, por_clase = [], []
    for fam in ev["familias"]:
        npz = C.ruta_entrada(raiz, "resultados", f"pred_{fam}_test_semillas.npz", demo)
        if not npz.exists():
            continue
        print(f"[{fam}] predicciones: {npz.relative_to(raiz) if npz.is_relative_to(raiz) else npz}")
        r, dc, cm, probs_m, yt, yp = evaluar_familia(fam, clases, npz)
        resumenes.append(r)
        por_clase.append(dc)
        pd.DataFrame(cm, index=clases, columns=clases).to_csv(res_dir / f"matriz_confusion_{fam}.csv")
        if fam == ev["familia_ejemplos"]:
            aciertos, errores = seleccionar_ejemplos(df_test, yt, yp, probs_m, clases, n_each=int(ev["n_ejemplos"]),
                                                     aciertos_por_clase=int(ev["aciertos_por_clase"]),
                                                     errores_por_clase=int(ev["errores_por_clase"]))
            aciertos.to_csv(res_dir / "ejemplos_aciertos_10.csv", index=False)
            errores.to_csv(res_dir / "ejemplos_errores_10.csv", index=False)

    df_res = pd.DataFrame(resumenes)
    df_cls = pd.concat(por_clase, ignore_index=True)
    df_res.to_csv(res_dir / "comparacion_prueba.csv", index=False)
    df_cls.to_csv(res_dir / "metricas_por_clase_prueba.csv", index=False)
    print("\n=== Comparación en Prueba ===")
    print(df_res.to_string(index=False))
    print(f"\n=== Métricas por Clase ({ev['familia_ejemplos']}) ===")
    print(df_cls[df_cls["familia"] == ev["familia_ejemplos"]].to_string(index=False))
    print(f"\nSalidas en {res_dir}")


if __name__ == "__main__":
    main()
