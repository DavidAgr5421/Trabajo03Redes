"""Modelo de referencia (Módulo 2, Parte A): regresión logística multinomial sobre
características de una ResNet18 preentrenada y congelada.

Comparación justa:
  - Mismas particiones y mismo preprocesamiento que las redes (ver caracteristicas.py).
  - Presupuesto de búsqueda explícito: se prueban N valores de la regularización C (L2),
    elegidos por F1 macro en VALIDACIÓN (nunca en prueba). Se reportan N y el tiempo.
  - Parámetros entrenables: 512*5 pesos + 5 sesgos = 2.565.
  - Semillas: con solver lbfgs y características fijas el ajuste es determinista, así que
    30 semillas darían el mismo resultado (desviación 0). Como medida de incertidumbre se
    reporta un intervalo bootstrap 95 % del F1 macro sobre las imágenes de prueba (se
    remuestrean imágenes, NO semillas; no es comparable directamente con la sd entre semillas).

Salidas en resultados/: referencia_logreg.csv, metricas_por_clase_logreg.csv,
matriz_confusion_logreg.csv, pred_logreg_test_semillas.npz (mismo formato que las redes).

Uso: python modulo2_conduccion/src/referencia_logreg.py [--demo] [--recalcular]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import caracteristicas as K  # noqa: E402
import comun_m2 as C  # noqa: E402


def f1_macro(y, p):
    return float(f1_score(y, p, average="macro", zero_division=0))


def ic_bootstrap_f1(y, pred, n_boot: int, semilla: int = 0):
    rng = np.random.default_rng(semilla)
    n = len(y)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[b] = f1_macro(y[idx], pred[idx])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", default=str(C.RAIZ_MOD))
    ap.add_argument("--demo", action="store_true", help="Menos valores de C y menos remuestreos")
    ap.add_argument("--recalcular", action="store_true", help="Re-extraer características")
    ap.add_argument("--bootstrap", type=int, default=None)
    args = ap.parse_args()
    raiz = Path(args.raiz)
    cfg_datos, _, _ = C.cargar_configs(raiz)
    clases = cfg_datos["clases"]
    res_dir = raiz / "resultados"
    res_dir.mkdir(exist_ok=True)

    d = K.cargar(cfg_datos, raiz, recalcular=args.recalcular)
    y = {sp: d["df"][sp]["clase_idx"].to_numpy() for sp in K.SPLITS}

    scaler = StandardScaler().fit(d["X"]["train"])  # solo con entrenamiento
    Xs = {sp: scaler.transform(d["X"][sp]) for sp in K.SPLITS}

    grid = [1e-3, 1e-2, 1e-1, 1.0] if args.demo else list(np.logspace(-4, 2, 7))
    n_boot = args.bootstrap or (200 if args.demo else 1000)

    mejor = None
    t0 = time.time()
    for c in grid:
        clf = LogisticRegression(C=float(c), max_iter=3000, random_state=0)
        clf.fit(Xs["train"], y["train"])
        f1_val = f1_macro(y["val"], clf.predict(Xs["val"]))
        print(f"  [logreg] C={c:.4g}: val_f1={f1_val:.4f}")
        if mejor is None or f1_val > mejor[0]:
            mejor = (f1_val, float(c), clf)
    t_busqueda = round(time.time() - t0, 2)
    f1_val, c_mejor, clf = mejor

    pred_val = clf.predict(Xs["val"])
    probs = clf.predict_proba(Xs["test"])
    pred_te = probs.argmax(axis=1)
    acc_te = float(accuracy_score(y["test"], pred_te))
    f1_te = f1_macro(y["test"], pred_te)
    lo, hi = ic_bootstrap_f1(y["test"], pred_te, n_boot)
    n_par = int(clf.coef_.size + clf.intercept_.size)

    fila = {
        "familia": "logreg",
        "n_configuraciones_busqueda": len(grid),
        "tiempo_busqueda_s": t_busqueda,
        "C_mejor": c_mejor,
        "parametros_entrenables": n_par,
        "val_acc": float(accuracy_score(y["val"], pred_val)),
        "val_f1_macro": f1_val,
        "test_acc": acc_te,
        "test_f1_macro": f1_te,
        "test_f1_ic95_bootstrap_inf": lo,
        "test_f1_ic95_bootstrap_sup": hi,
        "n_bootstrap": n_boot,
    }
    pd.DataFrame([fila]).to_csv(res_dir / "referencia_logreg.csv", index=False)

    rep = classification_report(y["test"], pred_te, target_names=clases, output_dict=True, zero_division=0)
    pd.DataFrame({
        "familia": "logreg", "clase": clases,
        "precision": [rep[c]["precision"] for c in clases],
        "sensibilidad": [rep[c]["recall"] for c in clases],
        "f1": [rep[c]["f1-score"] for c in clases],
    }).to_csv(res_dir / "metricas_por_clase_logreg.csv", index=False)
    pd.DataFrame(confusion_matrix(y["test"], pred_te, labels=range(len(clases))),
                 index=clases, columns=clases).to_csv(res_dir / "matriz_confusion_logreg.csv")

    # Mismo formato que pred_cnn/transfer_test_semillas.npz (1 sola "semilla": determinista)
    np.savez_compressed(res_dir / "pred_logreg_test_semillas.npz", y_true=y["test"],
                        probs=probs[None].astype(np.float32), mejor_semilla=0)

    print(f"\n[logreg] {len(grid)} configuraciones en {t_busqueda}s | C={c_mejor:.4g} | "
          f"parámetros={n_par}")
    print(f"[logreg] PRUEBA: acc={acc_te:.4f}  F1 macro={f1_te:.4f}  "
          f"IC95 bootstrap=({lo:.4f}, {hi:.4f})")


if __name__ == "__main__":
    main()
