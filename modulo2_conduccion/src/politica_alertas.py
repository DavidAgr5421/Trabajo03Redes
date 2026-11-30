"""Pregunta de negocio 1: Política de alertas binaria, umbrales y análisis de costo.

Agrupa las 5 clases en:
  - Sin alerta: Safe Driving, Turning (maniobra legítima de conducción)
  - Con alerta: Texting on Phone, Talking on the Phone, Other

Calcula P(alerta | x) = sum_{c in con_alerta} P(y = c | x), barre umbrales theta,
y cuantifica falsas alarmas y distracciones no detectadas por cada 1.000 imágenes,
además del costo esperado bajo distintas razones c_FN / c_FP.

Uso: python modulo2_conduccion/src/politica_alertas.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun_m2 as C  # noqa: E402


def analizar_umbrales(y_true: np.ndarray, probs_all: np.ndarray, clases: list[str],
                      con_alerta: list[str], umbrales: list[float], razones: list[float]):
    idx_alerta = [clases.index(c) for c in con_alerta]
    y_bin = np.isin(y_true, idx_alerta).astype(int)  # 1 = requiere alerta, 0 = sin alerta
    n_total = len(y_bin)

    filas = []
    for th in umbrales:
        fa_1000_s, fn_1000_s, sens_s, esp_s = [], [], [], []
        for s in range(probs_all.shape[0]):
            p_alerta = probs_all[s][:, idx_alerta].sum(axis=1)
            pred_alerta = (p_alerta >= th).astype(int)
            fp = int(((pred_alerta == 1) & (y_bin == 0)).sum())
            fn = int(((pred_alerta == 0) & (y_bin == 1)).sum())
            tp = int(((pred_alerta == 1) & (y_bin == 1)).sum())
            tn = int(((pred_alerta == 0) & (y_bin == 0)).sum())
            fa_1000_s.append(1000.0 * fp / n_total)
            fn_1000_s.append(1000.0 * fn / n_total)
            sens_s.append(tp / max(1, tp + fn))
            esp_s.append(tn / max(1, tn + fp))

        fa_m = float(np.mean(fa_1000_s))
        fn_m = float(np.mean(fn_1000_s))
        fila = {
            "umbral": th,
            "falsas_alarmas_por_1000_media": fa_m,
            "falsas_alarmas_por_1000_sd": float(np.std(fa_1000_s, ddof=1)) if len(fa_1000_s) > 1 else 0.0,
            "no_detectadas_por_1000_media": fn_m,
            "no_detectadas_por_1000_sd": float(np.std(fn_1000_s, ddof=1)) if len(fn_1000_s) > 1 else 0.0,
            "sensibilidad_alerta": float(np.mean(sens_s)),
            "especificidad_alerta": float(np.mean(esp_s)),
        }
        for r in razones:
            fila[f"costo_por_1000_r{r:g}"] = fa_m + r * fn_m
        filas.append(fila)
    return pd.DataFrame(filas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", default=str(C.RAIZ_MOD))
    args = ap.parse_args()
    raiz = Path(args.raiz)
    cfg_datos, _, cfg_alertas = C.cargar_configs(raiz)
    clases = cfg_datos["clases"]
    con_alerta = cfg_datos["alerta"]["con_alerta"]
    umbrales = cfg_alertas["alertas"]["umbrales"]
    razones = cfg_alertas["alertas"]["razones_costo_fn_fp"]

    res_dir = raiz / "resultados"
    npz = np.load(res_dir / "pred_transfer_test_semillas.npz")
    df = analizar_umbrales(npz["y_true"], npz["probs"], clases, con_alerta, umbrales, razones)
    df.to_csv(res_dir / "politica_alertas_umbrales.csv", index=False)

    # Umbral óptimo por razón de costo
    opt_filas = []
    for r in razones:
        col = f"costo_por_1000_r{r:g}"
        best = df.loc[df[col].idxmin()]
        opt_filas.append({
            "razon_cFN_cFP": r,
            "umbral_optimo": float(best["umbral"]),
            "falsas_alarmas_por_1000": float(best["falsas_alarmas_por_1000_media"]),
            "no_detectadas_por_1000": float(best["no_detectadas_por_1000_media"]),
            "sensibilidad_alerta": float(best["sensibilidad_alerta"]),
            "costo_minimo_por_1000": float(best[col]),
        })
    df_opt = pd.DataFrame(opt_filas)
    df_opt.to_csv(res_dir / "politica_alertas_optimos.csv", index=False)

    print("\n=== Política de Alertas (por cada 1.000 imágenes, media 30 semillas) ===")
    print(df[["umbral", "falsas_alarmas_por_1000_media", "no_detectadas_por_1000_media",
              "sensibilidad_alerta", "especificidad_alerta"]].round(2).to_string(index=False))
    print("\n=== Umbral óptimo según razón de costo c_FN / c_FP ===")
    print(df_opt.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
