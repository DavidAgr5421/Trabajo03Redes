"""Pregunta de negocio 1: Política de alertas binaria, umbrales y análisis de costo.

Agrupa las 5 clases en (config/datos.yaml, sección alerta):
  - Sin alerta: Safe Driving, Turning (maniobra legítima de conducción)
  - Con alerta: Texting on Phone, Talking on the Phone, Other

Calcula P(alerta | x) = sum_{c in con_alerta} P(y = c | x), barre umbrales theta,
y cuantifica falsas alarmas y distracciones no detectadas por cada 1.000 imágenes,
además del costo esperado bajo distintas razones c_FN / c_FP.

Uso: python modulo2_conduccion/src/politica_alertas.py [--demo] [--set umbral=0.5] [--set razon_recomendada=10]
     [--set umbrales='[0.2,0.4,0.6]'] [--set alertas.modelo=cnn]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun_m2 as C  # noqa: E402


def analizar_umbrales(y_true: np.ndarray, probs_all: np.ndarray, clases: list[str],
                      con_alerta: list[str], umbrales: list[float], razones: list[float], por_mil: float = 1000.0):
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
            fa_1000_s.append(por_mil * fp / n_total)
            fn_1000_s.append(por_mil * fn / n_total)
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
    C.agregar_args_cfg(ap)
    args = ap.parse_args()
    cfg = C.cfg_desde_args(args)
    raiz, demo = Path(args.raiz), args.demo
    cfg_datos, al = cfg["datos"], cfg["alertas"]["alertas"]
    clases = cfg_datos["clases"]
    con_alerta = cfg_datos["alerta"]["con_alerta"]
    for c in con_alerta:
        if c not in clases:
            raise SystemExit(f"ERROR: la clase {c!r} de alerta.con_alerta no está en clases: {clases}")
    umbrales = [float(u) for u in al["umbrales"]]
    razones = [float(r) for r in al["razones_costo_fn_fp"]]
    por_mil = float(al["por_mil"])
    r_rec = float(al["razon_recomendada"])
    if r_rec not in razones:
        raise SystemExit(f"ERROR: razon_recomendada={r_rec:g} debe estar en razones_costo_fn_fp={razones}")
    u = al["umbral"]
    if u is not None and (isinstance(u, bool) or not isinstance(u, (int, float)) or not 0.0 <= u <= 1.0):
        raise SystemExit(f"ERROR: umbral={u!r} debe ser un número entre 0 y 1 (o null para usar el óptimo)")
    fam = C.elegir(al["modelo"], ("cnn", "transfer", "logreg"), "alertas.modelo")

    res_dir = C.dir_salida(raiz, "resultados", demo)
    npz_path = C.ruta_entrada(raiz, "resultados", f"pred_{fam}_test_semillas.npz", demo)
    npz = np.load(npz_path)
    print(f"Predicciones: {npz_path} ({npz['probs'].shape[0]} semillas) | umbral operativo: "
          f"{al['umbral'] if al['umbral'] is not None else 'óptimo de la razón recomendada'}")
    df = analizar_umbrales(npz["y_true"], npz["probs"], clases, con_alerta, umbrales, razones, por_mil)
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

    # Umbral de operación (el dado por el usuario o el óptimo de la razón recomendada)
    th_op = float(al["umbral"]) if al["umbral"] is not None else float(
        df_opt.loc[df_opt["razon_cFN_cFP"] == r_rec, "umbral_optimo"].iloc[0])
    df_op = analizar_umbrales(npz["y_true"], npz["probs"], clases, con_alerta, [th_op], razones, por_mil)
    df_op.to_csv(res_dir / "politica_alertas_operativo.csv", index=False)

    print(f"\n=== Política de Alertas (por cada {por_mil:g} imágenes, media de {npz['probs'].shape[0]} semillas) ===")
    print(df[["umbral", "falsas_alarmas_por_1000_media", "no_detectadas_por_1000_media",
              "sensibilidad_alerta", "especificidad_alerta"]].round(2).to_string(index=False))
    print("\n=== Umbral óptimo según razón de costo c_FN / c_FP ===")
    print(df_opt.round(2).to_string(index=False))
    o = df_op.iloc[0]
    print(f"\n=== Operación con umbral theta = {th_op:g} (razón recomendada c_FN/c_FP = {r_rec:g}) ===")
    print(f"  falsas alarmas por {por_mil:g}: {o['falsas_alarmas_por_1000_media']:.2f} | "
          f"no detectadas por {por_mil:g}: {o['no_detectadas_por_1000_media']:.2f} | "
          f"sensibilidad: {o['sensibilidad_alerta']:.3f} | especificidad: {o['especificidad_alerta']:.3f} | "
          f"costo esperado: {o[f'costo_por_1000_r{r_rec:g}']:.2f}")
    print(f"Salidas en {res_dir}")


if __name__ == "__main__":
    main()
