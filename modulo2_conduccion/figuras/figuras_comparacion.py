"""Figuras comunes de la CNN desde cero y comparación de los tres modelos (Módulo 2, Parte A).

Genera en figuras/ y resultados/:
  - comparacion_semillas_3modelos.png : F1 macro y exactitud en prueba de la CNN y del Transfer
                                        (30 semillas, diagrama de cajas) frente al modelo de
                                        referencia (regresión logística, determinista, con IC95).
  - arquitectura_cnn_detallada.png    : capas, dimensiones de salida, activaciones y parámetros
                                        entrenables de la CNN desde cero (calculados desde mejor_cnn.yaml).
  - comparacion_3modelos.csv          : media, sd, mínimo, máximo, parámetros y tiempos.

Lee resultados/semillas_cnn.csv, semillas_transfer.csv y referencia_logreg.csv, y
config/mejor_cnn.yaml. No necesita imágenes ni GPU.

Uso: python modulo2_conduccion/src/figuras_comparacion.py
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

RAIZ_MOD = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})


def miles(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def resumen(df: pd.DataFrame, familia: str, params: int) -> dict:
    return {
        "modelo": familia, "n_semillas": len(df), "parametros_entrenables": params,
        "f1_media": df["test_f1_macro"].mean(), "f1_sd": df["test_f1_macro"].std(ddof=1),
        "f1_min": df["test_f1_macro"].min(), "f1_max": df["test_f1_macro"].max(),
        "f1_mediana": df["test_f1_macro"].median(),
        "acc_media": df["test_acc"].mean(), "acc_sd": df["test_acc"].std(ddof=1),
        "acc_min": df["test_acc"].min(), "acc_max": df["test_acc"].max(),
        "tiempo_total_30_semillas_s": df["tiempo_s"].sum(),
        "tiempo_medio_por_corrida_s": df["tiempo_s"].mean(),
    }


def fig_comparacion(cnn, tr, ref, destino: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
    etiquetas = [f"CNN desde cero\n({miles(int(cnn['parametros_entrenables'].iloc[0]))} par.)",
                 f"Transfer (ResNet18)\n({miles(int(tr['parametros_entrenables'].iloc[0]))} par.)"]
    for ax, col, titulo, r_val, r_lo, r_hi in [
        (axes[0], "test_f1_macro", "F1 macro en prueba", ref["test_f1_macro"],
         ref.get("test_f1_ic95_bootstrap_inf"), ref.get("test_f1_ic95_bootstrap_sup")),
        (axes[1], "test_acc", "Exactitud en prueba", ref["test_acc"], None, None),
    ]:
        datos = [cnn[col].to_numpy(), tr[col].to_numpy()]
        bp = ax.boxplot(datos, tick_labels=etiquetas, patch_artist=True, widths=0.45)
        for parche, color in zip(bp["boxes"], ["#ff7f0e", "#1f77b4"]):
            parche.set_facecolor(color)
            parche.set_alpha(0.55)
        rng = np.random.default_rng(0)
        for i, v in enumerate(datos, start=1):
            ax.scatter(np.full_like(v, i) + rng.normal(0, 0.04, len(v)), v, color="black", s=15,
                       alpha=0.6, zorder=3)
        ax.axhline(r_val, color="green", linestyle="--",
                   label=f"Regresión logística (ref.): {r_val:.3f}  [{miles(int(ref['parametros_entrenables']))} par.]")
        if r_lo is not None and not pd.isna(r_lo):
            ax.axhspan(r_lo, r_hi, color="green", alpha=0.12, label="IC95 bootstrap de la referencia")
        ax.set_ylabel(titulo)
        ax.set_title(f"{titulo}: 30 semillas por red")
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("Comparación justa en prueba (mismas particiones y preprocesamiento)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(destino, dpi=180)
    plt.close(fig)


def estructura_cnn(cfg: dict, tamano: int = 224, n_clases: int = 5):
    """Réplica de CNNCero (modelos.py): lista de bloques con forma de salida y parámetros."""
    ch, in_ch, lado = int(cfg["canales_base"]), 3, tamano
    bloques, total = [], 0
    for b in range(int(cfg["n_bloques"])):
        conv = in_ch * ch * 3 * 3            # Conv2d 3×3 sin sesgo
        bn = 2 * ch                          # γ y β por canal
        lado //= 2                           # MaxPool 2×2, paso 2
        bloques.append((f"Bloque {b + 1}", f"Conv3×3 {in_ch}→{ch}\nBN + ReLU\nMaxPool 2×2",
                        f"{ch}×{lado}×{lado}", conv + bn))
        total += conv + bn
        in_ch, ch = ch, min(ch * 2, 256)
    oculta = max(64, in_ch // 2)
    lin1, lin2 = in_ch * oculta + oculta, oculta * n_clases + n_clases
    total += lin1 + lin2
    return bloques, in_ch, oculta, lin1, lin2, total


def fig_arquitectura(cfg: dict, params_reportados: int, destino: Path):
    bloques, feat, oculta, lin1, lin2, total = estructura_cnn(cfg)
    assert total == params_reportados, f"Parámetros calculados {total} ≠ reportados {params_reportados}"
    d = float(cfg["dropout"])
    etapas = [("Entrada", "RGB\n(normalización\nImageNet)", "3×224×224", 0)]
    etapas += [(n, t, f, p) for n, t, f, p in bloques]
    etapas += [
        ("Pooling global", "AdaptiveAvgPool\n(1×1)", f"{feat}", 0),
        ("Clasificador", f"Dropout({d:.2f})\nLinear {feat}→{oculta}\nReLU", f"{oculta}", lin1),
        ("Salida", f"Dropout({d / 2:.2f})\nLinear {oculta}→5\nSoftmax", "5 clases", lin2),
    ]
    n = len(etapas)
    fig, ax = plt.subplots(figsize=(2.0 * n, 4.6))
    ax.set_xlim(0, 2.0 * n)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    colores = ["#e8f4f8", "#fff2cc", "#fff2cc", "#fff2cc", "#fff2cc", "#d9ead3", "#ead1dc", "#cfe2f3"]
    for i, (nombre, capas, forma, p) in enumerate(etapas):
        x = 0.12 + 2.0 * i
        ax.add_patch(patches.FancyBboxPatch((x, 0.9), 1.55, 2.6, boxstyle="round,pad=0.06",
                                            fc=colores[i % len(colores)], ec="#333333", lw=1.2))
        ax.text(x + 0.775, 3.2, nombre, ha="center", va="center", fontsize=9, fontweight="bold")
        ax.text(x + 0.775, 2.35, capas, ha="center", va="center", fontsize=7.6)
        ax.text(x + 0.775, 1.4, f"Salida: {forma}", ha="center", va="center", fontsize=7.6, style="italic")
        ax.text(x + 0.775, 0.55, f"{miles(p)} par." if p else "sin parámetros", ha="center", va="center", fontsize=7.6)
        if i < n - 1:
            ax.annotate("", xy=(x + 1.98, 2.2), xytext=(x + 1.6, 2.2),
                        arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"))
    ax.text(n, 4.25, f"CNN desde cero: {miles(total)} parámetros entrenables", ha="center", fontsize=12,
            fontweight="bold")
    ax.text(n, 0.08, f"AdamW (lr={cfg['lr']:.2e}, weight decay={cfg['weight_decay']:.2e}), lote {cfg['batch_size']}, "
                     f"aumento '{cfg['aug_strength']}', label smoothing {cfg['label_smoothing']}",
            ha="center", fontsize=8)
    plt.tight_layout()
    fig.savefig(destino, dpi=180)
    plt.close(fig)
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", default=str(RAIZ_MOD))
    args = ap.parse_args()
    raiz = Path(args.raiz)
    res, fig = raiz / "resultados", raiz / "figuras"
    fig.mkdir(exist_ok=True)
    cnn = pd.read_csv(res / "semillas_cnn.csv")
    tr = pd.read_csv(res / "semillas_transfer.csv")
    ref = pd.read_csv(res / "referencia_logreg.csv").iloc[0].to_dict()
    cfg = yaml.safe_load(open(raiz / "config" / "mejor_cnn.yaml", encoding="utf-8"))

    fig_comparacion(cnn, tr, ref, fig / "comparacion_semillas_3modelos.png")
    total = fig_arquitectura(cfg, int(cnn["parametros_entrenables"].iloc[0]), fig / "arquitectura_cnn_detallada.png")

    filas = [resumen(cnn, "cnn_desde_cero", int(cnn["parametros_entrenables"].iloc[0])),
             resumen(tr, "transfer_resnet18", int(tr["parametros_entrenables"].iloc[0]))]
    filas.append({"modelo": "regresion_logistica", "n_semillas": 1,
                  "parametros_entrenables": int(ref["parametros_entrenables"]),
                  "f1_media": ref["test_f1_macro"], "acc_media": ref["test_acc"],
                  "tiempo_busqueda_s": ref.get("tiempo_busqueda_s")})
    out = pd.DataFrame(filas)
    out.to_csv(res / "comparacion_3modelos.csv", index=False)
    print(out.round(4).to_string(index=False))
    n_sup = int((cnn["test_f1_macro"] >= ref["test_f1_macro"]).sum())
    print(f"\nSemillas de la CNN con F1 >= referencia: {n_sup}/{len(cnn)}")
    print(f"Semillas del Transfer con F1 >= referencia: {int((tr['test_f1_macro'] >= ref['test_f1_macro']).sum())}/{len(tr)}")
    print(f"Parámetros de la CNN verificados por cálculo: {total}")


if __name__ == "__main__":
    main()
