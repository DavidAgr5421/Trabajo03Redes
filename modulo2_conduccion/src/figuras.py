"""Generación de todas las figuras requeridas del Módulo 2 Parte B.

Figuras generadas en modulo2_conduccion/figuras/:
  - matriz_confusion_prueba.png
  - politica_alertas_umbrales.png
  - ejemplos_aciertos_10.png, ejemplos_errores_10.png
  - arquitectura_transfer.png, arquitectura_cnn.png
  - curvas_aprendizaje_transfer.png, curvas_aprendizaje_cnn.png
  - busqueda_transfer.png, busqueda_cnn.png
  - comparacion_semillas.png
(Los mapas Grad-CAM se generan en interpretabilidad.py: gradcam_aciertos.png, gradcam_errores.png)

Uso: python modulo2_conduccion/src/figuras.py [--demo] [--set figuras.dpi=120]
(las figuras que necesitan imagenes crudas se omiten si no estan en la maquina)
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun_m2 as C  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})


def fig_matriz_confusion(res_dir: Path, fig_dir: Path, clases: list[str], dpi=180, fam="transfer"):
    cm = pd.read_csv(res_dir / f"matriz_confusion_{fam}.csv", index_col=0).to_numpy()
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Proporción por clase real")
    ax.set_xticks(range(len(clases)))
    ax.set_yticks(range(len(clases)))
    ax.set_xticklabels(clases, rotation=25, ha="right")
    ax.set_yticklabels(clases)
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")
    ax.set_title(f"Matriz de confusión en prueba — {fam} (mejor semilla)")
    ax.grid(False)

    for i in range(len(clases)):
        for j in range(len(clases)):
            val = cm[i, j]
            pct = 100.0 * cm_norm[i, j]
            color = "white" if cm_norm[i, j] > 0.55 else "black"
            ax.text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=8.5)

    plt.tight_layout()
    fig.savefig(fig_dir / "matriz_confusion_prueba.png", dpi=dpi)
    plt.close(fig)


def fig_politica_alertas(res_dir: Path, fig_dir: Path, cfg_alertas: dict, dpi=180):
    df = pd.read_csv(res_dir / "politica_alertas_umbrales.csv")
    df_opt = pd.read_csv(res_dir / "politica_alertas_optimos.csv")
    al = cfg_alertas["alertas"]
    r_rec = al["razon_recomendada"]
    th_rec = float(df_opt.loc[df_opt["razon_cFN_cFP"] == r_rec, "umbral_optimo"].iloc[0])
    th_op = al.get("umbral")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    th = df["umbral"]

    ax1.plot(th, df["falsas_alarmas_por_1000_media"], "o-", color="#1f77b4", label="Falsas alarmas / 1.000")
    ax1.fill_between(
        th,
        df["falsas_alarmas_por_1000_media"] - df["falsas_alarmas_por_1000_sd"],
        df["falsas_alarmas_por_1000_media"] + df["falsas_alarmas_por_1000_sd"],
        alpha=0.18, color="#1f77b4",
    )
    ax1.plot(th, df["no_detectadas_por_1000_media"], "s-", color="#d62728", label="Distracciones no detectadas / 1.000")
    ax1.fill_between(
        th,
        df["no_detectadas_por_1000_media"] - df["no_detectadas_por_1000_sd"],
        df["no_detectadas_por_1000_media"] + df["no_detectadas_por_1000_sd"],
        alpha=0.18, color="#d62728",
    )
    ax1.axvline(th_rec, color="green", linestyle="--", label=f"Umbral óptimo (r={r_rec:g}): θ={th_rec:.2f}")
    if th_op is not None:
        ax1.axvline(float(th_op), color="purple", linestyle=":", label=f"Umbral operativo θ={float(th_op):.2f}")
    ax1.set_xlabel("Umbral de alerta θ sobre P(alerta | x)")
    ax1.set_ylabel("Eventos por cada 1.000 imágenes")
    ax1.set_title("Errores por cada 1.000 imágenes según umbral")
    ax1.legend(fontsize=8.5)

    for r in al["razones_grafico"]:
        col = f"costo_por_1000_r{r:g}"
        if col in df.columns:
            ax2.plot(th, df[col], "o-", label=f"c_FN / c_FP = {r:g}")
    ax2.axvline(th_rec, color="green", linestyle="--", label=f"θ recomendado = {th_rec:.2f}")
    if th_op is not None:
        ax2.axvline(float(th_op), color="purple", linestyle=":", label=f"θ operativo = {float(th_op):.2f}")
    ax2.set_xlabel("Umbral de alerta θ")
    ax2.set_ylabel("Costo esperado por 1.000 imágenes (unidades c_FP)")
    ax2.set_title("Sensibilidad del costo esperado al umbral")
    ax2.legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(fig_dir / "politica_alertas_umbrales.png", dpi=dpi)
    plt.close(fig)


def fig_ejemplos_10(csv_path: Path, titulo: str, salida_png: Path, tamano: int = 224, ncols: int = 5, dpi=180):
    df = pd.read_csv(csv_path)
    n = len(df)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.8 * nrows))
    axes = np.atleast_2d(axes).ravel()
    for i, (_, row) in enumerate(df.iterrows()):
        with Image.open(C.RAIZ_REPO / row["ruta_rel"]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB").resize((tamano, tamano))
        axes[i].imshow(im)
        axes[i].axis("off")
        axes[i].set_title(
            f"#{i+1} Real: {row['clase_real']}\nPred: {row['clase_pred']} ({row['confianza_pred']:.2f})",
            fontsize=8.5,
            pad=6,
        )
    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.suptitle(titulo, fontsize=13, fontweight="bold", y=0.99)
    fig.subplots_adjust(top=0.89, hspace=0.28, wspace=0.08)
    fig.savefig(salida_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def fig_curvas(res_dir: Path, fig_dir: Path, familia: str, dpi=180, demo=False):
    curva_path = C.ruta_entrada(RAIZ_G[0], "resultados", f"curva_{familia}_mejor.json", demo)
    if not curva_path.exists():
        curva_path = C.ruta_entrada(RAIZ_G[0], "resultados", f"curva_{familia}_semilla0.json", demo)
    hist = json.loads(curva_path.read_text(encoding="utf-8"))
    ep = [h["epoca"] for h in hist]
    tr_l = [h["train_loss"] for h in hist]
    va_l = [h["val_loss"] for h in hist]
    tr_a = [h["train_acc"] for h in hist]
    va_a = [h["val_acc"] for h in hist]
    va_f = [h["val_f1_macro"] for h in hist]
    best_ep = ep[int(np.argmax(va_f))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax1.plot(ep, tr_l, "o-", label="Entrenamiento")
    ax1.plot(ep, va_l, "s-", label="Validación")
    ax1.axvline(best_ep, color="red", linestyle="--", label=f"Parada temprana (época {best_ep})")
    ax1.set_xlabel("Época")
    ax1.set_ylabel("Pérdida (Entropía Cruzada)")
    ax1.set_title(f"Curva de pérdida — {familia.upper()}")
    ax1.legend()

    ax2.plot(ep, tr_a, "o-", label="Exactitud entrenamiento")
    ax2.plot(ep, va_a, "s-", label="Exactitud validación")
    ax2.plot(ep, va_f, "^--", color="green", label="F1 macro validación")
    ax2.axvline(best_ep, color="red", linestyle="--", label=f"Mejor época ({best_ep})")
    ax2.set_xlabel("Época")
    ax2.set_ylabel("Métrica")
    ax2.set_title(f"Exactitud y F1 macro — {familia.upper()}")
    ax2.legend()

    plt.tight_layout()
    fig.savefig(fig_dir / f"curvas_aprendizaje_{familia}.png", dpi=dpi)
    plt.close(fig)


def fig_busqueda(res_dir: Path, fig_dir: Path, familia: str, dpi=180, demo=False):
    df = pd.read_csv(C.ruta_entrada(RAIZ_G[0], "resultados", f"busqueda_{familia}.csv", demo))
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    x = df["trial"] + 1
    y = df["val_f1_macro"]
    colors = ["#2ca02c" if m else "#1f77b4" for m in df["mejor"]]
    ax.bar(x, y, color=colors, alpha=0.85)
    ax.plot(x, y.cummax(), "r--o", markersize=4, label="Mejor acumulado (TPE)")
    best_row = df[df["mejor"]].iloc[0]
    ax.annotate(
        f"Mejor: {best_row['val_f1_macro']:.4f}",
        xy=(best_row["trial"] + 1, best_row["val_f1_macro"]),
        xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold",
    )
    ax.set_xlabel("Trial de Optuna (TPE)")
    ax.set_ylabel("F1 macro en validación")
    ax.set_title(f"Resultados de búsqueda de hiperparámetros — {familia.upper()} ({len(df)} trials)")
    ax.set_ylim(max(0.0, y.min() - 0.1), min(1.05, y.max() + 0.08))
    ax.legend()
    plt.tight_layout()
    fig.savefig(fig_dir / f"busqueda_{familia}.png", dpi=dpi)
    plt.close(fig)


def fig_semillas(res_dir: Path, fig_dir: Path, dpi=180, demo=False):
    dfs = []
    for fam in ["cnn", "transfer"]:
        p = C.ruta_entrada(RAIZ_G[0], "resultados", f"semillas_{fam}.csv", demo)
        if p.exists():
            dfs.append(pd.read_csv(p))
    df = pd.concat(dfs, ignore_index=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.5))
    fams = ["cnn", "transfer"]
    labels = ["CNN desde cero", "Transfer Learning"]
    data_f1 = [df.loc[df["familia"] == f, "test_f1_macro"].to_numpy() for f in fams]
    data_acc = [df.loc[df["familia"] == f, "test_acc"].to_numpy() for f in fams]

    for ax, dat, met in [(ax1, data_f1, "F1 macro en prueba"), (ax2, data_acc, "Exactitud en prueba")]:
        bp = ax.boxplot(dat, tick_labels=labels, patch_artist=True, widths=0.45)
        for patch, col in zip(bp["boxes"], ["#ff7f0e", "#1f77b4"]):
            patch.set_facecolor(col)
            patch.set_alpha(0.6)
        for i, vals in enumerate(dat, start=1):
            jitter = np.random.default_rng(0).normal(0, 0.04, size=len(vals))
            ax.scatter(np.full_like(vals, i) + jitter, vals, color="black", s=16, alpha=0.6, zorder=3)
        ax.set_ylabel(met)
        ax.set_title(f"Variabilidad entre {len(dat[0])} semillas — {met}")

    plt.tight_layout()
    fig.savefig(fig_dir / "comparacion_semillas.png", dpi=dpi)
    plt.close(fig)


def fig_arquitectura_transfer(cfg: dict, fig_dir: Path, dpi=180):
    bb = cfg["backbone"]
    uf = cfg["unfreeze_blocks"]

    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4)
    ax.axis("off")

    bloques = [
        (0.3, 1.3, 1.7, 1.4, "#e8f4f8", "Entrada\nRGB 224×224×3\n(Norm. ImageNet)"),
        (2.4, 1.3, 2.3, 1.4, "#d9ead3", f"Backbone ImageNet\n{bb}\n(Bloques iniciales\ncongelados)"),
        (5.1, 1.3, 2.3, 1.4, "#fce5cd", f"Ajuste fino\nÚltimos {uf if uf>0 else 'todos'}\nbloques descongelados\n(lr={cfg['lr_backbone']:.1e})"),
        (7.8, 1.3, 1.9, 1.4, "#ead1dc", f"Cabeza MLP\nDropout({cfg['dropout']:.2f})\nLinear→128→ReLU\nLinear→5"),
        (10.1, 1.3, 1.6, 1.4, "#cfe2f3", "Salida\nSoftmax (5 clases)\n+ P(alerta|x)"),
    ]
    for x, y, w, h, col, txt in bloques:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1", fc=col, ec="#333333", lw=1.3)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.5, fontweight="bold")

    for x0, x1 in [(2.0, 2.4), (4.7, 5.1), (7.4, 7.8), (9.7, 10.1)]:
        ax.annotate("", xy=(x1, 2.0), xytext=(x0, 2.0), arrowprops=dict(arrowstyle="->", lw=1.8, color="#333333"))

    ax.set_title(f"Arquitectura de Transfer Learning ({bb}) con ajuste fino diferencial", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(fig_dir / "arquitectura_transfer.png", dpi=dpi)
    plt.close(fig)


def _canal_final(cfg):
    ch = int(cfg["canales_base"])
    for _ in range(int(cfg["n_bloques"]) - 1):
        ch = min(ch * int(cfg.get("factor_canales", 2)), int(cfg.get("canales_max", 256)))
    return ch


def fig_arquitectura_cnn(cfg: dict, fig_dir: Path, dpi=180):
    cb = cfg["canales_base"]
    nb = cfg["n_bloques"]

    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4)
    ax.axis("off")

    bloques = [
        (0.3, 1.3, 1.7, 1.4, "#e8f4f8", "Entrada\nRGB 224×224×3"),
        (2.4, 1.3, 2.5, 1.4, "#fff2cc", f"{nb} Bloques Conv\nConv{int(cfg.get('kernel', 3))}×{int(cfg.get('kernel', 3))} + BN + ReLU\n+ MaxPool(2×2)\nCanales: {cb}→{_canal_final(cfg)}"),
        (5.3, 1.3, 1.9, 1.4, "#d9ead3", "Global Avg Pool\nAdaptiveAvgPool\n(1×1)"),
        (7.6, 1.3, 2.0, 1.4, "#ead1dc", f"Clasificador\nDropout({cfg['dropout']:.2f})\nLinear→ReLU→5"),
        (10.0, 1.3, 1.7, 1.4, "#cfe2f3", "Salida\nSoftmax\n(5 clases)"),
    ]
    for x, y, w, h, col, txt in bloques:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1", fc=col, ec="#333333", lw=1.3)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.5, fontweight="bold")

    for x0, x1 in [(2.0, 2.4), (4.9, 5.3), (7.2, 7.6), (9.6, 10.0)]:
        ax.annotate("", xy=(x1, 2.0), xytext=(x0, 2.0), arrowprops=dict(arrowstyle="->", lw=1.8, color="#333333"))

    ax.set_title("Arquitectura CNN desde cero (referencia Parte A)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(fig_dir / "arquitectura_cnn.png", dpi=dpi)
    plt.close(fig)


RAIZ_G = [C.RAIZ_MOD]   # raiz del modulo (se actualiza en main)


def main():
    ap = argparse.ArgumentParser()
    C.agregar_args_cfg(ap)
    args = ap.parse_args()
    cfg = C.cfg_desde_args(args)
    raiz, demo = Path(args.raiz), args.demo
    RAIZ_G[0] = raiz
    cfg_datos, cfg_alertas = cfg["datos"], {"alertas": cfg["alertas"]["alertas"]}
    fg = cfg["evaluacion"]["figuras"]
    dpi, ncols = int(fg["dpi"]), int(fg["columnas_ejemplos"])
    res_dir = C.dir_salida(raiz, "resultados", demo)
    fig_dir = C.dir_salida(raiz, "figuras", demo)
    clases = cfg_datos["clases"]
    ev = cfg["evaluacion"]["evaluacion"]
    fam_ej = ev["familia_ejemplos"]

    fig_matriz_confusion(res_dir, fig_dir, clases, dpi, fam_ej)
    fig_politica_alertas(res_dir, fig_dir, cfg_alertas, dpi)
    if cfg["_hay_imagenes"]:
        fig_ejemplos_10(res_dir / "ejemplos_aciertos_10.csv",
                        f"{ev['n_ejemplos']} imágenes bien clasificadas en prueba ({fam_ej})",
                        fig_dir / "ejemplos_aciertos_10.png", cfg_datos["imagen"]["tamano"], ncols, dpi)
        fig_ejemplos_10(res_dir / "ejemplos_errores_10.csv",
                        f"{ev['n_ejemplos']} imágenes mal clasificadas en prueba ({fam_ej})",
                        fig_dir / "ejemplos_errores_10.png", cfg_datos["imagen"]["tamano"], ncols, dpi)
    else:
        print("(Sin imágenes crudas en esta máquina: se omiten ejemplos_aciertos_10.png y ejemplos_errores_10.png.)")
    for fam in ["cnn", "transfer"]:
        if C.ruta_entrada(raiz, "resultados", f"busqueda_{fam}.csv", demo).exists():
            fig_busqueda(res_dir, fig_dir, fam, dpi, demo)
        if any(C.ruta_entrada(raiz, "resultados", f"curva_{fam}_{k}.json", demo).exists() for k in ("mejor", "semilla0")):
            fig_curvas(res_dir, fig_dir, fam, dpi, demo)
    fig_semillas(res_dir, fig_dir, dpi, demo)
    fig_arquitectura_transfer(cfg["transfer"], fig_dir, dpi)
    fig_arquitectura_cnn(cfg["cnn"], fig_dir, dpi)
    print(f"Figuras generadas en {fig_dir}")


if __name__ == "__main__":
    main()
