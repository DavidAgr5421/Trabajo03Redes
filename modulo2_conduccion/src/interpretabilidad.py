"""Interpretabilidad con Grad-CAM (Selvaraju et al., 2017) sobre aciertos y errores.

Calcula los mapas de activación ponderados por gradiente en la última capa convolucional
del mejor modelo de Transfer Learning para las 10 imágenes bien clasificadas y las 10
mal clasificadas, y genera las figuras superpuestas.

Uso: python modulo2_conduccion/src/interpretabilidad.py [--demo] [--set capa_objetivo=backbone.layer3.1]
     [--set n_ejemplos=6] [--set interpretabilidad.alpha=0.6]   (requiere las imagenes crudas)
"""
import argparse
import sys
from pathlib import Path

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun_m2 as C  # noqa: E402
import datos_imagen as D  # noqa: E402
import modelos as M  # noqa: E402


class GradCAM:
    """Grad-CAM estándar sobre una capa convolucional objetivo."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._h_fwd = target_layer.register_forward_hook(self._hook_fwd)
        self._h_bwd = target_layer.register_full_backward_hook(self._hook_bwd)

    def _hook_fwd(self, module, inp, out):
        self.activations = out.detach()

    def _hook_bwd(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generar(self, x: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        score = logits[:, class_idx].sum()
        score.backward()

        # pesos alpha_k^c = promedio espacial de d y^c / d A^k
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        c_min, c_max = cam.min(), cam.max()
        if c_max > c_min:
            cam = (cam - c_min) / (c_max - c_min)
        else:
            cam = np.zeros_like(cam)
        return cam

    def cerrar(self):
        self._h_fwd.remove()
        self._h_bwd.remove()


def _superponer(img_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45, colormap: str = "jet") -> np.ndarray:
    heatmap = plt.get_cmap(colormap)(cam)[:, :, :3]
    blend = (1 - alpha) * img_rgb + alpha * heatmap
    return np.clip(blend, 0.0, 1.0)


def _render_panel(df_ej: pd.DataFrame, gradcam: GradCAM, eval_tf, tamano: int,
                  titulo: str, salida_png: Path, ic: dict | None = None):
    ic = ic or {"alpha": 0.45, "colormap": "jet", "clase": "pred", "columnas": 5, "dpi": 180}
    n = len(df_ej)
    ncols = int(ic["columnas"])
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.6 * nrows))
    axes = np.atleast_2d(axes).ravel()
    device = next(gradcam.model.parameters()).device

    for i, (_, row) in enumerate(df_ej.iterrows()):
        path = C.RAIZ_REPO / row["ruta_rel"]
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
        im_res = im.resize((tamano, tamano), Image.Resampling.BILINEAR)
        arr_rgb = np.asarray(im_res, dtype=np.float32) / 255.0

        x = eval_tf(im).unsqueeze(0).to(device)
        cam = gradcam.generar(x, class_idx=int(row["y_pred"] if ic["clase"] == "pred" else row["y_true"]))
        vis = _superponer(arr_rgb, cam, float(ic["alpha"]), ic["colormap"])

        ax = axes[i]
        ax.imshow(vis)
        ax.axis("off")
        ax.set_title(
            f"#{i+1} Real: {row['clase_real']}\nPred: {row['clase_pred']} ({row['confianza_pred']:.2f})",
            fontsize=8.5,
            pad=6,
        )

    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.suptitle(titulo, fontsize=13, fontweight="bold", y=0.99)
    fig.subplots_adjust(top=0.89, hspace=0.28, wspace=0.08)
    salida_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(salida_png, dpi=int(ic["dpi"]), bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    C.agregar_args_cfg(ap)
    args = ap.parse_args()
    cfg = C.cfg_desde_args(args)
    raiz, demo = Path(args.raiz), args.demo
    cfg_datos, ic = cfg["datos"], cfg["evaluacion"]["interpretabilidad"]
    ev = cfg["evaluacion"]["evaluacion"]
    C.elegir(ic["clase"], ("pred", "real"), "interpretabilidad.clase")
    ic = {**ic, "clase": "pred" if ic["clase"] == "pred" else "real"}
    if not cfg["_hay_imagenes"]:
        print("(Sin imágenes crudas en esta máquina: Grad-CAM se omite; los paneles finales siguen en figuras/.)")
        return
    fam = ev["familia_ejemplos"]
    cfg_m = cfg[fam]

    device = C.obtener_dispositivo(cfg["modelos"]["comun"].get("dispositivo", "auto"))
    model = M.crear_modelo(fam, cfg_m, n_clases=len(cfg_datos["clases"]), pretrained=False)
    ckpt = C.ruta_entrada(raiz, "modelos", f"{fam}_mejor.pt", demo)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.to(device).eval()

    capa = ic["capa_objetivo"]
    if capa == "auto":
        capa_mod = model.target_layer
    else:
        try:
            capa_mod = model.get_submodule(capa)
        except AttributeError:
            raise SystemExit(f"ERROR: capa_objetivo={capa!r} no existe. Ejemplos: "
                             + ", ".join(n for n, _ in model.named_modules() if n.count(".") <= 2 and n)[:300])
    print(f"Grad-CAM sobre {fam} | capa={capa} | checkpoint={ckpt.name} | clase explicada={ic['clase']}")
    gradcam = GradCAM(model, capa_mod)
    img_cfg = cfg_datos["imagen"]
    _, eval_tf = D.construir_transformaciones(
        tamano=img_cfg["tamano"], mean=tuple(img_cfg["mean"]), std=tuple(img_cfg["std"])
    )

    fig_dir = C.dir_salida(raiz, "figuras", demo)
    aciertos = pd.read_csv(C.ruta_entrada(raiz, "resultados", "ejemplos_aciertos_10.csv", demo))
    errores = pd.read_csv(C.ruta_entrada(raiz, "resultados", "ejemplos_errores_10.csv", demo))

    _render_panel(
        aciertos, gradcam, eval_tf, img_cfg["tamano"],
        f"Grad-CAM sobre {len(aciertos)} aciertos del modelo {fam} (prueba)",
        fig_dir / "gradcam_aciertos.png", ic,
    )
    _render_panel(
        errores, gradcam, eval_tf, img_cfg["tamano"],
        f"Grad-CAM sobre {len(errores)} errores del modelo {fam} (prueba)",
        fig_dir / "gradcam_errores.png", ic,
    )
    gradcam.cerrar()
    print(f"Mapas Grad-CAM guardados en {fig_dir}")


if __name__ == "__main__":
    main()
