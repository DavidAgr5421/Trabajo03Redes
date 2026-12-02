"""Características de una ResNet18 preentrenada en ImageNet y congelada (Módulo 2, Parte A).

Se extraen una sola vez y se guardan en resultados/features_resnet18.npz. Las reutilizan
el modelo de referencia (referencia_logreg.py) y la verificación de fuga (verificar_fuga.py).

Usa el MISMO preprocesamiento de evaluación que las redes (datos_imagen.py, 224 px,
normalización ImageNet) y las mismas particiones (particiones.csv). El orden de las filas
de cada partición es el de particiones.csv filtrado por partición.

Además de las características normales se guardan las del espejo horizontal de val y test,
para detectar copias aumentadas con volteo.

Uso: python modulo2_conduccion/src/caracteristicas.py [--recalcular] [--demo] [--set extraccion.batch=64]
(extraer requiere las imágenes; si la caché ya existe no hace falta nada más)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun_m2 as C  # noqa: E402

SPLITS = ("train", "val", "test")


EXT_DEFECTO = {"batch": 128, "batch_cargador": 64, "semilla": 0}


def ruta_cache(raiz, demo=False) -> Path:
    """Caché a leer: en demo la de resultados/demo si existe; si no, la final."""
    return C.ruta_entrada(raiz, "resultados", "features_resnet18.npz", demo)


def _extraer(model, dataset, eval_tf, device, flip=False, bs=128):
    import torch
    from torch.utils.data import DataLoader

    model.eval()
    salida = []
    with torch.no_grad():
        for x, _, _ in DataLoader(dataset, batch_size=bs, shuffle=False):
            x = x.to(device)
            if flip:
                x = torch.flip(x, dims=[3])  # espejo horizontal (eje del ancho)
            salida.append(model(eval_tf(x)).float().cpu().numpy())
    return np.concatenate(salida)


def extraer_y_guardar(cfg_datos: dict, raiz, demo=False, ext=None) -> None:
    import torch.nn as nn
    from torchvision import models

    import datos_imagen as D  # noqa: E402

    ext = {**EXT_DEFECTO, **(ext or {})}
    if not C.hay_imagenes(cfg_datos):
        raise SystemExit("ERROR: no hay imágenes en esta máquina para extraer características "
                         "(usa la caché resultados/features_resnet18.npz o descarga el dataset).")
    C.fijar_semilla(int(ext["semilla"]))
    device = C.obtener_dispositivo("auto")
    img = cfg_datos["imagen"]
    _, eval_tf = D.construir_transformaciones_gpu(
        tamano=img["tamano"], mean=tuple(img["mean"]), std=tuple(img["std"]), aumento=cfg_datos["aumento"]
    )
    dl_tr, dl_va, dl_te, _ = D.crear_dataloaders(cfg_datos, batch_size=int(ext["batch_cargador"]))
    bs = int(ext["batch"])

    net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)  # mismos pesos que Transfer
    net.fc = nn.Identity()  # vector de 512 características
    for p in net.parameters():
        p.requires_grad = False
    net.to(device)

    t0 = time.time()
    out = {
        "X_train": _extraer(net, dl_tr.dataset, eval_tf, device, bs=bs),
        "X_val": _extraer(net, dl_va.dataset, eval_tf, device, bs=bs),
        "X_test": _extraer(net, dl_te.dataset, eval_tf, device, bs=bs),
        "Xf_val": _extraer(net, dl_va.dataset, eval_tf, device, flip=True, bs=bs),
        "Xf_test": _extraer(net, dl_te.dataset, eval_tf, device, flip=True, bs=bs),
    }
    out["tiempo_extraccion_s"] = np.array(round(time.time() - t0, 2))
    destino = C.dir_salida(raiz, "resultados", demo) / "features_resnet18.npz"
    np.savez_compressed(destino, **out)
    print(f"Características guardadas en {destino} ({out['tiempo_extraccion_s']} s)")


def cargar(cfg_datos: dict, raiz, recalcular: bool = False, demo: bool = False, ext=None) -> dict:
    """Devuelve {'X': {split: array}, 'Xf': {val, test}, 'df': {split: DataFrame}}."""
    path = ruta_cache(raiz, demo)
    if recalcular or not path.exists():
        extraer_y_guardar(cfg_datos, raiz, demo, ext)
        path = ruta_cache(raiz, demo)
    z = np.load(path)

    proc_dir = C.RAIZ_REPO / cfg_datos["dataset"]["processed_dir"]
    df = pd.read_csv(proc_dir / "particiones.csv")
    dfs = {sp: df[df["particion"] == sp].reset_index(drop=True) for sp in SPLITS}
    X = {sp: z[f"X_{sp}"] for sp in SPLITS}
    for sp in SPLITS:
        if len(X[sp]) != len(dfs[sp]):
            raise ValueError(
                f"La caché de características ({sp}: {len(X[sp])}) no coincide con "
                f"particiones.csv ({len(dfs[sp])}). Ejecuta con --recalcular."
            )
    return {"X": X, "Xf": {"val": z["Xf_val"], "test": z["Xf_test"]}, "df": dfs}


def main():
    ap = argparse.ArgumentParser()
    C.agregar_args_cfg(ap)
    ap.add_argument("--recalcular", action="store_true")
    args = ap.parse_args()
    cfg = C.cfg_desde_args(args)
    cargar(cfg["datos"], Path(args.raiz), recalcular=args.recalcular, demo=args.demo, ext=cfg["referencia"]["extraccion"])


if __name__ == "__main__":
    main()
