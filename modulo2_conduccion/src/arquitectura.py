"""Resumen de las arquitecturas configuradas (no necesita imágenes).

Construye la CNN desde cero y el Transfer Learning con los hiperparámetros efectivos
(config/modelos.yaml + mejor_*.yaml + --set), cuenta parámetros entrenables, hace un paso hacia
adelante con un lote sintético y comprueba si los pesos guardados (modelos/*_mejor.pt) son
compatibles. Sirve para mostrar en vivo el efecto de canales_base, n_bloques, kernel,
unfreeze_blocks, backbone, dropout, unidades_densas, etc.

Uso: python modulo2_conduccion/src/arquitectura.py [--set cnn.n_bloques=3] [--set transfer.unfreeze_blocks=1]
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun_m2 as C  # noqa: E402
import modelos as M  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    C.agregar_args_cfg(ap)
    args = ap.parse_args()
    cfg = C.cfg_desde_args(args)
    raiz = Path(args.raiz)
    n_clases = len(cfg["datos"]["clases"])
    t = int(cfg["datos"]["imagen"]["tamano"])
    x = torch.randn(4, 3, t, t)
    print(f"=== Arquitecturas efectivas (entrada {t}x{t}, {n_clases} clases) ===")
    for fam in C.FAMILIAS:
        c = cfg[fam]
        pre = False  # solo estructura: no se descargan pesos
        model = M.crear_modelo(fam, c, n_clases=n_clases, pretrained=pre).eval()
        ent, tot = M.contar_parametros(model)
        t0 = time.time()
        with torch.no_grad():
            salida = model(x)
        dt = (time.time() - t0) * 1000
        clave = ("canales_base", "n_bloques", "kernel", "dropout", "unidades_densas") if fam == "cnn" else \
                ("backbone", "unfreeze_blocks", "dropout", "unidades_cabeza")
        print(f"[{fam}] " + ", ".join(f"{k}={c.get(k)}" for k in clave))
        print(f"       parámetros entrenables={ent:,} de {tot:,} | salida={tuple(salida.shape)} | forward CPU lote 4: {dt:.0f} ms")
        ck = C.ruta_entrada(raiz, "modelos", f"{fam}_mejor.pt", args.demo)
        if ck.exists():
            try:
                model.load_state_dict(torch.load(ck, map_location="cpu"))
                print(f"       pesos {ck.name}: compatibles con esta arquitectura")
            except RuntimeError:
                print(f"       pesos {ck.name}: NO compatibles (arquitectura distinta de la entrenada; hay que reentrenar)")


if __name__ == "__main__":
    main()
