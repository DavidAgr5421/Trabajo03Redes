"""Prepara particiones.csv para correr en Colab con el dataset crudo recién descargado.

1) Quita la columna ruta_cache (la caché images_256 no está en el repositorio): así
   datos_imagen.py lee las imágenes crudas desde ruta_rel y las reduce a 256x256.
2) Verifica que cada imagen del CSV exista en data/raw y que su SHA-256 coincida con el
   registrado por quien creó las particiones. Si coincide todo, es EL MISMO dataset.
3) Si un archivo no está en la ruta esperada, lo busca por SHA-256 y corrige ruta_rel.

No modifica ninguna partición (cluster_id, particion). Guarda una copia del CSV original en
particiones.original.csv. NO hagas commit del CSV modificado: es solo para tu sesión de Colab.

Uso: python modulo2_conduccion/src/preparar_colab.py [--raw RUTA_A_data/raw]
"""
import argparse
import hashlib
import shutil
import sys
from pathlib import Path

import pandas as pd

RAIZ_MOD = Path(__file__).resolve().parents[1]
RAIZ_REPO = RAIZ_MOD.parent
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(RAIZ_MOD / "data" / "raw"))
    ap.add_argument("--csv", default=str(RAIZ_MOD / "data" / "processed" / "particiones.csv"))
    args = ap.parse_args()
    raw, csv = Path(args.raw), Path(args.csv)

    df = pd.read_csv(csv)
    respaldo = csv.with_name("particiones.original.csv")
    if not respaldo.exists():
        shutil.copy(csv, respaldo)

    if "ruta_cache" in df.columns:
        df = df.drop(columns=["ruta_cache"])
        print("Columna ruta_cache eliminada (se usarán las imágenes crudas).")
    df["ruta_rel"] = df["ruta_rel"].str.replace("\\", "/", regex=False)

    ok, pendientes = 0, []
    for i, fila in df.iterrows():
        p = RAIZ_REPO / fila["ruta_rel"]
        if p.exists() and sha256(p) == fila["sha256"]:
            ok += 1
        else:
            pendientes.append(i)
        if (i + 1) % 1000 == 0:
            print(f"  verificadas {i + 1}/{len(df)}", flush=True)

    remapeadas, no_encontradas = 0, []
    if pendientes:
        print(f"{len(pendientes)} archivos no coinciden en la ruta esperada; buscando por SHA-256 en {raw} ...")
        indice = {}
        for p in raw.rglob("*"):
            if p.is_file() and p.suffix.lower() in EXTS:
                indice.setdefault(sha256(p), p)
        for i in pendientes:
            p = indice.get(df.loc[i, "sha256"])
            if p is None:
                no_encontradas.append(i)
            else:
                df.loc[i, "ruta_rel"] = p.relative_to(RAIZ_REPO).as_posix()
                remapeadas += 1

    df.to_csv(csv, index=False)
    print(f"\nImágenes en particiones.csv: {len(df)}")
    print(f"  Coinciden en su ruta (SHA-256 idéntico): {ok}")
    print(f"  Reubicadas por SHA-256:                  {remapeadas}")
    print(f"  NO encontradas:                          {len(no_encontradas)}")
    if no_encontradas:
        print("\nERROR: el dataset descargado no es el mismo que usó tu compañero para crear las particiones.")
        print("Pídele la fuente exacta (DOI/URL y versión) y descárgala de ahí.")
        sys.exit(1)
    print("\nOK: dataset verificado. Las particiones no se modificaron.")


if __name__ == "__main__":
    main()
