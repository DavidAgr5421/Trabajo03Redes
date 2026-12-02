"""Preparación de datos y partición sin fuga (dHash + Union-Find).

Descomprime el dataset si es necesario, inspecciona clases y resoluciones,
calcula SHA-256 y dHash (64 bits) de cada imagen, agrupa imágenes iguales o
casi idénticas (distancia de Hamming <= max_hamming_dist) y realiza un
particionado estratificado por clúster (train 70% / val 15% / test 15%).

Uso: python modulo2_conduccion/src/preparar_datos.py [--set max_hamming_dist=4] [--set particiones.semilla_split=7]
(con --demo escribe en data/processed/demo/ para no pisar particiones.csv)
"""
import argparse
import hashlib
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun_m2 as C  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def extraer_zip_si_falta(raw_dir: Path, exts=EXTS):
    zips = list(raw_dir.glob("*.zip"))
    if not zips:
        return
    # Verificar si ya hay imágenes extraídas
    imgs = [p for p in raw_dir.rglob("*") if p.suffix.lower() in exts]
    if len(imgs) > 100:
        return
    zpath = zips[0]
    print(f"Extrayendo {zpath.name} ...")
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extractall(raw_dir)
    print("Extracción completada.")


def calcular_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Diferencia perceptual dHash de 64 bits (hash_size=8)."""
    img = ImageOps.exif_transpose(img).convert("L").resize(
        (hash_size + 1, hash_size), Image.Resampling.LANCZOS
    )
    arr = np.asarray(img, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return bits


def calcular_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))
        self.r = [0] * n

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.r[ra] < self.r[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        if self.r[ra] == self.r[rb]:
            self.r[ra] += 1


def agrupar_casi_duplicados(hashes: np.ndarray, sha256s: list[str], max_dist: int) -> np.ndarray:
    """Agrupa imágenes con SHA-256 idéntico o dHash con distancia Hamming <= max_dist."""
    n = len(hashes)
    uf = UnionFind(n)

    # 1) Duplicados exactos por SHA-256
    por_sha = defaultdict(list)
    for i, s in enumerate(sha256s):
        por_sha[s].append(i)
    for idxs in por_sha.values():
        for k in range(1, len(idxs)):
            uf.union(idxs[0], idxs[k])

    # 2) Casi-duplicados por dHash (comparación vectorizada por bloques)
    if max_dist >= 0:
        h_u64 = hashes.astype(np.uint64)
        bs = 512
        for i in range(0, n, bs):
            sub = h_u64[i:i + bs, None]  # (bs, 1)
            xor = sub ^ h_u64[None, :]   # (bs, n)
            # Contar bits en 1 (popcount uint64 rápido con vista uint8)
            bytes_view = xor.view(np.uint8).reshape(xor.shape[0], xor.shape[1], 8)
            # Lookup table de popcount para 0..255
            if i == 0:
                lut = np.array([bin(x).count("1") for x in range(256)], dtype=np.uint8)
            dist = lut[bytes_view].sum(axis=2)
            rows, cols = np.where(dist <= max_dist)
            for r, c in zip(rows, cols):
                gi = i + int(r)
                if c > gi:
                    uf.union(gi, int(c))

    raices = [uf.find(i) for i in range(n)]
    mapa = {}
    grupos = np.empty(n, dtype=int)
    for i, r in enumerate(raices):
        if r not in mapa:
            mapa[r] = len(mapa)
        grupos[i] = mapa[r]
    return grupos


def main():
    ap = argparse.ArgumentParser()
    C.agregar_args_cfg(ap)
    args = ap.parse_args()
    cfg = C.cfg_desde_args(args)["datos"]
    exts = {e.lower() for e in cfg["dataset"].get("extensiones", sorted(EXTS))}
    pc = cfg["particiones"]
    if abs(pc["train"] + pc["val"] + pc["test"] - 1.0) > 1e-6:
        raise SystemExit(f"ERROR: particiones.train+val+test debe sumar 1 (suman {pc['train'] + pc['val'] + pc['test']:g})")

    raw_dir = C.RAIZ_REPO / cfg["dataset"]["raw_dir"]
    proc_dir = C.RAIZ_REPO / cfg["dataset"]["processed_dir"]
    if args.demo:
        proc_dir = proc_dir / "demo"
    proc_dir.mkdir(parents=True, exist_ok=True)

    extraer_zip_si_falta(raw_dir, exts)

    # Escanear imágenes
    registros = []
    clases_canonicas = cfg["clases"]
    clase_a_idx = {c: i for i, c in enumerate(clases_canonicas)}

    imgs = sorted([p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts])
    print(f"Imágenes encontradas en {raw_dir}: {len(imgs)}")
    if not imgs:
        raise FileNotFoundError(f"No se encontraron imágenes en {raw_dir}")

    resoluciones = Counter()
    corruptas = 0
    for p in tqdm(imgs, desc="Leyendo metadatos y dHash"):
        try:
            clase = C.normalizar_nombre_clase(p.parent.name)
        except ValueError:
            # Intentar con el abuelo por si hay subcarpetas
            try:
                clase = C.normalizar_nombre_clase(p.parent.parent.name)
            except ValueError:
                continue
        try:
            with Image.open(p) as im:
                w, h = im.size
                dhash = calcular_dhash(im, cfg["deduplicacion"]["hash_size"])
            sha = calcular_sha256(p)
            resoluciones[f"{w}x{h}"] += 1
            registros.append({
                "ruta_rel": str(p.relative_to(C.RAIZ_REPO)).replace("\\", "/"),
                "clase": clase,
                "clase_idx": clase_a_idx[clase],
                "ancho": w,
                "alto": h,
                "sha256": sha,
                "dhash": dhash,
            })
        except Exception as e:
            corruptas += 1
            print(f"  Imagen corrupta omitida {p.name}: {e}")

    df = pd.DataFrame(registros)
    print(f"Total válidas: {len(df)} (corruptas omitidas: {corruptas})")

    # Agrupar duplicados y casi-duplicados
    hashes = df["dhash"].to_numpy(dtype=np.uint64)
    grupos = agrupar_casi_duplicados(
        hashes, df["sha256"].tolist(), cfg["deduplicacion"]["max_hamming_dist"]
    )
    df["cluster_id"] = grupos
    n_clusters = int(df["cluster_id"].nunique())
    n_dups_exactos = int(len(df) - df["sha256"].nunique())
    print(f"Clústeres únicos (dHash <= {cfg['deduplicacion']['max_hamming_dist']}): {n_clusters} "
          f"(duplicados exactos SHA-256: {n_dups_exactos})")

    # Particionar por clúster de forma estratificada y balanceada en número de imágenes por clase
    cluster_info = (
        df.groupby("cluster_id")
        .agg(clase_idx=("clase_idx", lambda s: int(s.mode().iloc[0])), n_imgs=("clase_idx", "size"))
        .reset_index()
    )
    p_train = cfg["particiones"]["train"]
    p_val = cfg["particiones"]["val"]
    p_test = cfg["particiones"]["test"]
    rng = np.random.default_rng(cfg["particiones"]["semilla_split"])

    c_train, c_val, c_test = set(), set(), set()
    for c_idx, grp in cluster_info.groupby("clase_idx"):
        # Ordenar clústeres de mayor a menor (con desempate aleatorio) para balancear conteo de imágenes
        perm = rng.permutation(len(grp))
        grp = grp.iloc[perm].sort_values("n_imgs", ascending=False)
        tot = grp["n_imgs"].sum()
        objetivos = {"train": p_train * tot, "val": p_val * tot, "test": p_test * tot}
        actuales = {"train": 0, "val": 0, "test": 0}
        destinos = {"train": c_train, "val": c_val, "test": c_test}
        for _, row in grp.iterrows():
            # Asignar al split con mayor déficit relativo respecto a su objetivo
            mejor = max(actuales.keys(), key=lambda k: (objetivos[k] - actuales[k]) / max(1.0, objetivos[k]))
            destinos[mejor].add(int(row["cluster_id"]))
            actuales[mejor] += int(row["n_imgs"])

    def asignar_split(cid):
        if cid in c_train:
            return "train"
        if cid in c_val:
            return "val"
        return "test"

    df["particion"] = df["cluster_id"].map(asignar_split)

    # Verificación estricta de cero fuga entre particiones
    shas_tr = set(df.loc[df["particion"] == "train", "sha256"])
    shas_va = set(df.loc[df["particion"] == "val", "sha256"])
    shas_te = set(df.loc[df["particion"] == "test", "sha256"])
    assert len(shas_tr & shas_va) == 0, "Fuga SHA-256 train-val"
    assert len(shas_tr & shas_te) == 0, "Fuga SHA-256 train-test"
    assert len(shas_va & shas_te) == 0, "Fuga SHA-256 val-test"

    # Guardar dhash como hex string para evitar problemas de uint64 en CSV
    df["dhash_hex"] = df["dhash"].apply(lambda x: f"{x:016x}")
    df.drop(columns=["dhash"]).to_csv(proc_dir / "particiones.csv", index=False)

    # Resumen estadístico
    dist_clases = df.groupby(["clase", "particion"]).size().unstack(fill_value=0).to_dict(orient="index")
    resumen = {
        "n_imagenes_total": int(len(df)),
        "n_corruptas_omitidas": int(corruptas),
        "n_clases": len(clases_canonicas),
        "clases": clases_canonicas,
        "n_duplicados_exactos_sha256": n_dups_exactos,
        "n_clusters_dhash": n_clusters,
        "max_hamming_dist": cfg["deduplicacion"]["max_hamming_dist"],
        "particiones_conteo": df["particion"].value_counts().to_dict(),
        "distribucion_clase_particion": dist_clases,
        "resoluciones_top10": dict(resoluciones.most_common(10)),
        "ancho_min_med_max": [int(df["ancho"].min()), int(df["ancho"].median()), int(df["ancho"].max())],
        "alto_min_med_max": [int(df["alto"].min()), int(df["alto"].median()), int(df["alto"].max())],
        "fuga_sha256_verificada": 0,
    }
    C.guardar_json(resumen, proc_dir / "resumen_datos.json")
    print("\nDistribución por clase y partición:")
    print(df.groupby(["clase", "particion"]).size().unstack(fill_value=0))
    print(f"\nGuardado en {proc_dir / 'particiones.csv'} y {proc_dir / 'resumen_datos.json'}")


if __name__ == "__main__":
    main()
