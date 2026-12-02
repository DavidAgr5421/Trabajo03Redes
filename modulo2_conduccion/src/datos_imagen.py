"""Datasets en memoria RAM y transformaciones en GPU (v2) para Módulo 2."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from torchvision.transforms import v2

import comun_m2 as C

_MEM_CACHE = {}


def _cargar_tensor_uint8(df: pd.DataFrame, raiz_repo: Path, lado: int = 256, hilos: int = 8) -> torch.Tensor:
    """Carga todas las imágenes del DataFrame en un tensor uint8 (N, 3, lado, lado)."""
    def _leer(row):
        if "ruta_cache" in row and pd.notna(row["ruta_cache"]):
            p = raiz_repo / row["ruta_cache"]
            with Image.open(p) as im:
                im = im.convert("RGB")
                if im.size != (lado, lado):
                    im = im.resize((lado, lado), Image.Resampling.BILINEAR)
                arr = np.asarray(im, dtype=np.uint8)
        else:
            p = raiz_repo / row["ruta_rel"]
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im).convert("RGB").resize((lado, lado), Image.Resampling.BILINEAR)
                arr = np.asarray(im, dtype=np.uint8)
        return np.transpose(arr, (2, 0, 1))  # (3, H, W)

    rows = [r for _, r in df.iterrows()]
    with ThreadPoolExecutor(max_workers=max(1, int(hilos))) as ex:
        arrs = list(ex.map(_leer, rows))
    return torch.from_numpy(np.stack(arrs, axis=0))


def _submuestrear(sub: pd.DataFrame, n, semilla: int) -> pd.DataFrame:
    """Subconjunto estratificado por clase de tamaño ~n (None = todo)."""
    if n is None or int(n) >= len(sub):
        return sub
    frac = int(n) / len(sub)
    partes = [g.sample(n=max(1, round(len(g) * frac)), random_state=semilla)
              for _, g in sub.groupby("clase_idx")]
    return pd.concat(partes).sort_index().reset_index(drop=True)


def construir_transformaciones_gpu(tamano=224, mean=(0.485, 0.456, 0.406),
                                   std=(0.229, 0.224, 0.225), aug_strength="medium", aumento=None):
    """Transformaciones v2 ejecutadas directamente sobre tensores en GPU.

    'aumento' es la sección aumento de datos.yaml; aug_strength elige el nivel (light/medium/strong/...).
    """
    if aumento is None:
        aumento = C.leer_yaml(C.RAIZ_MOD / "config" / "datos.yaml")["aumento"]
    if aug_strength not in aumento:
        raise SystemExit(f"ERROR: aug_strength={aug_strength!r} no existe. Niveles en datos.yaml: {', '.join(aumento)}")
    a = aumento[aug_strength]
    if a.get("recorte_escala"):
        aug = [v2.RandomResizedCrop(tamano, scale=tuple(a["recorte_escala"]),
                                    ratio=tuple(a.get("recorte_ratio", (0.9, 1.1))), antialias=True)]
    else:
        aug = [v2.Resize((tamano, tamano), antialias=True)]
    if a.get("rotacion", 0):
        aug.append(v2.RandomRotation(degrees=a["rotacion"]))
    if a.get("flip_h", 0):
        aug.append(v2.RandomHorizontalFlip(p=a["flip_h"]))
    if any(a.get(k, 0) for k in ("brillo", "contraste", "saturacion", "matiz")):
        aug.append(v2.ColorJitter(brightness=a.get("brillo", 0), contrast=a.get("contraste", 0),
                                  saturation=a.get("saturacion", 0), hue=a.get("matiz", 0)))

    train_tf = v2.Compose(
        aug + [v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean=mean, std=std)]
    )
    eval_tf = v2.Compose([
        v2.Resize((tamano, tamano), antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=mean, std=std),
    ])
    return train_tf, eval_tf


def construir_transformaciones(tamano=224, mean=(0.485, 0.456, 0.406),
                               std=(0.229, 0.224, 0.225), aug_strength="medium"):
    """Transformaciones PIL para inferencia individual (ej. Grad-CAM)."""
    eval_tf = transforms.Compose([
        transforms.Resize((tamano, tamano)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return eval_tf, eval_tf


def crear_dataloaders(cfg_datos, batch_size=32, aug_strength="medium", num_workers=0):
    proc_dir = C.RAIZ_REPO / cfg_datos["dataset"]["processed_dir"]
    csv_path = str((proc_dir / "particiones.csv").resolve())
    mu = cfg_datos.get("muestreo", {}) or {}
    img = cfg_datos["imagen"]
    clave = (csv_path, mu.get("max_train"), mu.get("max_val"), mu.get("max_test"), mu.get("semilla", 0),
             img.get("tamano_cache", 256))

    if clave not in _MEM_CACHE:
        df = pd.read_csv(csv_path)
        splits = {}
        for sp in ("train", "val", "test"):
            sub = df[df["particion"] == sp].reset_index(drop=True)
            sub = _submuestrear(sub, mu.get(f"max_{sp}"), int(mu.get("semilla", 0)))
            x_u8 = _cargar_tensor_uint8(sub, C.RAIZ_REPO, int(img.get("tamano_cache", 256)),
                                        int(img.get("hilos_carga", 8)))
            y_i64 = torch.tensor(sub["clase_idx"].to_numpy(), dtype=torch.long)
            idx_i64 = torch.arange(len(sub), dtype=torch.long)
            splits[sp] = TensorDataset(x_u8, y_i64, idx_i64)
        _MEM_CACHE[clave] = (splits, df)

    splits, df = _MEM_CACHE[clave]
    pin = torch.cuda.is_available()
    nw = int(num_workers)
    kw = dict(pin_memory=pin, num_workers=nw, persistent_workers=nw > 0)
    dl_train = DataLoader(splits["train"], batch_size=batch_size, shuffle=True, **kw)
    dl_val = DataLoader(splits["val"], batch_size=batch_size, shuffle=False, **kw)
    dl_test = DataLoader(splits["test"], batch_size=batch_size, shuffle=False, **kw)
    return dl_train, dl_val, dl_test, df
