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


def _cargar_tensor_uint8(df: pd.DataFrame, raiz_repo: Path) -> torch.Tensor:
    """Carga todas las imágenes del DataFrame en un tensor uint8 (N, 3, 256, 256)."""
    def _leer(row):
        if "ruta_cache" in row and pd.notna(row["ruta_cache"]):
            p = raiz_repo / row["ruta_cache"]
            with Image.open(p) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        else:
            p = raiz_repo / row["ruta_rel"]
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im).convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
                arr = np.asarray(im, dtype=np.uint8)
        return np.transpose(arr, (2, 0, 1))  # (3, H, W)

    rows = [r for _, r in df.iterrows()]
    with ThreadPoolExecutor(max_workers=8) as ex:
        arrs = list(ex.map(_leer, rows))
    return torch.from_numpy(np.stack(arrs, axis=0))


def construir_transformaciones_gpu(tamano=224, mean=(0.485, 0.456, 0.406),
                                   std=(0.229, 0.224, 0.225), aug_strength="medium"):
    """Transformaciones v2 ejecutadas directamente sobre tensores en GPU."""
    if aug_strength == "light":
        aug = [
            v2.Resize((tamano, tamano), antialias=True),
            v2.RandomRotation(degrees=8),
            v2.ColorJitter(brightness=0.15, contrast=0.15),
        ]
    elif aug_strength == "strong":
        aug = [
            v2.RandomResizedCrop(tamano, scale=(0.75, 1.0), ratio=(0.9, 1.1), antialias=True),
            v2.RandomRotation(degrees=15),
            v2.RandomHorizontalFlip(p=0.3),
            v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.25, hue=0.05),
        ]
    else:  # medium
        aug = [
            v2.RandomResizedCrop(tamano, scale=(0.82, 1.0), ratio=(0.9, 1.1), antialias=True),
            v2.RandomRotation(degrees=12),
            v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
        ]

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

    if csv_path not in _MEM_CACHE:
        df = pd.read_csv(csv_path)
        splits = {}
        for sp in ("train", "val", "test"):
            sub = df[df["particion"] == sp].reset_index(drop=True)
            x_u8 = _cargar_tensor_uint8(sub, C.RAIZ_REPO)
            y_i64 = torch.tensor(sub["clase_idx"].to_numpy(), dtype=torch.long)
            idx_i64 = torch.arange(len(sub), dtype=torch.long)
            splits[sp] = TensorDataset(x_u8, y_i64, idx_i64)
        _MEM_CACHE[csv_path] = (splits, df)

    splits, df = _MEM_CACHE[csv_path]
    pin = torch.cuda.is_available()
    dl_train = DataLoader(splits["train"], batch_size=batch_size, shuffle=True, pin_memory=pin)
    dl_val = DataLoader(splits["val"], batch_size=batch_size, shuffle=False, pin_memory=pin)
    dl_test = DataLoader(splits["test"], batch_size=batch_size, shuffle=False, pin_memory=pin)
    return dl_train, dl_val, dl_test, df
