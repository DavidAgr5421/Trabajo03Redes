"""Capa de servicio del Módulo 2: clasificación de conducción distractiva.

Usa los modelos ya entrenados (sin reentrenar) y reutiliza el código del módulo
(`modelos.py`, `interpretabilidad.py`) y sus archivos de configuración.

Decisiones (fuentes en el repositorio):
  - Mejor modelo: Transfer Learning ResNet18 (`modelos/transfer_mejor.pt`, hiperparámetros en
    `config/mejor_transfer.yaml`); exactitud 0,9458 vs 0,7705 de la CNN (docs/resultados_parteB.md, Tabla B-2).
  - Preprocesamiento: RGB, corrección EXIF, 256x256 bilineal (como `datos_imagen._cargar_tensor_uint8`),
    luego 224x224 (`v2.Resize`, antialias), escala [0,1] y normalización ImageNet
    (`config/datos.yaml`: imagen.tamano/mean/std).
  - Regla de alerta (`politica_alertas.py`): P(alerta) = suma de P(clase) de las clases con alerta
    (Texting, Talking, Other); se alerta si P(alerta) >= umbral.
  - Umbral recomendado 0,30 (óptimo para razón de costo c_FN/c_FP = 5; `config/alertas.yaml`,
    `resultados/politica_alertas_optimos.csv`).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

RAIZ_APP = Path(__file__).resolve().parent
RAIZ_M2 = RAIZ_APP.parent / "modulo2_conduccion"
sys.path.insert(0, str(RAIZ_M2 / "src"))

import comun_m2 as C  # noqa: E402

# El Módulo 1 también tiene un `modelos.py`; si la app ya lo importó, `import modelos` devolvería el
# del Módulo 1. Se importa el del Módulo 2 aislado y se restaura sys.modules para no pisar al otro.
_modelos_previo = sys.modules.pop("modelos", None)
try:
    import modelos as M  # noqa: E402
    import interpretabilidad as I  # noqa: E402  (GradCAM y superposición)
finally:
    sys.modules.pop("modelos", None)
    if _modelos_previo is not None:
        sys.modules["modelos"] = _modelos_previo

# Nombres legibles en español, en el orden de las clases del modelo.
_NOMBRES_ES = {
    "Safe Driving": "Conducción segura",
    "Turning": "Giro / maniobra",
    "Texting on Phone": "Escribiendo en el celular",
    "Talking on the Phone": "Hablando por celular",
    "Other": "Otra actividad",
}
_ARCHIVOS = {"transfer": "transfer_mejor.pt", "cnn": "cnn_mejor.pt"}
_YAMLS = {"transfer": "mejor_transfer.yaml", "cnn": "mejor_cnn.yaml"}
_UMBRAL_RECOMENDADO = 0.30
_TAM_PREVIO = 256  # tamaño de caché usado en el entrenamiento

_cache: dict = {}


def _cfg():
    if "cfg" not in _cache:
        cfg_datos, _, cfg_alertas = C.cargar_configs(RAIZ_M2)
        _cache["cfg"] = (cfg_datos, cfg_alertas)
    return _cache["cfg"]


def clases() -> list[str]:
    """Nombres de las 5 clases en español, en el orden de salida del modelo."""
    return [_NOMBRES_ES[c] for c in _cfg()[0]["clases"]]


def grupos_alerta() -> dict:
    """{'sin_alerta': [...], 'con_alerta': [...]} con nombres en español."""
    a = _cfg()[0]["alerta"]
    return {k: [_NOMBRES_ES[c] for c in a[k]] for k in ("sin_alerta", "con_alerta")}


def umbral_recomendado() -> float:
    """Umbral 0,30: óptimo para c_FN/c_FP = 5 (alertas.yaml: razon_recomendada)."""
    return _UMBRAL_RECOMENDADO


def cargar_modelo(nombre: str = "transfer", dispositivo: str = "cpu"):
    """Carga el modelo guardado ('transfer' o 'cnn') en modo evaluación. Cacheado."""
    if nombre not in _ARCHIVOS:
        raise ValueError(f"Modelo desconocido: {nombre}. Use 'transfer' o 'cnn'.")
    clave = (nombre, dispositivo)
    if clave in _cache:
        return _cache[clave]
    cfg = C.leer_yaml(RAIZ_M2 / "config" / _YAMLS[nombre])
    n = len(_cfg()[0]["clases"])
    modelo = M.crear_modelo(nombre, cfg, n_clases=n, pretrained=False)
    estado = torch.load(RAIZ_M2 / "modelos" / _ARCHIVOS[nombre], map_location=dispositivo)
    modelo.load_state_dict(estado)
    modelo.to(dispositivo).eval()
    _cache[clave] = modelo
    return modelo


def _dispositivo(modelo) -> torch.device:
    return next(modelo.parameters()).device


def _preparar(imagen_pil: Image.Image, dispositivo) -> tuple[torch.Tensor, np.ndarray]:
    """Devuelve (tensor normalizado 1x3x224x224, imagen RGB 224x224 float [0,1])."""
    from torchvision.transforms import v2

    img_cfg = _cfg()[0]["imagen"]
    t = img_cfg["tamano"]
    im = ImageOps.exif_transpose(imagen_pil).convert("RGB")
    im = im.resize((_TAM_PREVIO, _TAM_PREVIO), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1)
    tf = v2.Compose([
        v2.Resize((t, t), antialias=True),
        v2.ToDtype(torch.float32, scale=True),
    ])
    x = tf(x)
    rgb = x.permute(1, 2, 0).numpy().copy()
    x = v2.Normalize(mean=img_cfg["mean"], std=img_cfg["std"])(x)
    return x.unsqueeze(0).to(dispositivo), rgb


def _idx_alerta() -> list[int]:
    d = _cfg()[0]
    return [d["clases"].index(c) for c in d["alerta"]["con_alerta"]]


def predecir(imagen_pil: Image.Image, modelo) -> dict:
    """Clasifica una imagen.

    Devuelve {'probabilidades': {clase_es: p}, 'clase': str, 'indice': int,
    'confianza': float, 'prob_alerta': float}. P(alerta) = suma de las
    probabilidades de las clases con alerta (misma regla de politica_alertas.py).
    """
    x, _ = _preparar(imagen_pil, _dispositivo(modelo))
    modelo.eval()
    with torch.no_grad():
        p = torch.softmax(modelo(x), dim=1)[0].cpu().numpy().astype(float)
    nombres = clases()
    k = int(p.argmax())
    return {
        "probabilidades": {n: float(v) for n, v in zip(nombres, p)},
        "clase": nombres[k],
        "indice": k,
        "confianza": float(p[k]),
        "prob_alerta": float(p[_idx_alerta()].sum()),
    }


def decision_alerta(prob: float, umbral: float | None = None) -> bool:
    """True si P(alerta) >= umbral (por defecto el umbral recomendado)."""
    return bool(prob >= (_UMBRAL_RECOMENDADO if umbral is None else umbral))


def gradcam(imagen_pil: Image.Image, modelo, clase: str | int | None = None) -> Image.Image:
    """Grad-CAM superpuesto (RGB, 224x224) sobre la última capa convolucional.

    `clase` puede ser el nombre en español, el índice o None (clase predicha).
    Reutiliza `interpretabilidad.GradCAM` y `_superponer`.
    """
    dev = _dispositivo(modelo)
    x, rgb = _preparar(imagen_pil, dev)
    if isinstance(clase, str):
        clase = clases().index(clase)
    capa = modelo.target_layer if hasattr(modelo, "target_layer") else modelo.features[-1]  # CNN: salida del último bloque (tras ReLU+MaxPool)
    x.requires_grad_(True)
    g = I.GradCAM(modelo, capa)
    try:
        cam = g.generar(x, class_idx=clase)
    finally:
        g.cerrar()
        modelo.zero_grad(set_to_none=True)
    vis = I._superponer(rgb, cam)
    return Image.fromarray((vis * 255).astype(np.uint8))


def curva_umbral() -> pd.DataFrame:
    """Falsas alarmas y no detectadas por cada 1.000 imágenes según umbral
    (media de 30 semillas, conjunto de prueba). Fuente: resultados/politica_alertas_umbrales.csv."""
    df = pd.read_csv(RAIZ_M2 / "resultados" / "politica_alertas_umbrales.csv")
    return df.rename(columns={
        "umbral": "Umbral",
        "falsas_alarmas_por_1000_media": "Falsas alarmas por 1.000",
        "no_detectadas_por_1000_media": "No detectadas por 1.000",
        "sensibilidad_alerta": "Sensibilidad",
        "especificidad_alerta": "Especificidad",
        "costo_por_1000_r5": "Costo por 1.000 (c_FN/c_FP=5)",
    })[["Umbral", "Falsas alarmas por 1.000", "No detectadas por 1.000",
        "Sensibilidad", "Especificidad", "Costo por 1.000 (c_FN/c_FP=5)"]]


def ejemplos() -> list[Path]:
    """Imágenes de ejemplo en app/ejemplos/ (el repositorio no incluye datos crudos;
    la carpeta puede estar vacía. Las figuras compuestas de modulo2/figuras no sirven como entrada)."""
    carpeta = RAIZ_APP / "ejemplos"
    carpeta.mkdir(exist_ok=True)
    return sorted(p for p in carpeta.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
