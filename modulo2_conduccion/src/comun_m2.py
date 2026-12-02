"""Utilidades comunes para el Módulo 2 (Conducción Distractiva).

Incluye la carga unificada de configuración y la sobrescritura por línea de comandos
(--set clave=valor) que usan TODOS los scripts y orquestadores.
"""
import difflib
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

RAIZ_MOD = Path(__file__).resolve().parents[1]
RAIZ_REPO = RAIZ_MOD.parent


def leer_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def guardar_yaml(data, path, encabezado=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        if encabezado:
            f.write("".join(f"# {linea}\n" for linea in encabezado.strip().splitlines()) + "\n")
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def guardar_json(data, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def fijar_semilla(semilla: int):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)


def obtener_dispositivo(pref="auto"):
    pref = str(pref or "auto").lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda" or (pref == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")


def elegir(valor, opciones, nombre):
    """Valida que 'valor' esté entre 'opciones' (error claro si no)."""
    if valor not in opciones:
        raise SystemExit(f"ERROR: {nombre}={valor!r} no es válido. Opciones: {', '.join(map(str, opciones))}")
    return valor


# ---------------------------------------------------------------------------
# Configuración unificada y sobrescritura por línea de comandos
# ---------------------------------------------------------------------------
ARCHIVOS_CFG = {
    "datos": "datos.yaml", "modelos": "modelos.yaml", "alertas": "alertas.yaml",
    "referencia": "referencia.yaml", "fuga": "fuga.yaml", "evaluacion": "evaluacion.yaml",
}
# Secciones base que se fusionan en 'cnn' / 'transfer' (no se direccionan por separado)
_OCULTOS = {("modelos", "cnn_desde_cero"), ("modelos", "transfer_learning")}
FAMILIAS = ("cnn", "transfer")
_BASE = {"cnn": "cnn_desde_cero", "transfer": "transfer_learning"}


def _fusionar(base, extra):
    sal = dict(base)
    for k, v in extra.items():
        sal[k] = _fusionar(sal[k], v) if isinstance(v, dict) and isinstance(sal.get(k), dict) else v
    return sal


def ruta_mejor(raiz, familia, demo=False):
    """config/mejor_<familia>.yaml (en demo: resultados/demo/mejor_<familia>.yaml si ya existe)."""
    raiz = Path(raiz)
    if demo:
        p = raiz / "resultados" / "demo" / f"mejor_{familia}.yaml"
        if p.exists():
            return p
    return raiz / "config" / f"mejor_{familia}.yaml"


def dir_salida(raiz, tipo, demo=False):
    """Carpeta de salida: <raiz>/<tipo> o <raiz>/<tipo>/demo (nunca pisa artefactos finales)."""
    d = Path(raiz) / tipo / ("demo" if demo else "")
    d.mkdir(parents=True, exist_ok=True)
    return d


def ruta_entrada(raiz, tipo, nombre, demo=False):
    """Archivo a leer: en demo prefiere <tipo>/demo/<nombre> si existe; si no, el final."""
    if demo:
        p = Path(raiz) / tipo / "demo" / nombre
        if p.exists():
            return p
    return Path(raiz) / tipo / nombre


def hay_imagenes(cfg_datos, n=5):
    """True si las imágenes (caché 256 o crudas) de particiones.csv existen en esta máquina."""
    import pandas as pd
    csv = RAIZ_REPO / cfg_datos["dataset"]["processed_dir"] / "particiones.csv"
    if not csv.exists():
        return False
    df = pd.read_csv(csv, nrows=n)
    for _, r in df.iterrows():
        for x in (r.get("ruta_cache"), r.get("ruta_rel")):
            if isinstance(x, str) and (RAIZ_REPO / x.replace("\\", "/")).exists():
                return True
    return False


def _es_spec(d):
    return isinstance(d, dict) and ("bajo" in d or "valores" in d)


def _nodos(U):
    """Todos los nodos (rama u hoja) como tuplas (etiqueta, *ruta)."""
    out = []

    def rec(prefijo, d):
        for k, v in d.items():
            t = prefijo + (str(k),)
            if t in _OCULTOS:
                continue
            out.append(t)
            if isinstance(v, dict):
                rec(t, v)
    for et, d in U.items():
        if isinstance(d, dict):
            rec((et,), d)
    return out


def _obtener(U, t):
    v = U
    for k in t:
        v = v[k]
    return v


def _es_hoja(U, t):
    v = _obtener(U, t)
    return not isinstance(v, dict) or _es_spec(v)


def _sufijos_minimos(nodos):
    res = {}
    for t in nodos:
        res[t] = ".".join(t)
        for n in range(1, len(t) + 1):
            if sum(1 for o in nodos if o[-n:] == t[-n:]) == 1:
                res[t] = ".".join(t[-n:])
                break
    return res


def _error_clave(U, clave, motivo):
    nodos = _nodos(U)
    cortos = _sufijos_minimos(nodos)
    cerca = difflib.get_close_matches(clave, [".".join(t) for t in nodos] + list(cortos.values()), n=4, cutoff=0.5)
    lineas = [f"ERROR en --set: {motivo}: '{clave}'"]
    if cerca:
        lineas.append("  ¿Quisiste decir? " + ", ".join(cerca))
    lineas.append("Claves válidas (nombre corto único = valor actual). Se acepta cualquier sufijo o la "
                  "ruta completa, p. ej. modelos.comun.n_trials:")
    for et in U:
        grupo = [f"{cortos[t]}={_obtener(U, t)!r}" for t in nodos
                 if t[0] == et and _es_hoja(U, t) and not _es_spec(_obtener(U, t[:-1]))]
        if grupo:
            lineas.append(f"  [{et}] " + "; ".join(grupo))
    raise SystemExit("\n".join(lineas))


def parsear_valor(txt):
    """yaml.safe_load del texto; '1e-3' (que YAML 1.1 lee como cadena) se convierte a número."""
    v = yaml.safe_load(txt)
    if isinstance(v, str):
        for conv in (int, float):
            try:
                return conv(v)
            except ValueError:
                pass
    return v


def _es_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _validar_tipo(U, t, clave, nuevo):
    viejo = _obtener(U, t)
    if t[:2] == ("modelos", "busqueda") and isinstance(nuevo, (list, dict)):
        return nuevo   # los espacios de búsqueda admiten escalar, lista o rango
    if nuevo is None or viejo is None:
        return nuevo
    if isinstance(viejo, dict):
        if isinstance(nuevo, dict) or _es_spec(viejo):
            return nuevo
        _error_clave(U, clave, "es una sección (usa una de sus subclaves)")
    if isinstance(viejo, bool):
        if not isinstance(nuevo, bool):
            _error_clave(U, clave, f"se esperaba true/false pero llegó {nuevo!r}")
    elif _es_num(viejo):
        if not _es_num(nuevo):
            _error_clave(U, clave, f"se esperaba un número pero llegó {nuevo!r}")
        if isinstance(viejo, float):
            return float(nuevo)
        if float(nuevo) != int(nuevo):
            _error_clave(U, clave, f"se esperaba un entero pero llegó {nuevo!r}")
        return int(nuevo)
    elif isinstance(viejo, str):
        if not isinstance(nuevo, str):
            _error_clave(U, clave, f"se esperaba texto pero llegó {nuevo!r}")
    elif isinstance(viejo, list):
        return nuevo if isinstance(nuevo, list) else [nuevo]
    return nuevo


def aplicar_override(U, clave, valor, familias=None):
    """Aplica U[...] = valor resolviendo 'clave' (ruta completa o sufijo único)."""
    nodos = _nodos(U)
    partes = tuple(str(clave).split("."))
    cand = [t for t in nodos if t[-len(partes):] == partes]
    if partes in cand:
        cand = [partes]
    if len(cand) > 1 and familias is not None:
        cand = [t for t in cand if t[0] not in FAMILIAS or t[0] in familias] or cand
    if len(cand) > 1 and "busqueda" not in partes:
        cand = [t for t in cand if "busqueda" not in t] or cand   # el espacio de búsqueda solo si se nombra
    if len(cand) > 1:
        cand = [t for t in cand if _es_hoja(U, t)] or cand
    if not cand:
        _error_clave(U, clave, "clave inexistente")
    if len(cand) > 1:
        raise SystemExit(f"ERROR en --set: clave ambigua '{clave}'; usa una ruta más larga: "
                         + ", ".join(".".join(t) for t in cand))
    t = cand[0]
    valor = _validar_tipo(U, t, clave, valor)
    padre = _obtener(U, t[:-1])
    if isinstance(valor, dict) and isinstance(padre[t[-1]], dict) and not _es_spec(padre[t[-1]]):
        padre[t[-1]] = _fusionar(padre[t[-1]], valor)
    else:
        padre[t[-1]] = valor


def _aplanar(d, pref=()):
    for k, v in d.items():
        if isinstance(v, dict) and not _es_spec(v) and v:
            yield from _aplanar(v, pref + (str(k),))
        else:
            yield ".".join(pref + (str(k),)), v


def cargar_cfg(raiz=RAIZ_MOD, sets=(), config=None, demo=False, familias=None):
    """Carga TODA la configuración del módulo y aplica, en orden de precedencia:
    valores por defecto < preset de demo (config/demo.yaml) < --config archivo.yaml < --set clave=valor.

    Devuelve un dict con las secciones datos, modelos, alertas, referencia, fuga, evaluacion,
    cnn y transfer (valores base de modelos.yaml fusionados con config/mejor_*.yaml), más
    '_demo', '_raiz' y '_hay_imagenes'.
    """
    raiz = Path(raiz)
    U = {et: leer_yaml(raiz / "config" / f) for et, f in ARCHIVOS_CFG.items()}
    for fam in FAMILIAS:
        mp = ruta_mejor(raiz, fam, demo)
        mejor = (leer_yaml(mp) if mp.exists() else None) or {}
        U[fam] = _fusionar(U["modelos"][_BASE[fam]], mejor)
    hay_img = hay_imagenes(U["datos"])
    if demo:
        d = leer_yaml(raiz / "config" / "demo.yaml")
        for nombre in ("comun", "con_imagenes" if hay_img else "sin_imagenes"):
            for k, v in _aplanar(d.get(nombre) or {}):
                aplicar_override(U, k, v, familias)
    if config:
        for k, v in _aplanar(leer_yaml(config) or {}):
            aplicar_override(U, k, v, familias)
    for s in sets or ():
        if "=" not in s:
            raise SystemExit(f"ERROR en --set: '{s}' debe tener la forma clave=valor")
        k, v = s.split("=", 1)
        aplicar_override(U, k.strip(), parsear_valor(v), familias)
    U["_demo"], U["_raiz"], U["_hay_imagenes"] = bool(demo), raiz, hay_img
    return U


def agregar_args_cfg(ap):
    """Argumentos uniformes de todos los scripts: --raiz, --demo, --config, --set (repetible)."""
    ap.add_argument("--raiz", default=str(RAIZ_MOD))
    ap.add_argument("--demo", action="store_true",
                    help="Modo demostración (< 2 min): aplica config/demo.yaml y escribe en carpetas demo/")
    ap.add_argument("--config", default=None, help="YAML con sobrescrituras (secciones: datos, modelos, alertas, ...)")
    ap.add_argument("--set", action="append", default=[], metavar="clave=valor",
                    help="Sobrescribe un parámetro (repetible). Ej.: --set lr=0.003 --set modelos.comun.n_trials=2")
    return ap


def cfg_desde_args(args, familias=None):
    return cargar_cfg(args.raiz, args.set, args.config, args.demo, familias)


def args_reenvio(args):
    """Argumentos comunes a reenviar a los scripts hijos desde un orquestador."""
    out = ["--demo"] if args.demo else []
    if args.config:
        out += ["--config", str(args.config)]
    for s in args.set:
        out += ["--set", s]
    return out


def normalizar_nombre_clase(nombre_carpeta: str) -> str:
    """Normaliza nombres de carpetas del dataset Afridi et al. a las 5 clases canónicas."""
    s = nombre_carpeta.strip().lower().replace("_", " ").replace("-", " ")
    if "safe" in s:
        return "Safe Driving"
    if "turn" in s:
        return "Turning"
    if "text" in s:
        return "Texting on Phone"
    if "talk" in s:
        return "Talking on the Phone"
    if "other" in s:
        return "Other"
    raise ValueError(f"Clase no reconocida: {nombre_carpeta}")
