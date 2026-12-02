"""Configuración uniforme del Módulo 1: carga de config/*.yaml y sobrescritura por línea de comandos.

Todos los scripts principales aceptan  --set clave=valor  (repetible; claves anidadas con puntos,
p. ej. --set personal.ausentismo=0.1; el valor se interpreta con yaml.safe_load) y  --config RUTA
(reemplaza el yaml principal del script). Las claves se validan: una clave inexistente es un error
claro con la lista de claves válidas (así un error tipográfico no pasa en silencio).

Reenvío desde ejecutar_parteB.py: cada --set se envía a TODOS los scripts de la ejecución cuyo espacio de
claves (ESPACIOS) lo contiene (p. ej. `tau` vive en evaluacion.yaml y en mejor_<familia>.yaml: llega a ambos).
"""
import re
import sys
from pathlib import Path

import yaml

for _f in (sys.stdout, sys.stderr):  # salida UTF-8 aunque la consola/tubería sea cp1252 (Windows)
    try:
        _f.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import particiones as P  # noqa: E402

ESPACIOS = {  # script -> archivos de config/ cuyas claves acepta --set ("redes"/"mejor" = config plana de la familia)
    "preparar_series": ["datos"],
    "referencias": ["evaluacion"],
    "busqueda": ["busqueda", "redes", "evaluacion"],
    "semillas": ["mejor", "evaluacion"],
    "entrenar": ["redes", "evaluacion"],
    "valor_pronostico": ["operacion", "evaluacion"],
    "dimensionamiento": ["operacion", "evaluacion", "figuras"],
    "descriptivo": ["descriptivo", "evaluacion", "figuras"],
    "figuras_parteB": ["figuras", "evaluacion"],
    "tabla_comparacion": ["evaluacion"],
}
OPCIONES = {"perdida": ("poisson", "negbin"), "salida": ("relativa", "absoluta"), "base": ("media4", "semana"),
            "optimizador": ("adam", "adamw", "sgd"), "cell": ("lstm", "gru"), "dispositivo": ("auto", "cpu", "cuda"),
            "rutas_entrenamiento": ("todas", "evaluacion"), "activacion": ("relu", "tanh", "gelu")}


def leer_yaml(ruta):
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(f"No existe {ruta}")
    with open(ruta, encoding="utf-8") as f:
        return yaml.safe_load(f)


def parsear_valor(txt):
    """Valor de --set: yaml.safe_load; '1e-3' (que YAML 1.1 lee como texto) se interpreta como número."""
    v = yaml.safe_load(txt)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            pass
    return v


def claves_planas(d, pref=""):
    """Claves 'a.b.c' de las hojas de un dict (un dict vacío cuenta como hoja ampliable)."""
    out = []
    for k, v in d.items():
        ruta = f"{pref}{k}"
        if isinstance(v, dict) and v:
            out += claves_planas(v, ruta + ".")
        else:
            out.append(ruta)
    return out


def _tipo_ok(viejo, nuevo):
    if viejo is None or nuevo is None:
        return True
    if isinstance(viejo, bool):
        return isinstance(nuevo, bool)
    if isinstance(viejo, (int, float)):
        return isinstance(nuevo, (int, float)) and not isinstance(nuevo, bool)
    if isinstance(viejo, str):
        return isinstance(nuevo, (str, int, float)) and not isinstance(nuevo, bool)
    if isinstance(viejo, list):
        return isinstance(nuevo, list)
    if isinstance(viejo, dict):
        return isinstance(nuevo, dict)
    return True


def _aplicar_uno(cfg, clave, valor):
    """Aplica una clave con puntos a cfg; False si la clave no existe en cfg (sin modificar nada)."""
    partes = clave.split(".")
    d = cfg
    for p in partes[:-1]:
        if not isinstance(d, dict) or p not in d:
            return False
        d = d[p]
    if not isinstance(d, dict):
        return False
    ult = partes[-1]
    if ult not in d:
        if d or len(partes) == 1:  # solo se añaden claves nuevas bajo un dict vacío (p. ej. por_ruta)
            return False
    elif not _tipo_ok(d[ult], valor):
        sys.exit(f"ERROR: --set {clave}={valor!r}: se esperaba {type(d[ult]).__name__} (valor actual {d[ult]!r}).")
    if isinstance(valor, float) and isinstance(d.get(ult), int) and not isinstance(d.get(ult), bool) \
            and float(valor).is_integer():
        valor = int(valor)
    d[ult] = valor
    return True


def validar_opciones(cfg):
    """Revisa los valores enumerados de una config de red (perdida, salida, base, optimizador, cell, ...)."""
    for k, ops in OPCIONES.items():
        if k in cfg and cfg[k] not in ops:
            sys.exit(f"ERROR: {k}={cfg[k]!r} no es válido; opciones: {' | '.join(ops)}")


def aplicar_sets(cfg, sets, nombre="configuración"):
    """Aplica 'clave=valor' (claves con puntos) sobre un dict. Clave inexistente -> error con las claves válidas."""
    return aplicar_sets_multi({nombre: cfg}, sets)


def aplicar_sets_multi(cfgs, sets, quiet=False):
    """Como aplicar_sets sobre varios dicts {nombre: cfg}: cada --set se aplica a TODOS los que contienen la clave."""
    aplicados = []
    for s in sets or []:
        if "=" not in s:
            sys.exit(f"ERROR: --set espera clave=valor, recibió {s!r}")
        k, v = s.split("=", 1)
        k, v = k.strip(), parsear_valor(v)
        ok = [n for n, c in cfgs.items() if _aplicar_uno(c, k, v)]
        if not ok:
            validas = sorted({c for cfg in cfgs.values() for c in claves_planas(cfg)})
            sys.exit(f"ERROR: la clave '{k}' no existe en {', '.join(cfgs)}.\nClaves válidas ({len(validas)}):\n  "
                     + "\n  ".join(validas))
        aplicados.append((k, v))
        if not quiet:
            print(f"  --set {k} = {v!r}  [{', '.join(ok)}]", flush=True)
    for n, c in cfgs.items():
        if n in ("redes", "mejor"):
            validar_opciones(c)
    return aplicados


def cargar_cfg_red(familia, raiz=RAIZ, mejor=False, ruta=None):
    """Config plana de una red: redes.yaml (comun + sección de la familia); con mejor=True (o `ruta`), encima
    config/mejor_<familia>.yaml (lo que escribe busqueda.py)."""
    y = leer_yaml(Path(raiz) / "config" / "redes.yaml")
    cfg = dict(y["comun"])
    cfg.update(y[familia])
    cfg["tipo"] = familia
    if mejor or ruta:
        cfg.update(leer_yaml(ruta or Path(raiz) / "config" / f"mejor_{familia}.yaml"))
    return cfg


def cargar_configs(script, sets=(), familia=None, raiz=RAIZ, config=None, quiet=False):
    """Carga los yaml del espacio de `script` (ESPACIOS), aplica --set (validado) y fija la config de evaluación
    activa (particiones/metricas). `config` reemplaza el yaml PRINCIPAL (el primero). Devuelve {nombre: cfg}."""
    cfgs = {}
    for i, n in enumerate(ESPACIOS[script]):
        ruta = config if (i == 0 and config) else None
        if n in ("redes", "mejor"):
            cfgs[n] = cargar_cfg_red(familia, raiz, mejor=(n == "mejor"), ruta=ruta)
        elif n == "evaluacion":
            cfgs[n] = P.cargar_config(Path(ruta) if ruta else Path(raiz) / "config" / "evaluacion.yaml", activa=False)
        else:
            cfgs[n] = leer_yaml(ruta or Path(raiz) / "config" / f"{n}.yaml")
    aplicar_sets_multi(cfgs, sets, quiet=quiet)
    if "evaluacion" in cfgs:
        P.fijar_config(cfgs["evaluacion"])
    return cfgs


def claves_script(script, familia="mlp", raiz=RAIZ):
    """Conjunto de claves (con puntos) aceptadas por --set en `script`."""
    cfgs = cargar_configs(script, (), familia, raiz, quiet=True)
    return {c for cfg in cfgs.values() for c in claves_planas(cfg)}


def repartir_sets(sets, scripts, familia="mlp", raiz=RAIZ):
    """{script: [sets]}: cada --set se reenvía a TODOS los scripts de la lista que aceptan la clave."""
    claves = {s: claves_script(s, familia, raiz) for s in scripts}
    out = {s: [] for s in scripts}
    for st in sets or []:
        k = st.split("=", 1)[0].strip()
        dest = [s for s in scripts if any(k == c or c.startswith(k + ".") or k.startswith(c + ".") for c in claves[s])]
        if not dest:
            validas = sorted(set().union(*claves.values()))
            sys.exit(f"ERROR: la clave '{k}' no la acepta ningún script de esta ejecución.\nClaves válidas:\n  "
                     + "\n  ".join(validas))
        for s in dest:
            out[s].append(st)
    return out


def anadir_args_comunes(ap):
    """Añade --set (repetible) y --config a un ArgumentParser."""
    ap.add_argument("--set", action="append", default=[], metavar="clave=valor",
                    help="sobrescribe un parámetro de config/*.yaml (repetible; claves anidadas con puntos, p. ej. "
                         "--set personal.ausentismo=0.1). Una clave inexistente es un error")
    ap.add_argument("--config", default=None, metavar="RUTA", help="yaml principal del script (reemplaza al de config/)")
    ap.add_argument("--sufijo", default=None, help="sufijo de los archivos de salida (p. ej. _demo); \"\" = finales")
    return ap


def escribir_yaml_comentado(ruta, datos, plantilla):
    """Escribe `datos` en `ruta` conservando el encabezado y los comentarios en línea de `plantilla`."""
    lineas = Path(plantilla).read_text(encoding="utf-8").splitlines() if Path(plantilla).exists() else []
    cab = []
    for ln in lineas:
        if ln.startswith("#") or not ln.strip():
            cab.append(ln)
        else:
            break
    coment = {}
    for ln in lineas:
        m = re.match(r"^\s*(\w+):.*?\s#\s*(.*)$", ln)
        if m:
            coment[m.group(1)] = m.group(2)

    def val(v):
        t = yaml.safe_dump(v, default_flow_style=True, allow_unicode=True).strip()
        return t[:-3].strip() if t.endswith("...") else t

    out = list(cab)
    for k, v in datos.items():
        if isinstance(v, dict):
            out.append(f"{k}:")
            out += [f"  {k2}: {val(v2)}" for k2, v2 in v.items()]
        else:
            out.append(f"{k}: {val(v)}" + (f"  # {coment[k]}" if k in coment else ""))
    Path(ruta).write_text("\n".join(out) + "\n", encoding="utf-8")
