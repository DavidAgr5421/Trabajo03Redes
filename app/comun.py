"""Utilidades compartidas por las páginas de la aplicación (rutas relativas a la raíz del repositorio)."""
import sys
from pathlib import Path

import streamlit as st
import yaml

RAIZ_APP = Path(__file__).resolve().parent
RAIZ = RAIZ_APP.parent
if str(RAIZ_APP) not in sys.path:
    sys.path.insert(0, str(RAIZ_APP))

URL_REPORTE = "https://davidagr5421.github.io/Trabajo03Redes/"
URL_REPOSITORIO = "https://github.com/DavidAgr5421/Trabajo03Redes"

_CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1250px;}
h1 {font-weight: 650; letter-spacing: -0.01em;}
div[data-testid="stMetricValue"] {font-size: 1.7rem;}
</style>
"""


def estilo():
    st.markdown(_CSS, unsafe_allow_html=True)


def encabezado(titulo: str, subtitulo: str = ""):
    estilo()
    st.title(titulo)
    if subtitulo:
        st.caption(subtitulo)


@st.cache_data
def config_app() -> dict:
    """Lee app/config_app.yaml (enlaces). Si falta o está dañado, usa solo los enlaces públicos."""
    base = {"reporte_tecnico": URL_REPORTE, "repositorio": URL_REPOSITORIO,
            "video_promocional": "", "videos_contribucion": []}
    try:
        with open(RAIZ_APP / "config_app.yaml", encoding="utf-8") as f:
            cfg = (yaml.safe_load(f) or {}).get("enlaces", {}) or {}
        base.update({k: v for k, v in cfg.items() if v is not None})
    except (OSError, yaml.YAMLError):
        pass
    return base


def fmt_entero(x) -> str:
    """Entero con separador de miles de estilo colombiano (punto)."""
    return f"{int(round(x)):,}".replace(",", ".")


def fmt_dec(x, d=2) -> str:
    """Decimal con coma."""
    return f"{x:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".")
