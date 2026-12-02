"""Utilidades compartidas por las páginas de la aplicación (rutas relativas a la raíz del repositorio).

Incluye el estilo visual de «reporte editorial en blanco y negro»: hoja de estilos, componentes HTML reutilizables
(portada, agenda, encabezado de sección, subtítulos con icono, círculos de cifras clave, bloque de alerta) y un tema
de Altair en escala de grises. No usa imágenes externas ni JavaScript; la única petición de red es la tipografía.
"""
import html
import sys
from pathlib import Path
from urllib.parse import quote

import altair as alt
import streamlit as st
import yaml

RAIZ_APP = Path(__file__).resolve().parent
RAIZ = RAIZ_APP.parent
if str(RAIZ_APP) not in sys.path:
    sys.path.insert(0, str(RAIZ_APP))

URL_REPORTE = "https://davidagr5421.github.io/Trabajo03Redes/"
URL_REPOSITORIO = "https://github.com/DavidAgr5421/Trabajo03Redes"

# ------------------------------------------------------------------ paleta monocroma
NEGRO = "#0b0b0b"
GRIS_OSCURO = "#3a3a3a"
GRIS = "#6b6b6b"
GRIS_MEDIO = "#9a9a9a"
CLARO = "#c9d3d6"
GRIS_MUY_CLARO = "#f2f3f4"
BLANCO = "#ffffff"

# ------------------------------------------------------------------ textura (patrón SVG embebido, sin red)
_TEXTURA_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' width='160' height='96' viewBox='0 0 160 96'>"
    "<rect width='160' height='96' fill='#0b0b0b'/>"
    "<g stroke='#232323' stroke-width='1.2'>"
    + "".join(
        f"<ellipse cx='{cx}' cy='{cy + 5}' rx='36' ry='12' fill='#0e0e0e'/>"
        f"<ellipse cx='{cx}' cy='{cy}' rx='36' ry='12' fill='#151515'/>"
        for cx, cy in ((40, 22), (120, 22), (0, 70), (80, 70), (160, 70)))
    + "</g></svg>")
_TEXTURA = 'url("data:image/svg+xml,' + quote(_TEXTURA_SVG, safe="/:=' ") + '")'

# línea blanca guion-punto para el marco desplazado
_MARCO_SVG = ("<svg xmlns='http://www.w3.org/2000/svg' width='100%' height='100%'>"
              "<rect width='100%' height='100%' fill='none' stroke='white' stroke-width='2' "
              "stroke-dasharray='12 5 2 5'/></svg>")
_MARCO = 'url("data:image/svg+xml,' + quote(_MARCO_SVG, safe="/:=' %") + '")'

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Josefin+Sans:wght@400;600;700&family=Nunito+Sans:wght@400;600;700&display=swap');
:root {
  --negro: #0b0b0b; --gris-osc: #3a3a3a; --gris: #6b6b6b; --claro: #c9d3d6; --fondo2: #f2f3f4;
  --pad: 3rem;
  --f-titulo: 'Josefin Sans','Century Gothic','Trebuchet MS',sans-serif;
  --f-cuerpo: 'Nunito Sans','Trebuchet MS','Segoe UI',sans-serif;
  --textura: __TEXTURA__;
}
/* ---------- base ---------- */
.stApp {background: #fff; color: #111;}
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp td, .stApp th,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stCaptionContainer"] {
  font-family: var(--f-cuerpo);
}
.stApp [data-testid="stMarkdownContainer"] p, .stApp li {font-size: 0.95rem; line-height: 1.55;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {opacity: 1 !important; color: #4a4a4a !important; font-size: 0.82rem !important;}
[data-testid="stHeader"] {background: var(--negro); height: 3.25rem;}
[data-testid="stHeader"], [data-testid="stHeader"] button {color: #fff !important;}
[data-testid="stAppDeployButton"] {display: none;}
[data-testid="stElementContainer"]:has(> [data-testid="stMarkdown"] > div > [data-testid="stMarkdownContainer"] > style:first-child) {display: none;}
.block-container, [data-testid="stMainBlockContainer"] {
  padding: 3.25rem var(--pad) 4rem !important; max-width: 1280px;}
h1, h2, h3, h4, [data-testid="stHeading"] h1, [data-testid="stHeading"] h2, [data-testid="stHeading"] h3 {
  font-family: var(--f-titulo) !important; text-transform: uppercase; letter-spacing: 0.1em; color: #0b0b0b;
  font-weight: 700 !important;}
h2, [data-testid="stHeading"] h2 {font-size: 1.25rem !important; margin-top: 1rem;}
h3, [data-testid="stHeading"] h3 {font-size: 1.05rem !important;}
a, a:visited {color: #111;}
hr {border-color: #c9c9c9;}
:focus-visible {outline: 3px solid #111 !important; outline-offset: 2px;}
/* ---------- barra lateral ---------- */
[data-testid="stSidebar"] {background: var(--negro); border-right: 1px solid #2a2a2a;}
[data-testid="stSidebar"], [data-testid="stSidebar"] * {color: #fff;}
[data-testid="stSidebar"] :focus-visible {outline-color: #fff !important;}
[data-testid="stSidebarNav"] a, [data-testid="stSidebarNavLink"] {
  font-family: var(--f-titulo); text-transform: uppercase; letter-spacing: 0.06em; font-size: 0.8rem;
  border-left: 3px solid transparent; margin-bottom: 2px; border-radius: 0 !important;}
[data-testid="stSidebarNav"] a *, [data-testid="stSidebarNavLink"] * {color: #fff !important;}
[data-testid="stSidebarNav"] a span:not([data-testid="stIconMaterial"]), [data-testid="stSidebarNavLink"] span:not([data-testid="stIconMaterial"]) {font-family: var(--f-titulo);}
[data-testid="stSidebarNav"] .stMarkdownEllipsis, [data-testid="stSidebarNavLink"] .stMarkdownEllipsis, [data-testid="stSidebarNavLink"] [data-testid="stMarkdownContainer"] p {white-space: normal !important; overflow: visible !important; text-overflow: clip !important;}
[data-testid="stSidebarNav"] a:hover, [data-testid="stSidebarNavLink"]:hover {background: #1c1c1c;}
[data-testid="stSidebarNav"] a[aria-current="page"], [data-testid="stSidebarNavLink"][aria-current="page"] {
  background: #2b2b2b; border-left: 3px solid #fff; font-weight: 700;}
.marca-lateral {font-family: var(--f-titulo); text-transform: uppercase; letter-spacing: 0.16em; font-size: 0.68rem;
  color: #c9d3d6 !important; padding: 0.9rem 0.4rem 0.9rem; border-top: 1px solid #3a3a3a; margin-top: 0.5rem;}
/* ---------- marco doble (sólido + guion-punto desplazado) ---------- */
.marco {position: relative; display: inline-block; border: 1px solid #fff; margin: 14px 0 0 14px; box-sizing: border-box;}
.marco::before {content: ""; position: absolute; inset: 0; transform: translate(-14px, -14px);
  background: __MARCO__ no-repeat; background-size: 100% 100%; pointer-events: none;}
/* ---------- portada ---------- */
.portada {background: var(--textura); background-color: var(--negro); color: #fff; margin: 0 calc(-1 * var(--pad));
  min-height: 30rem; display: flex; flex-direction: column; align-items: center; justify-content: space-between;
  padding: 2.4rem 1.2rem 2.2rem; text-align: center; box-sizing: border-box;}
.portada .org, .portada .fecha {font-family: var(--f-titulo); text-transform: uppercase; letter-spacing: 0.22em;
  font-size: 0.9rem; color: #fff; font-weight: 400;}
.portada .marco {padding: 2rem 2.6rem; max-width: 100%; margin: 28px 0 14px 14px;}
.portada .titulo {font-family: var(--f-titulo); text-transform: uppercase; letter-spacing: 0.16em; font-weight: 600;
  font-size: clamp(1.15rem, 3.1vw, 2.35rem); line-height: 1.35; margin: 0; color: #fff; overflow-wrap: break-word;}
/* ---------- agenda ---------- */
.agenda {margin-bottom: 0.6rem; border-top: 1px solid #2a2a2a; background: var(--textura); background-color: var(--negro); color: #fff; margin: 0 calc(-1 * var(--pad));
  padding: 2.4rem calc(var(--pad) + 1rem) 2.6rem; box-sizing: border-box;}
.agenda .org {font-family: var(--f-titulo); text-transform: uppercase; letter-spacing: 0.2em; font-size: 0.72rem;
  color: #c9d3d6;}
.agenda .tit {font-family: var(--f-titulo); text-transform: uppercase; letter-spacing: 0.14em; font-size: 1.7rem;
  font-weight: 600; margin: 0.6rem 0 1.6rem; color: #fff;}
.agenda .fila {display: flex; align-items: center; gap: 1.1rem; padding: 0.95rem 1.2rem; margin-bottom: 4px;
  background: rgba(255,255,255,0.07); border-left: 3px solid #fff;}
.agenda .fila .n {font-family: var(--f-titulo); font-weight: 700; letter-spacing: 0.08em; min-width: 2.6rem; color: #fff;}
.agenda .fila .t {flex: 1; font-family: var(--f-titulo); text-transform: uppercase; letter-spacing: 0.12em;
  font-size: 0.86rem; color: #fff;}
.agenda .fila .p {font-family: var(--f-titulo); color: #c9d3d6; letter-spacing: 0.08em; font-size: 0.86rem;}
/* ---------- encabezado de sección ---------- */
.banda {background: var(--textura); background-color: var(--negro); color: #fff; margin: 0 calc(-1 * var(--pad)) 1.6rem;
  padding: 1.7rem var(--pad) 1.9rem; display: flex; align-items: center; gap: 2.4rem; box-sizing: border-box;}
.banda .num {font-family: var(--f-titulo); font-weight: 400; font-size: 2.3rem; letter-spacing: 0.06em; color: #fff;
  padding: 0.7rem 1.5rem; line-height: 1; display: block;}
.banda .cuerpo {flex: 1; min-width: 0;}
.banda .tit {font-family: var(--f-titulo); text-transform: uppercase; letter-spacing: 0.14em; font-weight: 600;
  font-size: clamp(1.15rem, 2.6vw, 1.9rem); line-height: 1.3; color: #fff; margin: 0; overflow-wrap: break-word;}
.banda .sub {color: #c9d3d6; font-size: 0.92rem; margin: 0.6rem 0 0; font-family: var(--f-cuerpo);}
/* ---------- subtítulo con icono ---------- */
.subt {display: flex; align-items: center; gap: 0.75rem; margin: 1.4rem 0 0.4rem;}
.subt .ico {flex: none; width: 2.1rem; height: 2.1rem; background: #0b0b0b; color: #fff; display: inline-flex;
  align-items: center; justify-content: center; font-family: 'Material Symbols Rounded'; font-size: 1.3rem;
  font-feature-settings: 'liga'; font-weight: 400; line-height: 1; letter-spacing: normal; text-transform: none;}
.subt .txt {font-family: var(--f-titulo); text-transform: uppercase; font-weight: 700; letter-spacing: 0.1em;
  font-size: 1.02rem; color: #0b0b0b; margin: 0; line-height: 1.25;}
/* ---------- círculos de cifras clave ---------- */
.circulos {display: flex; flex-wrap: wrap; gap: 1.6rem 2.2rem; align-items: flex-start; margin: 0.6rem 0 0.8rem;}
.kpi {display: flex; flex-direction: column; align-items: center; text-align: center; width: 9.5rem;}
.kpi .disco {width: 7.6rem; height: 7.6rem; border-radius: 50%; display: flex; flex-direction: column;
  align-items: center; justify-content: center; padding: 0.5rem; box-sizing: border-box; border: 1px solid #0b0b0b;}
.kpi .disco .et {font-family: var(--f-titulo); text-transform: uppercase; letter-spacing: 0.08em; font-size: 0.64rem;
  line-height: 1.2; margin-bottom: 0.2rem; font-weight: 600;}
.kpi .disco .val {font-family: var(--f-titulo); font-size: 1.65rem; font-weight: 600; line-height: 1.05;}
.kpi .negro {background: #0b0b0b; color: #fff;}
.kpi .gris {background: #3a3a3a; color: #fff; border-color: #3a3a3a;}
.kpi .claro {background: #c9d3d6; color: #3a3a3a; border-color: #c9d3d6;}
.kpi .nota {margin-top: 0.55rem; font-size: 0.8rem; line-height: 1.35; color: #111;}
.kpi .nota b {font-family: var(--f-titulo); text-transform: uppercase; letter-spacing: 0.06em; font-size: 0.78rem;}
.kpi .nota span {display: block; color: #4a4a4a;}
/* ---------- bloque de alerta (conducción) ---------- */
.res-alerta {display: flex; align-items: center; gap: 1rem; padding: 1.1rem 1.3rem; margin: 0.6rem 0;
  font-family: var(--f-titulo); text-transform: uppercase; letter-spacing: 0.12em; border: 2px solid #0b0b0b;}
.res-alerta.si {background: #0b0b0b; color: #fff;}
.res-alerta.no {background: #fff; color: #0b0b0b;}
.res-alerta .ico {font-family: 'Material Symbols Rounded'; font-feature-settings: 'liga'; font-size: 2.2rem; line-height: 1;
  letter-spacing: normal; text-transform: none; flex: none;}
.res-alerta .est {font-size: 1.35rem; font-weight: 700; display: block;}
.res-alerta .det {font-family: var(--f-cuerpo); text-transform: none; letter-spacing: 0.01em; font-size: 0.92rem; display: block;
  margin-top: 0.15rem;}
/* ---------- contenedores ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 0 !important;}
/* ---------- widgets ---------- */
[data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-primary"],
[data-testid="stBaseLinkButton-secondary"], [data-testid="stBaseLinkButton-primary"] {
  background: #0b0b0b !important; color: #fff !important; border: 1px solid #0b0b0b !important; border-radius: 0 !important;
  font-family: var(--f-titulo); text-transform: uppercase; letter-spacing: 0.1em; font-weight: 600; }
[data-testid="stBaseButton-secondary"] *, [data-testid="stBaseButton-primary"] *,
[data-testid="stBaseLinkButton-secondary"] *, [data-testid="stBaseLinkButton-primary"] * {color: #fff !important;}
[data-testid="stBaseButton-secondary"]:hover, [data-testid="stBaseButton-primary"]:hover,
[data-testid="stBaseLinkButton-secondary"]:hover, [data-testid="stBaseLinkButton-primary"]:hover {
  background: #3a3a3a !important; border-color: #3a3a3a !important;}
button[data-baseweb="tab"] {font-family: var(--f-titulo); text-transform: uppercase; letter-spacing: 0.1em; font-size: 0.8rem;
  font-weight: 600; color: #4a4a4a;}
button[data-baseweb="tab"] * {font-family: var(--f-titulo) !important; font-size: 0.8rem !important;}
button[data-baseweb="tab"][aria-selected="true"], button[data-baseweb="tab"][aria-selected="true"] * {color: #0b0b0b !important;}
[data-baseweb="tab-highlight"] {background-color: #0b0b0b !important; height: 3px !important;}
[data-baseweb="tab-border"] {background-color: #c9c9c9 !important;}
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label {font-weight: 600; font-size: 0.86rem; color: #111;}
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="base-input"] {
  border-radius: 0 !important; border-color: #8a8a8a !important; background-color: #fff;}
[data-baseweb="tag"] {background-color: #0b0b0b !important; border-radius: 0 !important;}
[data-baseweb="tag"] * {color: #fff !important;}
[data-testid="stSlider"] [role="slider"] {background-color: #0b0b0b !important;}
[data-testid="stSlider"] [data-testid="stThumbValue"], [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] {
  color: #111 !important;}
[data-testid="stExpander"] {border-radius: 0 !important; border: 1px solid #bdbdbd !important;}
[data-testid="stExpander"] summary {font-family: var(--f-titulo); text-transform: uppercase; letter-spacing: 0.08em;
  font-size: 0.82rem; font-weight: 600;}
[data-testid="stFileUploaderDropzone"] {border-radius: 0 !important; background: #f2f3f4; border: 1px dashed #6b6b6b;}
[data-testid="stImage"] img {border-radius: 0;}
/* ---------- métricas ---------- */
[data-testid="stMetric"] {border-left: 3px solid #0b0b0b; padding-left: 0.8rem;}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {font-family: var(--f-titulo) !important;
  text-transform: uppercase; letter-spacing: 0.08em; font-size: 0.72rem !important; font-weight: 600; color: #3a3a3a !important;
  white-space: normal !important;}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {font-family: var(--f-titulo) !important;
  font-size: clamp(1.15rem, 2.1vw, 1.85rem) !important;
  font-weight: 600; color: #0b0b0b; white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
  overflow-wrap: normal !important; word-break: normal !important; hyphens: manual !important;
  line-height: 1.15;}
[data-testid="stMetricDelta"], [data-testid="stMetricDelta"] * {color: #3a3a3a !important;}
/* ---------- alertas monocromas ---------- */
[data-testid="stAlert"], [data-testid="stAlertContainer"] {background: #f2f3f4 !important; color: #111 !important;
  border-radius: 0 !important; border: 0 !important; border-left: 6px solid #0b0b0b !important;}
[data-testid="stAlert"] *, [data-testid="stAlertContainer"] * {color: #111 !important;}
[data-testid="stAlert"] svg, [data-testid="stAlertContainer"] svg {fill: #0b0b0b !important;}
/* ---------- tablas ---------- */
[data-testid="stTable"] {max-height: 40rem; overflow: auto; border: 1px solid #bdbdbd;}
[data-testid="stTable"] table {width: 100%; min-width: max-content; border-collapse: collapse; font-family: var(--f-cuerpo); font-size: 0.82rem;}
[data-testid="stTable"] th.row_heading, [data-testid="stTable"] th.blank {display: none;}
[data-testid="stTable"] thead th p, [data-testid="stTable"] tbody p {margin: 0; font-size: inherit !important;}
[data-testid="stTable"] thead th {position: sticky; top: 0; background: #0b0b0b !important; color: #fff !important; text-transform: uppercase;
  letter-spacing: 0.05em; font-size: 0.66rem; font-family: var(--f-titulo); font-weight: 600; padding: 0.5rem 0.5rem;
  border: 0; text-align: left !important; z-index: 1;}
[data-testid="stTable"] tbody td, [data-testid="stTable"] tbody th {padding: 0.4rem 0.5rem; border-bottom: 1px solid #e3e3e3; border-top: 0;
  color: #111; text-align: left !important;}
[data-testid="stTable"] tbody tr:nth-child(even) td {background: #f7f7f7;}
/* ---------- responsivo ---------- */
@media (max-width: 900px) {
  :root {--pad: 1rem;}
  .banda {gap: 1.4rem; padding-top: 1.4rem; padding-bottom: 1.5rem;}
  .banda .num {font-size: 1.7rem; padding: 0.55rem 1rem;}
  .agenda {padding-left: 1.4rem; padding-right: 1.4rem;}
}
@media (max-width: 560px) {
  .portada {min-height: 26rem;}
  .portada .marco {padding: 1.3rem 1rem;}
  .portada .titulo {letter-spacing: 0.08em;}
  .portada .org, .portada .fecha {letter-spacing: 0.12em; font-size: 0.78rem;}
  .banda {flex-direction: column; align-items: flex-start; gap: 1.1rem;}
  .agenda .fila {gap: 0.6rem; padding: 0.8rem;}
  .agenda .fila .t {letter-spacing: 0.06em; font-size: 0.78rem;}
  .kpi {width: 8.5rem;}
}
</style>
""".replace("__TEXTURA__", _TEXTURA).replace("__MARCO__", _MARCO)


def estilo():
    """Inyecta la hoja de estilos y activa el tema de Altair en escala de grises."""
    st.markdown(_CSS, unsafe_allow_html=True)
    tema_altair()


# ------------------------------------------------------------------ tema de Altair
def _tema_gris():
    fuente = "Nunito Sans, Trebuchet MS, Segoe UI, sans-serif"
    return {"config": {
        "background": "#ffffff",
        "view": {"stroke": "transparent"},
        "font": fuente,
        "range": {"category": [NEGRO, GRIS, GRIS_MEDIO, CLARO],
                  "ordinal": [NEGRO, GRIS_OSCURO, GRIS, GRIS_MEDIO, CLARO],
                  "ramp": [CLARO, GRIS, NEGRO]},
        "axis": {"labelColor": "#3a3a3a", "titleColor": "#111111", "domainColor": "#6b6b6b", "tickColor": "#6b6b6b",
                 "gridColor": "#e3e3e3", "labelFont": fuente, "titleFont": fuente, "labelFontSize": 11,
                 "titleFontSize": 12, "titleFontWeight": 600},
        "legend": {"labelColor": "#111111", "titleColor": "#111111", "labelFont": fuente, "titleFont": fuente,
                   "labelFontSize": 11, "titleFontSize": 11, "symbolStrokeColor": "#111111"},
        "title": {"color": "#111111", "font": fuente},
        "bar": {"fill": NEGRO}, "line": {"stroke": NEGRO}, "area": {"fill": GRIS_MEDIO},
        "text": {"color": "#111111", "font": fuente},
    }}


def tema_altair():
    """Registra y habilita el tema «bn» (blanco y negro) de Altair."""
    if "bn" not in alt.themes.names():
        alt.themes.register("bn", _tema_gris)
    alt.themes.enable("bn")


def grafico(chart):
    """Dibuja un gráfico de Altair con el tema propio (no el de Streamlit)."""
    tema_altair()
    st.altair_chart(chart, theme=None, width="stretch")


# ------------------------------------------------------------------ componentes
def _e(texto) -> str:
    return html.escape(str(texto), quote=True)


def _md(h: str):
    st.markdown(h.replace("\n", ""), unsafe_allow_html=True)


def portada(titulo: str, organizacion: str, fecha: str):
    """Portada: bloque negro con textura, organización arriba, título enmarcado al centro y fecha abajo."""
    _md(f'<div class="portada"><div class="org">{_e(organizacion)}</div>'
        f'<div class="marco"><h1 class="titulo">{_e(titulo)}</h1></div>'
        f'<div class="fecha">{_e(fecha)}</div></div>')


def agenda(items, titulo: str = "Índice", organizacion: str = "", fecha: str = ""):
    """Índice sobre fondo negro. `items`: lista de (número de sección, nombre, página)."""
    filas = "".join(f'<div class="fila"><span class="n">{_e(n)}</span><span class="t">{_e(t)}</span>'
                    f'<span class="p">{_e(p)}</span></div>' for n, t, p in items)
    org = f'<div class="org">{_e(organizacion)}</div>' if organizacion else ""
    pie = f'<div class="org" style="text-align:center;margin-top:1.8rem">{_e(fecha)}</div>' if fecha else ""
    _md(f'<div class="agenda">{org}<div class="tit">{_e(titulo)}</div>{filas}{pie}</div>')


def encabezado(num: str, titulo: str = "", subtitulo: str = ""):
    """Encabezado de sección: banda negra con el número enmarcado a la izquierda y el título a la derecha.

    Compatible con la firma anterior `encabezado(titulo, subtitulo)`: si `num` no parece un número de
    sección (p. ej. «1.1»), se interpreta como el título.
    """
    estilo()
    if not (num and num.replace(".", "").isdigit()):
        num, titulo, subtitulo = "", num, titulo
    sub = f'<p class="sub">{_e(subtitulo)}</p>' if subtitulo else ""
    caja = f'<div class="marco"><span class="num">{_e(num)}</span></div>' if num else ""
    _md(f'<div class="banda">{caja}<div class="cuerpo"><div class="tit" role="heading" aria-level="1">{_e(titulo)}</div>'
        f'{sub}</div></div>')


def subtitulo_icono(icono: str, texto: str):
    """Subtítulo de bloque en mayúsculas con un icono blanco dentro de un cuadrado negro (nombre de Material Symbols)."""
    _md(f'<div class="subt"><span class="ico" aria-hidden="true">{_e(icono)}</span>'
        f'<div class="txt" role="heading" aria-level="2">{_e(texto)}</div></div>')


def _html_circulo(valor, etiqueta, tono="negro", nota="") -> str:
    tono = tono if tono in ("negro", "gris", "claro") else "negro"
    n = ""
    if nota:
        lineas = str(nota).split("\n")
        n = f'<div class="nota"><b>{_e(lineas[0])}</b>' + "".join(f"<span>{_e(x)}</span>" for x in lineas[1:]) + "</div>"
    return (f'<div class="kpi"><div class="disco {tono}" role="img" aria-label="{_e(etiqueta)}: {_e(valor)}">'
            f'<span class="et">{_e(etiqueta)}</span><span class="val">{_e(valor)}</span></div>{n}</div>')


def circulo_kpi(valor, etiqueta, tono="negro", nota=""):
    """Un círculo con cifra clave. tono: «negro», «gris» o «claro». `nota`: texto bajo el círculo (la primera
    línea en negrita; las siguientes, en gris; separe con salto de línea)."""
    _md(f'<div class="circulos">{_html_circulo(valor, etiqueta, tono, nota)}</div>')


def fila_circulos(items):
    """Varios círculos que se envuelven en filas. `items`: lista de (valor, etiqueta, tono, nota)."""
    _md('<div class="circulos">' + "".join(_html_circulo(*it) for it in items) + "</div>")


def texto_delta(delta, unidad: str = "") -> str:
    """Texto de comparación con el escenario base (legible sin color)."""
    if abs(delta) < 1e-9:
        return "Igual al escenario base"
    signo = "▲ +" if delta > 0 else "▼ −"
    cifra = fmt_dec(abs(delta), 1) if abs(delta - round(delta)) > 1e-9 else fmt_entero(abs(delta))
    return f"{signo}{cifra}{unidad} frente al base"


def bloque_alerta(activa: bool, detalle: str):
    """Resultado de alerta: ALERTA = caja negra con texto blanco; SIN ALERTA = caja blanca con borde negro."""
    estado, icono, clase = (("ALERTA ACTIVADA", "notification_important", "si") if activa
                            else ("SIN ALERTA", "check_circle", "no"))
    _md(f'<div class="res-alerta {clase}" role="status"><span class="ico" aria-hidden="true">{icono}</span>'
        f'<div><span class="est">{estado}</span><span class="det">{_e(detalle)}</span></div></div>')


def marca_lateral(texto: str = "Trabajo 3 · Redes neuronales"):
    """Rótulo de la barra lateral."""
    st.sidebar.markdown(f'<div class="marca-lateral">{_e(texto)}</div>', unsafe_allow_html=True)


def tabla(df, formatos=None, resaltar=None):
    """Tabla con encabezado negro (HTML). `formatos`: {columna: formato}; `resaltar`: función fila->bool."""
    df = df.reset_index(drop=True)
    sty = df.style.hide(axis="index")
    fmts = {}
    for c in df.columns:  # los decimales sobrantes de pandas (p. ej. 28.000000) se limpian por columna
        if str(df[c].dtype).startswith("float"):
            entero = bool(((df[c].dropna() % 1) == 0).all())
            fmts[c] = "{:.0f}" if entero else "{:.2f}"
    fmts.update({c: f for c, f in (formatos or {}).items() if c in df.columns})
    if fmts:
        sty = sty.format(fmts)
    if resaltar is not None:
        sty = sty.apply(lambda fila: ["background-color: #c9d3d6; font-weight: 700" if resaltar(fila) else ""] * len(fila),
                        axis=1)
    st.table(sty)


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
