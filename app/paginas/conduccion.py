"""Módulo 2: detección de conducción distractiva a partir de una imagen."""
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import comun  # noqa: E402

comun.encabezado("Conducción distractiva",
                 "Suba la foto de un conductor: el modelo dice qué está haciendo y si debería sonar una alerta.")

AZUL, ROJO, GRIS, VERDE = "#1f5f8b", "#c0392b", "#7f8c8d", "#2e8b57"
MODELOS = {"ResNet18 con transferencia de aprendizaje (recomendado)": "transfer",
           "CNN propia (más sencilla)": "cnn"}
MAX_LADO = 1600  # se reduce lo que sea más grande para no gastar memoria


@st.cache_resource(show_spinner="Cargando modelo de imágenes…")
def _servicio():
    import servicios_conduccion as sc
    return sc


@st.cache_resource(show_spinner="Cargando modelo de imágenes…")
def _modelo(nombre):
    return _servicio().cargar_modelo(nombre)


@st.cache_data(show_spinner=False)
def _curva():
    return _servicio().curva_umbral()


@st.cache_data(show_spinner=False)
def _clases():
    sc = _servicio()
    return sc.clases(), sc.grupos_alerta(), sc.umbral_recomendado()


@st.cache_data(show_spinner=False)
def _ejemplos():
    return [str(p) for p in _servicio().ejemplos()]


@st.cache_data(show_spinner="Clasificando…")
def _clasificar(datos: bytes, modelo_clave: str):
    """Devuelve (predicción, imagen Grad-CAM) para los bytes de una imagen."""
    import io
    sc = _servicio()
    img = Image.open(io.BytesIO(datos))
    img.load()
    img = img.convert("RGB")
    img.thumbnail((MAX_LADO, MAX_LADO))
    m = _modelo(modelo_clave)
    pred = sc.predecir(img, m)
    return pred, img


@st.cache_data(show_spinner="Calculando el mapa de atención…")
def _mapa(datos: bytes, modelo_clave: str, clase: str):
    import io
    img = Image.open(io.BytesIO(datos)).convert("RGB")
    img.thumbnail((MAX_LADO, MAX_LADO))
    return _servicio().gradcam(img, _modelo(modelo_clave), clase)


nombres, grupos, u_rec = _clases()

# ------------------------------------------------------------------ entrada
with st.container(border=True):
    c_a, c_b = st.columns([3, 2])
    modelo_txt = c_a.radio("Modelo", list(MODELOS), key="m2_modelo", horizontal=False)
    modelo_clave = MODELOS[modelo_txt]
    umbral = c_b.slider("Umbral de alerta", 0.05, 0.95, float(u_rec), 0.05, key="m2_umbral",
                        help="Se activa la alerta cuando la probabilidad de distracción es mayor o igual a este valor. "
                             f"Valor recomendado: {u_rec:.2f}.")
    c_b.caption(f"Recomendado: {u_rec:.2f} (equilibrio cuando no detectar una distracción cuesta 5 veces más "
                "que una falsa alarma).")
    if abs(umbral - u_rec) > 1e-9:
        if c_b.button("Volver al umbral recomendado", key="m2_reset"):
            st.session_state["m2_umbral"] = float(u_rec)
            st.rerun()

    datos = None
    origen_img = ""
    ejemplos = _ejemplos()
    if ejemplos:
        t_sub, t_ej = st.tabs(["Subir una imagen", "Usar una imagen de ejemplo"])
    else:
        t_sub, t_ej = st.container(), None
    with t_sub:
        archivo = st.file_uploader("Imagen del conductor (JPG o PNG)", type=["jpg", "jpeg", "png"], key="m2_archivo")
        if archivo is not None:
            datos = archivo.getvalue()
            origen_img = archivo.name
    if t_ej is not None:
        with t_ej:
            elegido = st.selectbox("Ejemplo", ejemplos, format_func=lambda p: Path(p).name, index=None,
                                   placeholder="Elija una imagen", key="m2_ejemplo")
            if elegido and datos is None:
                datos = Path(elegido).read_bytes()
                origen_img = Path(elegido).name

st.caption("El modelo fue entrenado con fotos tomadas dentro de la cabina, de frente al conductor. "
           "Con otro tipo de imágenes el resultado no es significativo.")

# ------------------------------------------------------------------ resultado
if datos is None:
    st.info("Suba una imagen para ver la clase, las probabilidades, la decisión de alerta y el mapa de atención.",
            icon=":material/upload:")
else:
    try:
        pred, imagen = _clasificar(datos, modelo_clave)
    except (UnidentifiedImageError, OSError, ValueError) as e:
        st.error(f"No se pudo leer la imagen ({e}). Pruebe con otro archivo JPG o PNG.")
        st.stop()

    alerta = _servicio().decision_alerta(pred["prob_alerta"], umbral)
    pa = comun.fmt_dec(pred["prob_alerta"] * 100, 1)
    col_img, col_res = st.columns([2, 3])
    with col_img:
        st.image(imagen, caption=f"Imagen: {origen_img}", width="stretch")
    with col_res:
        r1, r2 = st.columns(2)
        r1.metric("Clase asignada", pred["clase"])
        r2.metric("Confianza en esa clase", f"{comun.fmt_dec(pred['confianza'] * 100, 1)} %")
        if alerta:
            st.error(f"**ALERTA activada.** Probabilidad de distracción: {pa} % (umbral {comun.fmt_dec(umbral)}).",
                     icon=":material/notification_important:")
        else:
            st.success(f"**Sin alerta.** Probabilidad de distracción: {pa} % (umbral {comun.fmt_dec(umbral)}).",
                       icon=":material/check_circle:")
        st.caption("Probabilidad de distracción = suma de las probabilidades de: "
                   + ", ".join(grupos["con_alerta"]) + ". No generan alerta: " + ", ".join(grupos["sin_alerta"]) + ".")

        dfp = pd.DataFrame({"Clase": list(pred["probabilidades"]), "Probabilidad": list(pred["probabilidades"].values())})
        dfp["Tipo"] = np.where(dfp["Clase"].isin(grupos["con_alerta"]), "Genera alerta", "No genera alerta")
        dfp["Es la clase asignada"] = dfp["Clase"] == pred["clase"]
        barras = alt.Chart(dfp).mark_bar().encode(
            y=alt.Y("Clase:N", sort=nombres, title=None),
            x=alt.X("Probabilidad:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            color=alt.Color("Tipo:N", scale=alt.Scale(domain=["Genera alerta", "No genera alerta"],
                                                     range=[ROJO, VERDE]), legend=alt.Legend(orient="bottom")),
            opacity=alt.condition("datum['Es la clase asignada']", alt.value(1.0), alt.value(0.55)),
            tooltip=["Clase", alt.Tooltip("Probabilidad:Q", format=".1%"), "Tipo"])
        etiquetas = alt.Chart(dfp).mark_text(align="left", dx=4).encode(
            y=alt.Y("Clase:N", sort=nombres), x="Probabilidad:Q", text=alt.Text("Probabilidad:Q", format=".1%"))
        st.altair_chart((barras + etiquetas).properties(height=230), width="stretch")

    st.subheader("Mapa de atención (Grad-CAM)")
    cg1, cg2 = st.columns([2, 3])
    with cg2:
        clase_mapa = st.selectbox("Clase a explicar", nombres, index=nombres.index(pred["clase"]), key="m2_clase_mapa",
                                  help="Por defecto, la clase asignada. Las zonas rojas son las que más pesaron.")
        st.markdown("Las zonas **cálidas (rojo y amarillo)** son las partes de la imagen que más empujaron al "
                    "modelo hacia la clase elegida; las frías pesaron poco. Sirve para comprobar que el modelo "
                    "mira manos, cara o celular y no el fondo.")
    with cg1:
        try:
            st.image(_mapa(datos, modelo_clave, clase_mapa), caption=f"Atención del modelo hacia: {clase_mapa}",
                     width="stretch")
        except Exception as e:  # el mapa es complementario: no debe tumbar la página
            st.warning(f"No se pudo generar el mapa de atención: {e}")

# ------------------------------------------------------------------ curva de umbral
st.subheader("¿Qué tan bien funciona cada umbral?")
st.markdown("Por cada **1.000 imágenes** de prueba, cuántas veces el sistema da **alarma falsa** (avisa sin que haya "
            "distracción) y cuántas **no detecta** una distracción real. Subir el umbral baja las falsas alarmas "
            "pero deja pasar más distracciones. Promedio de 30 entrenamientos con semillas distintas.")
cur = _curva().sort_values("Umbral")
x = cur["Umbral"].to_numpy()
fila_sel = {"Umbral": float(umbral)}
for c in ("Falsas alarmas por 1.000", "No detectadas por 1.000", "Sensibilidad", "Especificidad",
          "Costo por 1.000 (c_FN/c_FP=5)"):
    fila_sel[c] = float(np.interp(umbral, x, cur[c].to_numpy()))
k1, k2, k3 = st.columns(3)
k1.metric(f"Falsas alarmas por 1.000 (umbral {comun.fmt_dec(umbral)})", comun.fmt_dec(fila_sel["Falsas alarmas por 1.000"], 1))
k2.metric(f"No detectadas por 1.000 (umbral {comun.fmt_dec(umbral)})", comun.fmt_dec(fila_sel["No detectadas por 1.000"], 1))
k3.metric("Sensibilidad ante distracciones", f"{fila_sel['Sensibilidad'] * 100:.1f} %".replace(".", ","))
if not np.isclose(x, umbral).any():
    st.caption("El umbral elegido no está entre los evaluados; sus valores se interpolan entre los dos más cercanos.")

largo = cur.melt(id_vars="Umbral", value_vars=["Falsas alarmas por 1.000", "No detectadas por 1.000"],
                 var_name="Error", value_name="Por cada 1.000 imágenes")
lineas = alt.Chart(largo).mark_line(point=True).encode(
    x=alt.X("Umbral:Q", scale=alt.Scale(domain=[0.05, 0.95])), y=alt.Y("Por cada 1.000 imágenes:Q"),
    color=alt.Color("Error:N", scale=alt.Scale(range=[AZUL, ROJO]), legend=alt.Legend(orient="bottom", title=None)),
    tooltip=["Umbral", "Error", alt.Tooltip("Por cada 1.000 imágenes:Q", format=".1f")])
regla = alt.Chart(pd.DataFrame({"Umbral": [umbral]})).mark_rule(color="#222", strokeWidth=2).encode(x="Umbral:Q")
reco = alt.Chart(pd.DataFrame({"Umbral": [u_rec]})).mark_rule(color=GRIS, strokeDash=[4, 4]).encode(x="Umbral:Q")
st.altair_chart((lineas + reco + regla).properties(height=300), width="stretch")
st.caption("Línea negra: umbral elegido. Línea gris punteada: umbral recomendado.")

tabla = pd.concat([cur, pd.DataFrame([fila_sel])], ignore_index=True).drop_duplicates("Umbral", keep="first")
tabla = tabla.sort_values("Umbral").reset_index(drop=True)


def _resaltar(fila):
    return ["background-color: #ffe9a8; font-weight: 600" if np.isclose(fila["Umbral"], umbral) else ""] * len(fila)


st.dataframe(
    tabla.style.apply(_resaltar, axis=1).format({"Umbral": "{:.2f}", "Falsas alarmas por 1.000": "{:.1f}",
                                                 "No detectadas por 1.000": "{:.1f}", "Sensibilidad": "{:.3f}",
                                                 "Especificidad": "{:.3f}",
                                                 "Costo por 1.000 (c_FN/c_FP=5)": "{:.1f}"}),
    hide_index=True, width="stretch")
st.caption("Fila resaltada: umbral elegido. Costo relativo: una distracción no detectada se pondera 5 veces más que "
           "una falsa alarma; el mínimo está cerca de 0,30.")
