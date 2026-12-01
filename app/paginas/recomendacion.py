"""Módulo 3: recomendación de destinos turísticos."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import comun  # noqa: E402

comun.encabezado("Recomendación de destinos",
                 "Destinos sugeridos para un cliente existente o para un perfil nuevo.")


@st.cache_resource(show_spinner="Cargando modelo de recomendación…")
def _servicio():
    import servicios_recomendacion as sr
    sr.cargar()
    return sr


@st.cache_data(show_spinner=False)
def _usuarios():
    return _servicio().usuarios()


@st.cache_data(show_spinner=False)
def _opciones():
    return _servicio().opciones_preferencias()


@st.cache_data(show_spinner=False)
def _historial(uid):
    return _servicio().historial(uid)


@st.cache_data(show_spinner=False)
def _recomendar(uid, k):
    return _servicio().recomendar(uid, k)


@st.cache_data(show_spinner=False)
def _recomendar_nuevo(tipos, estados, adultos, ninos, genero, k):
    return _servicio().recomendar_perfil_nuevo(
        {"tipos": list(tipos), "estados": list(estados), "adultos": adultos, "ninos": ninos, "genero": genero}, k)


st.warning(
    "**Lea esto antes de usar las recomendaciones.** Las métricas del modelo en este conjunto de datos son muy bajas "
    "(hit-rate@10 de 0,009 o menos): las interacciones entre clientes y destinos parecen casi aleatorias. Por eso "
    "estas recomendaciones **no tienen valor predictivo demostrado**; la página sirve para ver cómo funcionaría el "
    "sistema, no para tomar decisiones comerciales. Además, el catálogo tiene 1.000 destinos pero solo 5 nombres "
    "distintos: use el **DestinoID** para distinguirlos.", icon=":material/warning:")

modo = st.radio("¿Para quién quiere recomendar?", ["Cliente existente", "Perfil nuevo"], horizontal=True, key="m3_modo")
k = st.slider("Cantidad de destinos a recomendar (K)", 1, 20, 10, key="m3_k")

cfg_tabla = {"DestinoID": st.column_config.NumberColumn("DestinoID", format="%d"),
             "Popularidad": st.column_config.NumberColumn(format="%.2f"),
             "Score": st.column_config.NumberColumn(format="%.4f")}

if modo == "Cliente existente":
    us = _usuarios()
    etiquetas = {int(r.UserID): f"{int(r.UserID)} · {r.Nombre} · {r.Preferencias}" for r in us.itertuples()}
    uid = st.selectbox("Cliente (escriba su número, nombre o preferencia para buscar)", list(etiquetas),
                       format_func=lambda i: etiquetas[i], key="m3_usuario")
    u = us[us["UserID"] == uid].iloc[0]
    prefs = (str(u["Preferencias"]).replace("Beaches", "Playas").replace("Historical", "Histórico")
             .replace("Nature", "Naturaleza").replace("Adventure", "Aventura").replace("City", "Ciudad"))
    with st.container(border=True):
        st.markdown(f"**{u['Nombre']}** (cliente #{uid}) · Preferencias declaradas: **{prefs}** · "
                    f"Viaja con {int(u['Adultos'])} adulto(s) y {int(u['Niños'])} niño(s) · "
                    f"Destinos ya calificados: **{int(u['Interacciones'])}**")

    col_h, col_r = st.columns(2)
    with col_h:
        st.subheader("Historial del cliente")
        h = _historial(int(uid))
        if h.empty:
            st.caption("Este cliente aún no ha calificado destinos.")
        else:
            st.dataframe(h, hide_index=True, width="stretch", column_config=cfg_tabla)
        st.caption("Calificación de 1 a 5. Estos destinos no se vuelven a recomendar.")
    with col_r:
        st.subheader(f"{k} destinos recomendados")
        r = _recomendar(int(uid), int(k))
        st.dataframe(r, hide_index=True, width="stretch", column_config=cfg_tabla)
        st.caption("Score: probabilidad estimada de que el cliente califique el destino con 4 o más (sin calibrar; "
                   "úsela solo para ordenar).")
else:
    op = _opciones()
    st.markdown("Marque lo que le interesa al cliente nuevo. El sistema sube los destinos populares que "
                "coinciden con el tipo o el estado elegidos (y favorece naturaleza y aventura en grupos de 4 o más).")
    a, b = st.columns(2)
    tipos = a.multiselect("Tipos de destino", op["tipos"], default=["Playas"], key="m3_tipos")
    estados = b.multiselect("Estados (opcional)", op["estados"], key="m3_estados")
    c1, c2, c3 = st.columns(3)
    adultos = c1.selectbox("Adultos", op["adultos"], key="m3_adultos")
    ninos = c2.selectbox("Niños", op["ninos"], key="m3_ninos")
    genero = c3.selectbox("Género", op["genero"], key="m3_genero",
                          help="Solo informativo: el modelo no lo usa para recomendar.")
    if not tipos and not estados:
        st.info("Sin preferencias marcadas, se muestran los destinos más populares.")
    st.subheader(f"{k} destinos recomendados")
    r = _recomendar_nuevo(tuple(tipos), tuple(estados), int(adultos), int(ninos), genero, int(k))
    st.dataframe(r, hide_index=True, width="stretch", column_config=cfg_tabla)
    st.caption("Un cliente nuevo no tiene historial, así que no se puede usar la red neuronal (que aprende un perfil por "
               "cliente). Se usa la estrategia de arranque en frío del proyecto: popularidad del destino más un bono "
               "si coincide con las preferencias. Score: puntaje de ordenamiento, no una probabilidad.")
