"""Punto de entrada de la aplicación. Ejecutar con:  python ejecutar_app.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="Transporte intermunicipal · Redes neuronales", page_icon=":material/directions_bus:",
                   layout="wide", initial_sidebar_state="expanded")

PAGINAS = Path(__file__).resolve().parent / "paginas"
pg = st.navigation([
    st.Page(PAGINAS / "inicio.py", title="Inicio", icon=":material/home:", default=True),
    st.Page(PAGINAS / "demanda.py", title="Demanda y operación", icon=":material/monitoring:"),
    st.Page(PAGINAS / "conduccion.py", title="Conducción distractiva", icon=":material/visibility:"),
    st.Page(PAGINAS / "recomendacion.py", title="Recomendación de destinos", icon=":material/explore:"),
])
import comun  # noqa: E402

comun.marca_lateral("Trabajo 3 · Redes neuronales")
pg.run()
