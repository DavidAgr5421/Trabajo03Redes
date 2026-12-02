"""Página de inicio: descripción de los módulos y enlaces."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import comun  # noqa: E402

comun.estilo()
comun.portada("Redes neuronales para una empresa de transporte intermunicipal",
              "Universidad Nacional de Colombia · Facultad de Minas", "Diciembre 2026")
comun.agenda([("1.1", "Demanda y operación", "02"), ("1.2", "Conducción distractiva", "03"),
              ("1.3", "Recomendación de destinos", "04")],
             titulo="Índice", organizacion="Trabajo 3 · Redes neuronales")

st.caption("Tres módulos: demanda y operación, seguridad en cabina y recomendación de destinos.")

st.markdown(
    "Esta aplicación reúne los modelos entrenados en el trabajo. Use el menú de la izquierda para entrar a "
    "cada módulo; en todos ellos puede probar el modelo y ver cuánto se puede confiar en él.")

c1, c2, c3 = st.columns(3)
with c1:
    with st.container(border=True):
        comun.subtitulo_icono("monitoring", "1.1 Demanda y operación")
        st.markdown(
            "Pronostica cuántos **pasajeros** tendrá una ruta en los próximos **30 días** (con un rango "
            "P90 para días de alta demanda) y lo traduce en **vehículos y conductores** necesarios por día. "
            "Puede cambiar la ocupación objetivo, las horas de operación, el ausentismo y otros parámetros "
            "para ver cómo se mueve la flota.\n\n"
            "*Modelos:* red recurrente GRU y perceptrón multicapa (MLP).")
with c2:
    with st.container(border=True):
        comun.subtitulo_icono("visibility", "1.2 Conducción distractiva")
        st.markdown(
            "Recibe la **foto de un conductor** y dice qué está haciendo (conducción segura, giro, "
            "escribir, hablar por celular u otra actividad). Decide si **se activa una alerta** según un "
            "umbral que usted elige y muestra con un mapa de calor (Grad-CAM) en qué parte de la imagen "
            "se fijó el modelo.\n\n"
            "*Modelos:* ResNet18 con transferencia de aprendizaje y una CNN propia.")
with c3:
    with st.container(border=True):
        comun.subtitulo_icono("explore", "1.3 Recomendación de destinos")
        st.markdown(
            "Sugiere **destinos turísticos** a un cliente existente a partir de su historial, o a un "
            "cliente nuevo a partir de las **preferencias** que indique (tipo de destino, estado, "
            "adultos y niños).\n\n"
            "*Modelo:* red neuronal de filtrado colaborativo con contenido (Content-NCF).")

comun.subtitulo_icono("flag", "Cómo empezar")
st.markdown(
    "1. Elija un módulo en el menú de la izquierda.\n"
    "2. Ajuste los controles (ruta, imagen, usuario, parámetros). Los resultados se actualizan solos.\n"
    "3. Lea las notas de cada página: indican qué tan confiable es cada resultado.")

comun.subtitulo_icono("fact_check", "Qué tan bien funcionan (resumen honesto)")
comun.fila_circulos([
    ("692", "MAE", "negro", "Demanda\nvs 628 de la referencia estacional"),
    ("94,6 %", "Exactitud", "gris", "Conducción\nCNN propia: 77,1 %"),
    ("≤ 0,009", "Hit-rate@10", "claro", "Recomendación\nsin valor predictivo demostrado"),
])
with st.container(border=True):
    st.markdown(
        "- **Demanda:** en el bloque de prueba, el MAE de las redes (GRU y MLP, promedio de 30 semillas) "
        "es de unos 692 pasajeros por ruta y día, algo peor que el método de referencia “mismo día de las "
        "últimas semanas” (628). Las redes sí aportan una banda P90 mejor calibrada en la pérdida de "
        "cuantil (pinball).\n"
        "- **Conducción:** el modelo de transferencia acierta en el 94,6 % de las imágenes de prueba "
        "(la CNN propia, 77,1 %).\n"
        "- **Recomendación:** las métricas son muy bajas (hit-rate@10 de 0,009 o menos): los datos "
        "tienen interacciones casi aleatorias, por lo que las recomendaciones no tienen valor predictivo "
        "demostrado.")

comun.subtitulo_icono("menu_book", "Documentación y videos")
cfg = comun.config_app()
b1, b2 = st.columns(2)
b1.link_button("Reporte técnico", cfg["reporte_tecnico"], icon=":material/description:", width="stretch")
b2.link_button("Repositorio en GitHub", cfg["repositorio"], icon=":material/code:", width="stretch")

st.markdown("**Video promocional**")
if cfg.get("video_promocional"):
    url_v = str(cfg["video_promocional"])
    if url_v.lower().endswith((".mp4", ".webm", ".ogg")) or "youtube.com/" in url_v or "youtu.be/" in url_v:
        st.video(url_v)
    else:
        st.link_button("Ver video promocional", url_v, icon=":material/play_circle:")
else:
    st.caption("Próximamente.")

st.markdown("**Videos de contribución individual**")
videos = cfg.get("videos_contribucion") or []
if not videos:
    st.caption("Próximamente.")
for v in videos:
    nombre = (v or {}).get("nombre", "Integrante")
    url = (v or {}).get("url", "")
    if url:
        st.link_button(f"{nombre}", url, icon=":material/play_circle:")
    else:
        st.markdown(f"- {nombre}: *próximamente*")
