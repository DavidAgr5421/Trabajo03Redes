"""Módulo 1: pronóstico de demanda a 30 días y dimensionamiento de flota y conductores."""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import comun  # noqa: E402

comun.encabezado("1.1", "Demanda y operación",
                 "Pronóstico de pasajeros por ruta a 30 días y flota y conductores que se necesitan.")

MODELOS = {"Red recurrente GRU": "rnn", "Perceptrón multicapa (MLP)": "mlp"}
NEGRO, GRIS_OSC, GRIS, GRIS_MEDIO, CLARO = "#0b0b0b", "#3a3a3a", "#6b6b6b", "#9a9a9a", "#c9d3d6"


# ------------------------------------------------------------------ carga con caché
@st.cache_resource(show_spinner="Cargando modelos de demanda…")
def _servicios():
    import servicios_demanda as sd
    sd.cargar()
    import dimensionamiento as dm
    return sd, dm


@st.cache_data(show_spinner=False)
def _rutas():
    sd, _ = _servicios()
    return sd.rutas_disponibles()


@st.cache_data(show_spinner=False)
def _pronostico(ruta_id, modelo):
    sd, _ = _servicios()
    return sd.pronosticar(ruta_id, modelo)


@st.cache_data(show_spinner=False)
def _historia(ruta_id, dias):
    sd, _ = _servicios()
    return sd.historia(ruta_id, dias)


@st.cache_data(show_spinner=False)
def _operacion():
    _, dm = _servicios()
    return dm.cargar_operacion()


@st.cache_data(show_spinner=False)
def _fechas_clave():
    sd, _ = _servicios()
    return sd.ultimo_origen_valido(), sd.fin_datos()


@st.cache_data(show_spinner=False)
def _dimensionar(pron, ruta_id, columna, params):
    sd, dm = _servicios()
    p = pron.assign(ruta_id=ruta_id)
    return dm.dimensionar(p, sd.cargar()["rutas"], _operacion(), columna=columna, **dict(params))


@st.cache_data(show_spinner="Calculando sensibilidad…")
def _sensibilidad(pron, ruta_id, columna, ocupacion, jornada_h, ausentismo):
    sd, dm = _servicios()
    p = pron.assign(ruta_id=ruta_id)
    return dm.sensibilidad(p, sd.cargar()["rutas"], _operacion(), ocupacion=ocupacion, columna=columna,
                           jornada_h=jornada_h, ausentismo=ausentismo)


@st.cache_data(show_spinner=False)
def _prueba(ruta_id, modelo):
    sd, _ = _servicios()
    return sd.pronostico_prueba(ruta_id, modelo)


@st.cache_data(show_spinner=False)
def _metricas():
    sd, _ = _servicios()
    return sd.metricas_prueba()


@st.cache_data(show_spinner=False)
def _rutas_con_prueba():
    sd, _ = _servicios()
    r = sd.cargar()["rutas"]
    return set(r.loc[r["evaluar"].astype(bool), "ruta_id"])


# ------------------------------------------------------------------ selección común
rutas = _rutas()
nombre_de = dict(zip(rutas["ruta_id"], rutas["nombre"]))
cfg = _operacion()
origen_valido, fin_datos = _fechas_clave()

col_r, col_m = st.columns([3, 2])
ruta_id = col_r.selectbox("Ruta (escriba para buscar)", rutas["ruta_id"].tolist(),
                          format_func=lambda r: f"{nombre_de[r]}  ·  {r}", key="m1_ruta")
modelo_nombre = col_m.radio("Modelo de pronóstico", list(MODELOS), horizontal=True, key="m1_modelo")
modelo = MODELOS[modelo_nombre]
info_ruta = rutas.set_index("ruta_id").loc[ruta_id]

tab_pron, tab_prueba = st.tabs([":material/monitoring: Pronóstico y operación",
                                ":material/fact_check: Desempeño en prueba"])

# =================================================================== PESTAÑA 1
with tab_pron:
    st.warning(
        "**Advertencia sobre los datos de entrada.** La ventana que alimenta el pronóstico incluye los días "
        "**31 de marzo al 5 de abril de 2026 (Semana Santa)**, para los que no hay datos confiables: se "
        "rellenaron con el mismo día de la semana anterior y el modelo los recibe marcados como faltantes. "
        f"El último día con dato completo es el {origen_valido:%d/%m/%Y}; la serie llega al "
        f"{fin_datos:%d/%m/%Y} con ese día incompleto. Tome el pronóstico de las primeras semanas con cautela.",
        icon=":material/warning:")

    pron = _pronostico(ruta_id, modelo)
    hist = _historia(ruta_id, 120)

    # --------- parámetros operativos
    with st.expander("Parámetros operativos (cambie los que quiera y vea el efecto abajo)", expanded=True):
        base_occ = float(cfg["ocupacion_objetivo"])
        base_h = float(cfg["horas_operacion_dia"])
        pers = cfg.get("personal", {})
        base_j = float(pers.get("jornada_diaria_h", 8))
        base_a = float(pers.get("ausentismo", 0.0))
        clases_veh = cfg["clases_vehiculo"]

        p1, p2, p3 = st.columns(3)
        cuantil = p1.radio("Demanda usada para dimensionar", ["Puntual (media, μ)", "Prudente (cuantil P90)"],
                           key="m1_cuantil",
                           help="P90: demanda que solo se supera 1 de cada 10 veces. Dimensiona con más holgura.")
        ocupacion = p1.slider("Ocupación objetivo de cada salida", 0.50, 1.00, base_occ, 0.01, format="%.2f",
                              key="m1_occ", help="Fracción de sillas que se planea ocupar por despacho.")
        factor = p2.slider("Cambio de demanda (%)", -30, 30, 0, 5, key="m1_factor",
                           help="Escenario: la demanda real resulta mayor o menor que el pronóstico.")
        horas = p2.slider("Horas de operación por día", 8, 24, int(base_h), 1, key="m1_horas")
        jornada = p3.slider("Jornada de un conductor (horas)", 6, 12, int(base_j), 1, key="m1_jornada")
        ausent = p3.slider("Ausentismo de conductores (%)", 0, 25, int(round(base_a * 100)), 1, key="m1_aus")
        cap_op = {"Automática (según la ruta)": None} | {f"{k.replace('_', ' ').capitalize()} · {v} sillas": v
                                                         for k, v in clases_veh.items()}
        cap_txt = p3.selectbox("Capacidad del vehículo", list(cap_op), key="m1_cap",
                               help="Automática: la clase más pequeña que cubre los pasajeros por salida de la ruta.")
        st.caption("Valores de partida tomados de la configuración operativa del proyecto: la jornada de 7 h sale de "
                   "la normativa laboral citada en el reporte; ocupación, velocidad, horas de operación y "
                   "ausentismo son supuestos declarados.")

    col = "mu" if cuantil.startswith("Puntual") else "q90"
    params = (("ocupacion", float(ocupacion)), ("factor_demanda", 1 + factor / 100),
              ("capacidad", cap_op[cap_txt]), ("horas_operacion", float(horas)),
              ("jornada_h", float(jornada)), ("ausentismo", ausent / 100))
    params_base = (("ocupacion", base_occ), ("factor_demanda", 1.0), ("capacidad", None),
                   ("horas_operacion", base_h), ("jornada_h", base_j), ("ausentismo", base_a))
    esc = _dimensionar(pron, ruta_id, col, params)
    base = _dimensionar(pron, ruta_id, "mu", params_base)

    # --------- gráfico de pronóstico
    comun.subtitulo_icono("show_chart", "Pasajeros por día: historia reciente y pronóstico a 30 días")
    h_mal = hist[~hist["confiable"]]
    f = pron
    h_ok = hist[hist["confiable"]].assign(tramo=(~hist["confiable"]).cumsum()[hist["confiable"]])  # corta la línea en los huecos
    linea_h = alt.Chart(h_ok).mark_line(color=GRIS_MEDIO, strokeWidth=1.6).encode(
        detail="tramo:N",
        x=alt.X("fecha:T", title="Fecha"), y=alt.Y("pasajeros:Q", title="Pasajeros por día"),
        tooltip=[alt.Tooltip("fecha:T", title="Fecha"), alt.Tooltip("pasajeros:Q", title="Observado", format=",.0f")])
    capas = [linea_h]
    if len(h_mal):
        franja = pd.DataFrame({"ini": h_mal["fecha"], "fin": h_mal["fecha"] + pd.Timedelta(days=1)})
        capas.append(alt.Chart(franja).mark_rect(color=CLARO, opacity=0.65).encode(x="ini:T", x2="fin:T"))
    banda = alt.Chart(f).mark_area(color=GRIS_OSC, opacity=0.14).encode(x="fecha:T", y="mu:Q", y2="q90:Q")
    l_mu = alt.Chart(f).mark_line(color=NEGRO, strokeWidth=2.6).encode(
        x="fecha:T", y="mu:Q",
        tooltip=[alt.Tooltip("fecha:T", title="Fecha"), alt.Tooltip("mu:Q", title="Pronóstico (μ)", format=",.0f"),
                 alt.Tooltip("q90:Q", title="P90", format=",.0f")])
    l_q = alt.Chart(f).mark_line(color=GRIS_OSC, strokeWidth=1.8, strokeDash=[6, 3]).encode(x="fecha:T", y="q90:Q")
    capas += [banda, l_mu, l_q]
    if factor != 0:
        f2 = f.assign(usada=(f[col] * (1 + factor / 100)).clip(lower=0))
        capas.append(alt.Chart(f2).mark_line(color=NEGRO, strokeDash=[1, 3], strokeWidth=2.4).encode(
            x="fecha:T", y="usada:Q"))
    comun.grafico(alt.layer(*capas).properties(height=340).interactive(bind_y=False))
    leyenda = ("Línea gris media: pasajeros observados (últimos 120 días). Línea negra continua: pronóstico medio (μ). "
               "Línea gris oscura de trazos y banda: P90, la demanda que solo se supera 1 de cada 10 veces. "
               "Franja gris clara: días sin datos confiables.")
    if factor != 0:
        leyenda += f" Línea negra de puntos: demanda usada con el cambio de {factor:+d} %."
    st.caption(f"Ruta {nombre_de[ruta_id]} ({info_ruta['dist_km']:.0f} km), {modelo_nombre}. " + leyenda)

    # --------- resultados de dimensionamiento
    comun.subtitulo_icono("directions_bus", "Flota y conductores requeridos")
    clase = esc["clase"].iloc[0]
    cap = int(esc["capacidad"].iloc[0])
    vueltas = int(esc["vueltas"].iloc[0])
    pico_v, pico_c = int(esc["vehiculos"].max()), int(esc["conductores"].max())
    bpico_v, bpico_c = int(base["vehiculos"].max()), int(base["conductores"].max())
    d_vm = round(esc["vehiculos"].mean() - base["vehiculos"].mean(), 1)
    d_sm = round(esc["despachos"].mean() - base["despachos"].mean(), 1)
    comun.fila_circulos([
        (pico_v, "Pico vehículos", "negro", f"Pico de vehículos\n{comun.texto_delta(pico_v - bpico_v)}"),
        (pico_c, "Pico conductores", "gris", f"Pico de conductores\n{comun.texto_delta(pico_c - bpico_c)}"),
        (comun.fmt_dec(esc["vehiculos"].mean(), 1), "Vehículos / día", "claro",
         f"Vehículos por día (promedio)\n{comun.texto_delta(d_vm)}"),
        (comun.fmt_dec(esc["despachos"].mean(), 1), "Salidas / día", "negro",
         f"Salidas por día (promedio)\n{comun.texto_delta(d_sm)}"),
    ])
    st.caption(f"Vehículo asignado: {clase} de {cap} sillas · ciclo ida y regreso {esc['ciclo_h'].iloc[0]:.1f} h · "
               f"{vueltas} vuelta(s) por vehículo y día · {int(esc['turnos_por_vehiculo'].iloc[0])} turno(s) de "
               "conductor. Los triángulos comparan con el escenario base (demanda puntual y parámetros de partida). "
               "La ruta se dimensiona sola, sin acoplar la flota de su regreso.")

    esc_b = esc
    cv, cc = st.columns(2)
    for ct, campo, titulo in ((cv, "vehiculos", "Vehículos por día"), (cc, "conductores", "Conductores por día")):
        barras = alt.Chart(esc_b).mark_bar(color=NEGRO, opacity=0.9).encode(
            x=alt.X("fecha:T", title="Fecha"), y=alt.Y(f"{campo}:Q", title=titulo),
            tooltip=[alt.Tooltip("fecha:T", title="Fecha"), alt.Tooltip(f"{campo}:Q", title=titulo),
                     alt.Tooltip("demanda:Q", title="Demanda usada", format=",.0f"),
                     alt.Tooltip("despachos:Q", title="Salidas")])
        lin = alt.Chart(base).mark_line(color=GRIS, strokeWidth=2, strokeDash=[4, 3]).encode(x="fecha:T", y=f"{campo}:Q")
        with ct:
            st.markdown(f"**{titulo}**")
            comun.grafico((barras + lin).properties(height=250))
    st.caption("Barras negras: escenario elegido. Línea gris de trazos: escenario base.")

    with st.expander("Ver tabla diaria"):
        tabla = esc[["fecha", "demanda", "despachos", "vehiculos", "conductores"]].copy()
        tabla["fecha"] = tabla["fecha"].dt.strftime("%d/%m/%Y")
        tabla["demanda"] = tabla["demanda"].round(0).astype(int)
        comun.tabla(tabla.rename(columns={"fecha": "Fecha", "demanda": "Demanda usada", "despachos": "Salidas",
                                          "vehiculos": "Vehículos", "conductores": "Conductores"}))

    with st.expander("Sensibilidad: qué parámetro mueve más la flota (pico de vehículos)"):
        sens = _sensibilidad(pron, ruta_id, col, float(ocupacion), float(jornada), ausent / 100)
        nom = {"factor_demanda": "Cambio de demanda", "ocupacion": "Ocupación objetivo",
               "capacidad": "Capacidad del vehículo", "horas_operacion": "Horas de operación",
               "velocidad_kmh": "Velocidad media"}
        s = sens[sens["parametro"] != "base"].copy()
        s["Parámetro"] = s["parametro"].map(nom)
        s["Cambio del parámetro"] = (s["variacion"] * 100).round(0).astype(int).astype(str) + " %"
        base_pico = int(sens.loc[sens["parametro"] == "base", "pico_vehiculos"].iloc[0])
        s["Cambio del pico de vehículos (%)"] = (100 * (s["pico_vehiculos"] / base_pico - 1)).round(1)
        graf = alt.Chart(s).mark_bar().encode(
            y=alt.Y("Parámetro:N", title=None), x=alt.X("Cambio del pico de vehículos (%):Q"),
            yOffset="Cambio del parámetro:N",
            color=alt.Color("Cambio del parámetro:N", legend=alt.Legend(title="Cambio"),
                            scale=alt.Scale(range=[NEGRO, GRIS, GRIS_MEDIO, CLARO])),
            tooltip=["Parámetro", "Cambio del parámetro", "pico_vehiculos", "Cambio del pico de vehículos (%)"])
        comun.grafico(graf.properties(height=330))
        st.caption(f"Con los parámetros actuales, el pico base es de {base_pico} vehículos. "
                   "Cada barra cambia un parámetro a la vez (±10 % y ±20 %; el cambio de demanda llega a ±20 %).")

# =================================================================== PESTAÑA 2
with tab_prueba:
    st.markdown(
        "Aquí se comprueba qué tan bien habría acertado el modelo en semanas ya observadas (bloque de prueba, "
        "no usado para entrenar). Se compara el pronóstico con lo que realmente ocurrió. La banda gris clara "
        "muestra cuánto cambia el pronóstico entre 30 entrenamientos con semillas distintas (mínimo a máximo).")
    if ruta_id not in _rutas_con_prueba():
        st.info("La evaluación en prueba se hizo solo en 10 rutas de mayor tráfico. Elija otra ruta arriba "
                "para ver su desempeño; el pronóstico de la primera pestaña sí funciona para todas.")
    else:
        pp = _prueba(ruta_id, modelo)
        origs = sorted(pp["origen"].unique())
        o_sel = st.selectbox("Origen del pronóstico (día desde el que se predice)", origs,
                             format_func=lambda d: f"{pd.Timestamp(d):%d/%m/%Y}", key="m1_origen")
        d = pp[pp["origen"] == o_sel]
        base_ch = alt.Chart(d).encode(x=alt.X("fecha:T", title="Fecha"))
        band = base_ch.mark_area(color=GRIS_MEDIO, opacity=0.3).encode(
            y=alt.Y("mu_min:Q", title="Pasajeros por día"), y2="mu_max:Q")
        l_mu = base_ch.mark_line(color=GRIS, strokeWidth=2.8).encode(y="mu:Q")
        l_q = base_ch.mark_line(color=GRIS_OSC, strokeWidth=1.8, strokeDash=[6, 3]).encode(y="q90:Q")
        l_y = base_ch.mark_line(color=NEGRO, strokeWidth=1.4, point=alt.OverlayMarkDef(color=NEGRO, size=40)).encode(
            y="y:Q", tooltip=[alt.Tooltip("fecha:T", title="Fecha"), alt.Tooltip("y:Q", title="Real", format=",.0f"),
                              alt.Tooltip("mu:Q", title="Pronóstico", format=",.0f"),
                              alt.Tooltip("q90:Q", title="P90", format=",.0f"),
                              alt.Tooltip("mu_min:Q", title="Mínimo entre semillas", format=",.0f"),
                              alt.Tooltip("mu_max:Q", title="Máximo entre semillas", format=",.0f")])
        l_n = base_ch.mark_line(color=GRIS_MEDIO, strokeWidth=2, strokeDash=[1, 3]).encode(y="naive:Q")
        comun.grafico(alt.layer(band, l_n, l_mu, l_q, l_y).properties(height=340))
        st.caption("Línea negra con puntos: real. Línea gris gruesa: pronóstico medio entre 30 semillas, con la banda gris "
                   "clara del mínimo al máximo. Línea gris oscura de trazos: P90. Línea gris de puntos: referencia del "
                   "mismo día en las últimas 4 semanas.")
        cobertura = float((d["y"] <= d["q90"]).mean())
        mae = float((d["y"] - d["mu"]).abs().mean())
        mae_n = float((d["y"] - d["naive"]).abs().mean())
        k1, k2, k3 = st.columns(3)
        k1.metric("Error absoluto medio del modelo", comun.fmt_entero(mae))
        k2.metric("Error de la referencia estacional", comun.fmt_entero(mae_n))
        k3.metric("Días en que lo real no superó el P90", f"{cobertura * 100:.0f} %",
                  help="Debería ser cercano al 90 % si la banda está bien calibrada.")

    comun.subtitulo_icono("table_chart", "Comparación de métricas (rutas evaluadas, conjunto de prueba)")
    met = _metricas()
    bloques = {"Todo el horizonte (días 1-30)": "h1-30", "Días 1-7": "h1-7", "Días 8-14": "h8-14",
               "Días 15-30": "h15-30"}
    b_txt = st.radio("Horizonte", list(bloques), horizontal=True, key="m1_bloque")
    t = met[(met["bloque"] == bloques[b_txt]) & (met["estad"].isin(["valor", "media"]))].copy()
    nm = {"naive_estacional": "Referencia: mismo día de las últimas 4 semanas",
          "regresion_poisson": "Regresión de Poisson",
          "mlp": "MLP (media de 30 semillas)", "rnn": "GRU (media de 30 semillas)"}
    t["Modelo"] = t["modelo"].map(nm)
    t = t[["Modelo", "MAE", "RMSE", "MASE", "pinball", "cobertura"]].rename(
        columns={"pinball": "Pinball P90", "cobertura": "Cobertura P90"})
    comun.tabla(t, formatos={"MAE": "{:.1f}", "RMSE": "{:.1f}", "MASE": "{:.3f}", "Pinball P90": "{:.1f}",
                             "Cobertura P90": "{:.3f}"})
    st.caption("MAE y RMSE: error en pasajeros por día (menor es mejor). MASE: error frente a la referencia ingenua. "
               "Pinball P90: calidad de la banda P90 (menor es mejor). Cobertura P90: fracción de días en que lo real "
               "quedó por debajo del P90 (ideal: 0,90). Las redes no mejoran el error medio de la referencia "
               "estacional, pero entregan una banda P90 con mejor pinball.")
