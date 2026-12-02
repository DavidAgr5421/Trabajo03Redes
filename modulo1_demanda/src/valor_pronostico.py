"""Pregunta de negocio 3: valor del pronóstico para dimensionar flota.

Para el periodo de prueba, por ruta y día: despachos planeados = ceil(d / (cap * ocupación));
vehículos = ceil(despachos / vueltas_por_vehículo_día), con
    ciclo = 2*dist/vel + 2*alistamiento ;  vueltas = max(1, floor(horas_op / ciclo)).
Una vuelta (ida + regreso) cubre un despacho en cada sentido. LIMITACIÓN: aquí se dimensiona cada ruta
dirigida por separado, suponiendo que el vehículo que hace la ida de la ruta r también hace el regreso
(ruta de regreso) y que la demanda del sentido contrario es similar; no se acopla la flota de r y su ruta
de regreso (eso exigiría un modelo conjunto con balance de vehículos en ambos terminales).

d = mu (pronóstico puntual) o d = q90 (cuantil alto) de la mejor red (menor MAE medio en prueba; con
varias semillas se reporta media ± sd entre semillas) y de la mejor referencia (menor MAE en prueba).
  asientos = despachos * cap ; sin_atender = max(0, y - asientos)
  veh_real = vehículos con d = y ; sobrantes = max(0, veh_plan - veh_real) ; faltantes = max(0, veh_real - veh_plan)
Costo = c_u * sin_atender + c_v * veh_sobrantes; con c_u = 1 se barre la razón r = c_v/c_u.
Newsvendor (docs/fundamentacion_parteB.md sec. 5): con c_o = c_v / asientos_por_vehículo_día (costo por silla
sobrante), tau* = c_u/(c_u+c_o) = 1/(1 + r/asientos_por_vehículo_día).

Uso: python src/valor_pronostico.py [--raiz DIR] [--config config/operacion.yaml] [--set clave=valor ...]
        [--ocupacion 0.85] [--cuantil-col q90] [--red mlp|rnn] [--referencia naive_estacional]
        [--sufijo _x] [--pred-sufijo _demo]
(--ocupacion / --cuantil-col / --red / --referencia son atajos de --set ocupacion_objetivo=... / q3.cuantil_col=... /
q3.red=... / q3.referencia=...; toda la operación está en config/operacion.yaml.)
Salidas: resultados/q3_resumen<sufijo>.csv, q3_costos<sufijo>.csv, q3_detalle<sufijo>.parquet (con --set sin
--sufijo se usa _mod para no sobreescribir los finales). --pred-sufijo lee pred_<familia>_semillas_prueba<pred-sufijo>.parquet.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun_parteB as C  # noqa: E402


# ----------------------------------------------------------------------------- operación por ruta
def tabla_rutas(rutas, cfg, ocupacion):
    """Una fila por ruta: clase, sillas, ciclo, vueltas, asientos por vehículo-día."""
    clases = sorted(cfg["clases_vehiculo"].items(), key=lambda kv: kv[1])
    ac = cfg.get("asignacion_clase", {})
    por_defecto = ac.get("clase_por_defecto", "bus")
    excepciones = ac.get("por_ruta") or {}
    vel, alist, horas = cfg["velocidad_media_kmh"], cfg["alistamiento_terminal_h"], cfg["horas_operacion_dia"]
    filas = []
    for _, r in rutas.iterrows():
        rid = r["ruta_id"]
        if rid in excepciones:
            clase = excepciones[rid]
        elif ac.get("criterio") == "menor_clase_que_cubre" and pd.notna(r.get("pasajeros_por_despacho_media")):
            ok = [n for n, c in clases if c * ocupacion >= r["pasajeros_por_despacho_media"]]
            clase = ok[0] if ok else clases[-1][0]
        else:
            clase = por_defecto
        cap = cfg["clases_vehiculo"][clase]
        ciclo = 2 * r["dist_km"] / vel + 2 * alist
        vueltas = max(1, int(np.floor(horas / ciclo)))
        filas.append(dict(ruta_id=rid, clase=clase, cap=cap, dist_km=r["dist_km"], ciclo_h=ciclo,
                          vueltas=vueltas, asientos_veh_dia=cap * vueltas))
    return pd.DataFrame(filas).set_index("ruta_id")


def _ceil(x):
    return np.ceil(np.round(x, 9))


def planificar(df, rt, ocupacion, cfg, col_demanda):
    """Añade despachos, vehículos y resultados contra la demanda real (y contra d = y)."""
    o = df.copy()
    cap = o["ruta_id"].map(rt["cap"]).to_numpy()
    vu = o["ruta_id"].map(rt["vueltas"]).to_numpy()
    d = np.maximum(o[col_demanda].to_numpy(float), 0)
    y = o["y"].to_numpy(float)
    desp = _ceil(d / (cap * ocupacion))
    veh = _ceil(desp / vu)
    desp_r = _ceil(y / (cap * ocupacion))
    veh_r = _ceil(desp_r / vu)
    asientos = desp * cap
    p = cfg.get("personal", {})
    horas, jor, aus = cfg["horas_operacion_dia"], p.get("jornada_conductor_h", 8), p.get("ausentismo", 0.0)
    o["d"] = d
    o["cap"], o["despachos"], o["asientos"] = cap, desp, asientos
    o["veh_plan"], o["veh_real"], o["despachos_real"] = veh, veh_r, desp_r
    o["sin_atender"] = np.maximum(0, y - asientos)
    o["veh_sobrantes"] = np.maximum(0, veh - veh_r)
    o["veh_faltantes"] = np.maximum(0, veh_r - veh)
    o["conductores"] = _ceil(veh * horas / jor / (1 - aus))
    return o


def etiqueta_cuantil(col):
    d = "".join(ch for ch in col if ch.isdigit())
    return f"P{d}" if d else "cuantil alto"


# ----------------------------------------------------------------------------- agregación
def agregar(detalle):
    """Una fila por (alcance, grupo, modelo, semilla, demanda) con totales del periodo."""
    llaves = ["alcance", "grupo", "modelo", "semilla", "demanda"]
    g = detalle.groupby(llaves, sort=False)
    a = g.agg(n_pares=("y", "size"), demanda_real=("y", "sum"), sin_atender=("sin_atender", "sum"),
              asientos=("asientos", "sum"), despachos=("despachos", "sum"), veh_plan=("veh_plan", "sum"),
              veh_real=("veh_real", "sum"), veh_sobrantes=("veh_sobrantes", "sum"),
              veh_faltantes=("veh_faltantes", "sum"), conductores=("conductores", "sum")).reset_index()
    a["pct_sin_atender"] = 100 * a["sin_atender"] / a["demanda_real"]
    return a


METRICAS_RESUMEN = ["pct_sin_atender", "sin_atender", "veh_plan", "veh_real", "veh_sobrantes", "veh_faltantes",
                    "asientos", "despachos", "conductores"]


def resumir(agg, sel):
    filas = []
    for k, g in agg.groupby(["alcance", "grupo", "modelo", "demanda"], sort=False):
        f = dict(zip(["alcance", "grupo", "modelo", "demanda"], k))
        f["n_semillas"] = g["semilla"].nunique()
        f["n_pares_ruta_dia"] = int(g["n_pares"].iloc[0])
        for m in METRICAS_RESUMEN:
            f[m + "_media"] = g[m].mean()
            f[m + "_sd"] = g[m].std(ddof=1) if len(g) > 1 else 0.0
        f["seleccion"] = sel.get(f["modelo"], "")
        filas.append(f)
    return pd.DataFrame(filas)


def analisis_costos(agg, sel, razones, cap_dia_med, cu=1.0):
    """Costos por razón c_v/c_u para las 4 combinaciones (mejor red/ref x puntual/cuantil)."""
    a = agg[agg["modelo"].isin(sel)].copy()
    filas = []
    for alcance, ga in a.groupby("alcance", sort=False):
        costos = {}
        for r in razones:
            for (modelo, dem), g in ga.groupby(["modelo", "demanda"], sort=False):
                c = cu * g["sin_atender"].to_numpy() + cu * r * g["veh_sobrantes"].to_numpy()
                costos[(r, modelo, dem)] = (c, g["grupo"].iloc[0])
        for r in razones:
            tau = 1.0 / (1.0 + r / cap_dia_med)
            medias = {k: v[0].mean() for k, v in costos.items() if k[0] == r}
            ganador = min(medias, key=medias.get)
            for k, (c, grupo) in ((k, v) for k, v in costos.items() if k[0] == r):
                _, modelo, dem = k
                f = dict(alcance=alcance, grupo=grupo, modelo=modelo, demanda=dem, razon_cv_cu=r,
                         costo_media=c.mean(), costo_sd=c.std(ddof=1) if len(c) > 1 else 0.0,
                         tau_optimo=tau, ganador=k == ganador)
                if grupo == "red":
                    ref = [kk for kk in medias if kk[2] == dem and costos[kk][1] == "referencia"]
                    if ref:
                        dif = c - medias[ref[0]]
                        sd = f["costo_sd"]
                        f.update(dif_vs_ref_media=dif.mean(), dif_vs_ref_sd=sd,
                                 frac_semillas_red_mejor=float((dif < 0).mean()))
                        f["veredicto"] = ("red mejor (>2 sd)" if dif.mean() < -2 * sd and dif.mean() < 0
                                          else "referencia mejor (>2 sd)" if dif.mean() > 2 * sd and dif.mean() > 0
                                          else "indistinguible")
                filas.append(f)
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------- principal
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raiz", default=str(C.RAIZ))
    C.anadir_args_comunes(ap)
    ap.add_argument("--pred-sufijo", default="", dest="pred_sufijo", help="sufijo de las predicciones de las redes")
    ap.add_argument("--ocupacion", type=float, default=None)
    ap.add_argument("--cuantil-col", default=None, dest="cuantil_col")
    ap.add_argument("--red", default=None, help="forzar familia de red (mlp|rnn)")
    ap.add_argument("--referencia", default=None, help="forzar referencia")
    a = ap.parse_args(argv)
    raiz = Path(a.raiz)
    sets = list(a.set)
    for k, v in (("ocupacion_objetivo", a.ocupacion), ("q3.cuantil_col", a.cuantil_col), ("q3.red", a.red),
                 ("q3.referencia", a.referencia)):
        if v is not None:
            sets.append(f"{k}={v}")
    cfgs = C.cargar_configs("valor_pronostico", sets, None, raiz, a.config)
    cfg = cfgs["operacion"]
    suf = a.sufijo if a.sufijo is not None else ("_mod" if sets else "")
    occ = cfg["ocupacion_objetivo"]
    qcol = cfg["q3"]["cuantil_col"]
    etq_q = etiqueta_cuantil(qcol)

    refs = C.cargar_referencias(raiz)
    redes = C.cargar_redes(raiz, sufijo=a.pred_sufijo)
    rutas = C.cargar_rutas(raiz)
    if not len(refs):
        raise C.FaltaInsumo("pred_referencias.parquet no tiene filas de prueba")
    ref_mejor, maes_ref = C.mejor_referencia(refs)
    ref_mejor = cfg["q3"]["referencia"] or ref_mejor
    red_mejor, maes_red = C.mejor_red(redes)
    if cfg["q3"]["red"]:
        red_mejor = cfg["q3"]["red"]
    if not redes:
        print("AVISO: no hay pred_<familia>_semillas_prueba.parquet; Q3 solo con referencias.")
    print(f"MAE prueba referencias: { {k: round(v, 1) for k, v in maes_ref.items()} } -> mejor: {ref_mejor}")
    if redes:
        print(f"MAE medio prueba redes: { {k: round(v, 1) for k, v in maes_red.items()} } -> mejor: {red_mejor}")

    rt = tabla_rutas(rutas[rutas["ruta_id"].isin(refs["ruta_id"])], cfg, occ)
    print("\nOperación por ruta (ocupación %.2f):" % occ)
    print(rt.round(2).to_string())

    modelos = [(m, "referencia", g) for m, g in refs.groupby("modelo")] + [(f, "red", d) for f, d in redes.items()]
    primer = refs["origen"].min()
    detalle = []
    for nombre, grupo, df in modelos:
        for dem, col in (("puntual", "mu"), (etq_q, qcol if qcol in df.columns else "q90")):
            if col not in df.columns or df[col].isna().all():
                continue
            for alc, sub in (("primer_origen", df[df["origen"] == primer]), ("todos", df)):
                p = planificar(sub.dropna(subset=[col]), rt, occ, cfg, col)
                p["alcance"], p["grupo"], p["modelo"], p["demanda"] = alc, grupo, nombre, dem
                detalle.append(p)
    det = pd.concat(detalle, ignore_index=True)
    cols = ["alcance", "grupo", "modelo", "semilla", "demanda", "ruta_id", "origen", "fecha", "h", "y", "d", "cap",
            "despachos", "asientos", "despachos_real", "veh_plan", "veh_real", "sin_atender", "veh_sobrantes",
            "veh_faltantes", "conductores"]
    det = det[cols]

    sel = {ref_mejor: "mejor_referencia"}
    if red_mejor:
        sel[red_mejor] = "mejor_red"
    agg = agregar(det)
    resumen = resumir(agg, sel)
    razones = sorted(set(map(float, cfg["costos"]["rejilla_razon_cv_cu"])) |
                     {cfg["costos"]["costo_vehiculo_dia_sobrante"] / cfg["costos"]["costo_pasajero_no_atendido"]})
    cap_dia = float(rt["asientos_veh_dia"].mean())
    costos = analisis_costos(agg, sel, razones, cap_dia)

    res = raiz / "resultados"
    res.mkdir(exist_ok=True)
    resumen.to_csv(res / f"q3_resumen{suf}.csv", index=False)
    costos.to_csv(res / f"q3_costos{suf}.csv", index=False)
    det.to_parquet(res / f"q3_detalle{suf}.parquet", index=False)

    # ---------------- impresión
    def fmt(m, s, nd=1):
        return f"{m:.{nd}f}" if not s else f"{m:.{nd}f} ± {s:.{nd}f}"

    r0 = cfg["costos"]["costo_vehiculo_dia_sobrante"] / cfg["costos"]["costo_pasajero_no_atendido"]
    for alc in ("primer_origen", "todos"):
        t = resumen[(resumen["alcance"] == alc) & (resumen["seleccion"] != "")].copy()
        print(f"\n=== Q3 resumen, alcance: {alc} (ocupación {occ}) ===")
        if t.empty:
            continue
        out = pd.DataFrame({
            "modelo": t["modelo"] + " (" + t["seleccion"] + ")", "demanda": t["demanda"],
            "% sin atender": [fmt(m, s, 2) for m, s in zip(t["pct_sin_atender_media"], t["pct_sin_atender_sd"])],
            "pax sin atender": [fmt(m, s, 0) for m, s in zip(t["sin_atender_media"], t["sin_atender_sd"])],
            "veh-día plan": [fmt(m, s, 0) for m, s in zip(t["veh_plan_media"], t["veh_plan_sd"])],
            "veh-día sobrantes": [fmt(m, s, 0) for m, s in zip(t["veh_sobrantes_media"], t["veh_sobrantes_sd"])],
            "veh-día faltantes": [fmt(m, s, 0) for m, s in zip(t["veh_faltantes_media"], t["veh_faltantes_sd"])],
        })
        print(out.to_string(index=False))
        print(f"(veh-día reales requeridos: {t['veh_real_media'].iloc[0]:.0f})")
        c = costos[(costos["alcance"] == alc) & np.isclose(costos["razon_cv_cu"], r0)]
        print(f"\nCosto con c_v/c_u = {r0:g} (c_u = 1):")
        print(c[["modelo", "demanda", "costo_media", "costo_sd", "ganador"]].round(1).to_string(index=False))
        gan = costos[(costos["alcance"] == alc) & costos["ganador"]].sort_values("razon_cv_cu")
        print("Ganador por razón c_v/c_u: " + "; ".join(
            f"{r:g}: {m}/{d}" for r, m, d in zip(gan["razon_cv_cu"], gan["modelo"], gan["demanda"])))
    print(f"\nNewsvendor: asientos por vehículo-día medios = {cap_dia:.0f}; tau* = 1/(1 + r/{cap_dia:.0f}); "
          f"tau* = 0.9 equivale a c_v/c_u = {cap_dia / 9:.1f} pasajeros por vehículo-día sobrante.")
    if "veredicto" in costos:
        v = costos[(costos["alcance"] == "todos") & costos["veredicto"].notna() & np.isclose(costos["razon_cv_cu"], r0)]
        if len(v):
            print("\n¿Justifica la red su complejidad? (todos los orígenes, c_v/c_u = %g)" % r0)
            print(v[["modelo", "demanda", "dif_vs_ref_media", "dif_vs_ref_sd", "frac_semillas_red_mejor", "veredicto"]]
                  .round(2).to_string(index=False))
    print(f"\nGuardado: {res / f'q3_resumen{suf}.csv'}, {res / f'q3_costos{suf}.csv'}, {res / f'q3_detalle{suf}.parquet'}")
    return resumen, costos


if __name__ == "__main__":
    try:
        main()
    except C.FaltaInsumo as e:
        sys.exit(f"ERROR: {e}")
