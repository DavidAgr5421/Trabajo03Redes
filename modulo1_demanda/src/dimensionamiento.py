"""Dimensionamiento de flota y conductores a partir de un pronóstico de demanda (Módulo 1).

API importable:
    cargar_operacion(ruta=None) -> dict
    dimensionar(pron, rutas, cfg, ocupacion=None, columna='mu', factor_demanda=1.0, capacidad=None,
                horas_operacion=None, jornada_h=None, ausentismo=None, velocidad_kmh=None) -> DataFrame
    sensibilidad(pron, rutas, cfg, ...) -> DataFrame

Fórmulas (por ruta r y fecha t; las clases, ciclos y vueltas reutilizan valor_pronostico.tabla_rutas):
    D        = max(0, demanda_t * factor_demanda)                      demanda usada [pasajeros/día]
    cap      = sillas de la clase de vehículo asignada a la ruta (o `capacidad` si se fuerza)
    occ      = ocupación objetivo (fracción de sillas que se planea ocupar por despacho)
    despachos = ceil( D / (cap * occ) )                                 salidas del día en la ruta
    ciclo    = 2 * dist_km / velocidad_kmh + 2 * alistamiento_terminal_h   [h] (ida y regreso + alistamiento en
               ambos extremos)
    vueltas  = max(1, floor(horas_operacion / ciclo))                   vueltas (ida+regreso) por vehículo y día
    corredor c = {A→B, B→A}: una vuelta (ida + regreso) cubre un despacho en cada sentido, así que
    vehiculos_c = ceil( max(despachos_AB, despachos_BA) / vueltas )     (si falta un sentido, regreso en vacío)
    horas_vehiculo = vueltas_usadas * ciclo                             horas efectivas de trabajo del vehículo
    turnos_por_vehiculo = ceil( horas_vehiculo / jornada_diaria_h )     conductores que cubren un vehículo en el día
    factor_descanso     = 7 / dias_laborables_semana                    cubre descansos semanales (>1)
    conductores_c = ceil( vehiculos_c * turnos_por_vehiculo * factor_descanso / (1 - ausentismo) )
    Los totales del corredor se atribuyen a cada sentido en proporción a sus despachos.
Los parámetros salen de config/operacion.yaml (clave `personal:`). acoplar_sentidos=False reproduce el cálculo por
ruta dirigida aislada (el que usa valor_pronostico.py para la Pregunta 3).

CLI: python src/dimensionamiento.py [--raiz DIR] [--red rnn|mlp] [--ocupacion 0.85] [--config ...] [--set clave=valor ...]
  [--sufijo _x] [--pred-sufijo _demo] [--figuras-dir DIR]   (parámetros en config/operacion.yaml y figuras.yaml)
  Usa el pronóstico de la mejor red (media entre semillas de mu y q90) del último origen de prueba (30 días) y genera
  figuras/flota_conductores_30d.png, figuras/sensibilidad_flota.png, resultados/flota_30d.csv,
  resultados/sensibilidad_flota.csv y resultados/temporada_alta.csv (Pregunta 4).
"""
import argparse
import copy
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calendario as CAL  # noqa: E402
import comun_parteB as C  # noqa: E402
import valor_pronostico as VP  # noqa: E402

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "font.size": 10, "axes.titleweight": "bold",
                     "figure.dpi": 100, "savefig.dpi": 150})
AZUL, ROJO, GRIS = "#1f77b4", "#d62728", "#6b6b6b"
FACTORES = [0.8, 0.9, 1.0, 1.1, 1.2]       # valores por defecto; main usa operacion.yaml -> sensibilidad
VARIACIONES = [-0.2, -0.1, 0.1, 0.2]
PARAMETROS = ["factor_demanda", "ocupacion", "capacidad", "horas_operacion", "velocidad_kmh"]


def cargar_operacion(ruta=None) -> dict:
    """Lee config/operacion.yaml (o la ruta indicada) y devuelve el diccionario de configuración."""
    return C.leer_yaml(ruta or C.RAIZ / "config" / "operacion.yaml")


def _ceil(x):
    return np.ceil(np.round(x, 9))


def dimensionar(pron, rutas, cfg, ocupacion=None, columna="mu", factor_demanda=1.0, capacidad=None,
                horas_operacion=None, jornada_h=None, ausentismo=None, velocidad_kmh=None, acoplar_sentidos=True):
    """Flota y conductores por ruta y fecha (fórmulas en el docstring del módulo).

    acoplar_sentidos: si True (por defecto), A→B y B→A forman un corredor; los vehículos del corredor son
    ceil(max(despachos_AB, despachos_BA) / vueltas) y se atribuyen a cada sentido en proporción a sus despachos
    (por eso `vehiculos` y `conductores` por ruta pueden ser fraccionarios; sus sumas por día son enteras).

    pron: DataFrame con ruta_id, fecha y la columna de demanda `columna` (mu o q90; una fila por ruta y fecha).
    capacidad: None (sillas de la clase asignada), número (sillas para todas las rutas) o dict {ruta_id: sillas}.
    Devuelve: ruta_id, fecha, demanda, clase, capacidad, ocupacion, despachos, ciclo_h, vueltas, vehiculos,
    turnos_por_vehiculo, conductores.
    """
    if pron.duplicated(["ruta_id", "fecha"]).any():
        raise ValueError("pron debe tener una sola fila por (ruta_id, fecha); agregue por origen/semilla antes")
    c2 = copy.deepcopy(cfg)
    if horas_operacion is not None:
        c2["horas_operacion_dia"] = float(horas_operacion)
    if velocidad_kmh is not None:
        c2["velocidad_media_kmh"] = float(velocidad_kmh)
    occ = float(ocupacion if ocupacion is not None else c2["ocupacion_objetivo"])
    horas = float(c2["horas_operacion_dia"])
    p = c2.get("personal", {}) or {}
    jor = float(jornada_h if jornada_h is not None else p.get("jornada_diaria_h", p.get("jornada_conductor_h", 8)))
    aus = float(ausentismo if ausentismo is not None else p.get("ausentismo", 0.0))
    dias_lab = float(p.get("dias_laborables_semana", 6))
    if not (0 < occ <= 1.0) or horas <= 0 or jor <= 0 or not (0 <= aus < 1) or not (0 < dias_lab <= 7):
        raise ValueError("parámetros fuera de rango (ocupación en (0,1], horas>0, jornada>0, ausentismo en [0,1))")
    rt = VP.tabla_rutas(rutas[rutas["ruta_id"].isin(pron["ruta_id"].unique())], c2, occ)
    if capacidad is not None:
        cap_ruta = pd.Series(capacidad) if isinstance(capacidad, dict) else pd.Series(float(capacidad), index=rt.index)
        rt["cap"] = cap_ruta.reindex(rt.index).fillna(rt["cap"]).astype(float)
    descanso = 7.0 / dias_lab
    o = pron[["ruta_id", "fecha", columna]].copy()
    o["demanda"] = np.maximum(o[columna].to_numpy(float) * factor_demanda, 0)
    o["clase"] = o["ruta_id"].map(rt["clase"])
    o["capacidad"] = o["ruta_id"].map(rt["cap"]).astype(float)
    o["ocupacion"] = occ
    o["despachos"] = _ceil(o["demanda"] / (o["capacidad"] * occ))
    o["ciclo_h"] = o["ruta_id"].map(rt["ciclo_h"])
    o["vueltas"] = np.maximum(1, np.floor(np.round(horas / o["ciclo_h"], 9))).astype(int)
    if not acoplar_sentidos:
        o["corredor"] = o["ruta_id"]
    else:
        o["corredor"] = o["ruta_id"].map(lambda r: "-".join(sorted(str(r).split("-"))))
    # Una vuelta (ida + regreso) cubre un despacho en cada sentido: la flota del corredor la fija el sentido más
    # cargado. Si solo un sentido está en el pronóstico, el regreso se hace vacío y el resultado coincide con
    # dimensionar la ruta sola.
    g = o.groupby(["corredor", "fecha"])
    o["despachos_max_corredor"] = g["despachos"].transform("max")
    o["vueltas_corredor"] = g["vueltas"].transform("min")
    o["vehiculos_corredor"] = _ceil(o["despachos_max_corredor"] / o["vueltas_corredor"]).astype(int)
    # Horas efectivas de trabajo por vehículo (no las horas de operación de la terminal):
    vueltas_usadas = np.minimum(o["vueltas_corredor"], _ceil(o["despachos_max_corredor"]
                                                             / np.maximum(o["vehiculos_corredor"], 1)))
    horas_veh = np.maximum(vueltas_usadas, 1) * o["ciclo_h"]
    o["turnos_por_vehiculo"] = _ceil(horas_veh / jor).astype(int)
    o["conductores_corredor"] = _ceil(o["vehiculos_corredor"] * o["turnos_por_vehiculo"] * descanso
                                      / (1 - aus)).astype(int)
    # Atribución a cada sentido en proporción a sus despachos (suma exacta = total del corredor).
    peso = o["despachos"] / g["despachos"].transform("sum").replace(0, np.nan)
    peso = peso.fillna(1.0 / g["despachos"].transform("size"))
    o["vehiculos"] = o["vehiculos_corredor"] * peso
    o["conductores"] = o["conductores_corredor"] * peso
    return o.drop(columns=[columna]).reset_index(drop=True)


def _resumen_flota(d):
    por_dia = d.groupby("fecha")[["vehiculos", "conductores"]].sum().round().astype(int)
    return dict(flota_total_vehdia=int(por_dia["vehiculos"].sum()), pico_vehiculos=int(por_dia["vehiculos"].max()),
                pico_conductores=int(por_dia["conductores"].max()),
                conductores_dia_total=int(por_dia["conductores"].sum()))


def sensibilidad(pron, rutas, cfg, ocupacion=None, columna="mu", factores=FACTORES, variaciones=VARIACIONES, **kw):
    """Flota total (suma de vehículos-día) y pico (máx. de vehículos simultáneos por día) bajo:
      * factor_demanda en `factores` (0,8 a 1,2), y
      * variaciones relativas `variaciones` (±10 %, ±20 %) de ocupación, capacidad, horas de operación y velocidad
        (un parámetro a la vez; la ocupación se acota a 1,0).
    Elasticidad = (Δ% pico_vehiculos) / (Δ% parámetro efectivamente aplicado), frente al caso base; |elasticidad|
    mayor = parámetro más influyente. **kw se pasa a dimensionar (p. ej. jornada_h, ausentismo).
    Devuelve: parametro, variacion, valor, flota_total_vehdia, pico_vehiculos, pico_conductores,
    conductores_dia_total, elasticidad_pico, elasticidad_flota_total."""
    occ0 = float(ocupacion if ocupacion is not None else cfg["ocupacion_objetivo"])
    horas0, vel0 = float(cfg["horas_operacion_dia"]), float(cfg["velocidad_media_kmh"])
    base_rt = VP.tabla_rutas(rutas[rutas["ruta_id"].isin(pron["ruta_id"].unique())], cfg, occ0)
    cap0 = base_rt["cap"].astype(float)

    def correr(**ov):
        a = dict(ocupacion=occ0, columna=columna, **kw)
        a.update(ov)
        return _resumen_flota(dimensionar(pron, rutas, cfg, **a))

    base = correr()
    filas = [dict(parametro="base", variacion=0.0, valor=np.nan, **base, elasticidad_pico=np.nan,
                  elasticidad_flota_total=np.nan)]

    def fila(par, var, valor, ref, ov):
        r = correr(**ov)
        dv = valor / ref - 1
        el = lambda k: ((r[k] / base[k] - 1) / dv) if abs(dv) > 1e-12 else np.nan  # noqa: E731
        filas.append(dict(parametro=par, variacion=var, valor=valor, **r,
                          elasticidad_pico=el("pico_vehiculos"), elasticidad_flota_total=el("flota_total_vehdia")))

    for f in factores:
        if f != 1.0:
            fila("factor_demanda", f - 1.0, f, 1.0, dict(factor_demanda=f))
    for v in variaciones:
        fila("ocupacion", v, min(1.0, occ0 * (1 + v)), occ0, dict(ocupacion=min(1.0, occ0 * (1 + v))))
        fila("capacidad", v, float(cap0.mean() * (1 + v)), float(cap0.mean()),
             dict(capacidad=(cap0 * (1 + v)).to_dict()))
        fila("horas_operacion", v, horas0 * (1 + v), horas0, dict(horas_operacion=horas0 * (1 + v)))
        fila("velocidad_kmh", v, vel0 * (1 + v), vel0, dict(velocidad_kmh=vel0 * (1 + v)))
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------- insumos de la CLI
def pronostico_red(raiz, familia=None, sufijo=""):
    """Pronóstico (media entre semillas de mu y q90) del último origen de prueba, solo rutas de evaluación.
    No filtra por y (los días recientes pueden no tener dato real pero sí pronóstico)."""
    redes = C.cargar_redes(raiz, sufijo=sufijo)
    mejor, maes = C.mejor_red(redes)
    fam = familia or mejor
    df = pd.read_parquet(C.exigir(Path(raiz) / "resultados" / f"pred_{fam}_semillas_prueba{sufijo}.parquet"))
    df["origen"], df["fecha"] = pd.to_datetime(df["origen"]), pd.to_datetime(df["fecha"])
    rutas = C.cargar_rutas(raiz)
    df = df[df["ruta_id"].isin(rutas.loc[rutas["evaluar"].astype(bool), "ruta_id"])]
    origen = df["origen"].max()
    u = df[df["origen"] == origen]
    pron = u.groupby(["ruta_id", "fecha"], as_index=False)[["mu", "q90"]].mean()
    return pron, fam, origen, maes, int(u["semilla"].nunique())


def _fest(fechas):
    c = CAL.calendario(pd.DatetimeIndex(fechas))
    return c


def figura_flota(det, fam, origen, raiz, dir_fig=None, suf='', top_n=5):
    fechas = sorted(det["fecha"].unique())
    cal = _fest(fechas)
    fig, axs = plt.subplots(2, 2, figsize=(15, 9))
    tot = det.groupby(["demanda_tipo", "fecha"])[["vehiculos", "conductores"]].sum().reset_index()
    est = {"puntual": (AZUL, "puntual (mu)"), "P90": (ROJO, "P90 (q90)")}
    for ax, var, tit in ((axs[0, 0], "vehiculos", "Vehículos requeridos por día (todas las rutas)"),
                         (axs[0, 1], "conductores", "Conductores requeridos por día (todas las rutas)")):
        for k, (c, et) in est.items():
            x = tot[tot["demanda_tipo"] == k]
            ax.plot(x["fecha"], x[var], color=c, lw=1.8, marker="o", ms=3, label=et)
        for f in cal.index[(cal["festivo"] == 1) | (cal["puente"] == 1)]:
            ax.axvspan(f - pd.Timedelta(hours=12), f + pd.Timedelta(hours=12), color="#c28a00", alpha=0.18, lw=0)
        ax.set_title(tit)
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%m"))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
        ax.tick_params(axis="x", labelsize=8)
    axs[0, 0].legend(loc="lower right", frameon=False)
    axs[0, 0].text(0.01, 0.02, "franja dorada: festivo o puente", transform=axs[0, 0].transAxes, fontsize=8,
                   color="#8a6100")
    # por ruta (puntual): top 5 rutas por vehículos medios
    p = det[det["demanda_tipo"] == "puntual"]
    top = p.groupby("ruta_id")["vehiculos"].mean().sort_values(ascending=False).index[:top_n]
    ax = axs[1, 0]
    for i, r in enumerate(top):
        x = p[p["ruta_id"] == r]
        ax.plot(x["fecha"], x["vehiculos"], lw=1.4, label=r)
    ax.set_title(f"Vehículos por día en las {top_n} rutas con más flota (puntual)")
    ax.legend(fontsize=8, ncol=2, frameon=False, loc="upper left")
    ax.set_ylim(bottom=0, top=ax.get_ylim()[1] * 1.25)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%m"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    ax.tick_params(axis="x", labelsize=8)
    # barras: pico por ruta puntual vs P90
    ax = axs[1, 1]
    pk = det.groupby(["demanda_tipo", "ruta_id"])["vehiculos"].max().unstack(0)
    pk = pk.sort_values("puntual")
    y = np.arange(len(pk))
    ax.barh(y - 0.2, pk["puntual"], height=0.4, color=AZUL, label="puntual (mu)")
    ax.barh(y + 0.2, pk["P90"], height=0.4, color=ROJO, label="P90 (q90)")
    ax.set_yticks(y)
    ax.set_yticklabels(pk.index, fontsize=8)
    ax.set_xlabel("vehículos del día pico (30 días)")
    ax.set_title("Vehículos en el día pico por ruta")
    ax.legend(frameon=False, loc="lower right")
    s0, s1 = fechas[0], fechas[-1]
    fig.suptitle(f"Flota y conductores a 30 días — mejor red ({fam.upper()}, media entre semillas), origen "
                 f"{origen:%Y-%m-%d}, horizonte {s0:%d-%m-%Y} a {s1:%d-%m-%Y}", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    d = Path(dir_fig or Path(raiz) / "figuras")
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"flota_conductores_30d{suf}.png", dpi=plt.rcParams["savefig.dpi"], bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  figura: {d / f'flota_conductores_30d{suf}.png'}")


def figura_sensibilidad(sens, raiz, dir_fig=None, suf=''):
    s = sens[sens["demanda"] == "puntual"]
    base = s[s["parametro"] == "base"].iloc[0]
    nombres = {"factor_demanda": "factor de demanda", "ocupacion": "ocupación objetivo",
               "capacidad": "capacidad (sillas)", "horas_operacion": "horas de operación/día",
               "velocidad_kmh": "velocidad media"}
    fig, axs = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axs[0]
    ords = []
    for par in PARAMETROS:
        for v in (0.2, 0.1):
            lo = s[(s["parametro"] == par) & np.isclose(s["variacion"], -v)]
            hi = s[(s["parametro"] == par) & np.isclose(s["variacion"], v)]
            ords.append((par, v, lo["pico_vehiculos"].iloc[0] / base["pico_vehiculos"] - 1,
                         hi["pico_vehiculos"].iloc[0] / base["pico_vehiculos"] - 1))
    orden = sorted(PARAMETROS, key=lambda p: -max(abs(o[2]) + abs(o[3]) for o in ords if o[0] == p and o[1] == 0.2))
    for i, par in enumerate(orden[::-1]):
        for v, h, al in ((0.2, 0.7, 0.45), (0.1, 0.4, 1.0)):
            o = next(o for o in ords if o[0] == par and o[1] == v)
            ax.barh(i, 100 * o[2], height=h, color=AZUL, alpha=al)
            ax.barh(i, 100 * o[3], height=h, color=ROJO, alpha=al)
    ax.set_yticks(range(len(orden)))
    ax.set_yticklabels([nombres[p] for p in orden[::-1]])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel(f"cambio % del pico de vehículos (base = {int(base['pico_vehiculos'])})")
    ax.set_title("Tornado: pico de flota ante −/+ 10 % (oscuro) y −/+ 20 % (claro)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=AZUL), plt.Rectangle((0, 0), 1, 1, color=ROJO)],
              labels=["parámetro −", "parámetro +"], frameon=False, loc="lower right", fontsize=8.5)
    # líneas: factor de demanda, puntual y P90
    ax = axs[1]
    for k, c, et in (("puntual", AZUL, "puntual (mu)"), ("P90", ROJO, "P90 (q90)")):
        x = sens[(sens["demanda"] == k) & (sens["parametro"].isin(["base", "factor_demanda"]))].copy()
        x["factor"] = np.where(x["parametro"] == "base", 1.0, x["valor"])
        x = x.sort_values("factor")
        ax.plot(x["factor"], x["pico_vehiculos"], color=c, marker="o", label=f"pico, {et}")
        ax.plot(x["factor"], x["flota_total_vehdia"] / 30, color=c, marker="s", ls="--", alpha=0.7,
                label=f"media diaria, {et}")
    ax.set_xlabel("factor de demanda")
    ax.set_ylabel("vehículos")
    ax.set_title("Flota frente al factor de demanda")
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    d = Path(dir_fig or Path(raiz) / "figuras")
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"sensibilidad_flota{suf}.png", dpi=plt.rcParams["savefig.dpi"], bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  figura: {d / f'sensibilidad_flota{suf}.png'}")


def temporada_alta(pron, rutas, cfg, ocupacion):
    """Pregunta 4: adicionales de ventanas de temporada alta frente a una ventana normal previa de igual longitud."""
    fmin, fmax = pron["fecha"].min(), pron["fecha"].max()
    ventanas = [(v["nombre"], v["inicio"], v["fin"], v["referencia_inicio"]) for v in cfg["temporada_alta"]]
    filas = []
    for tipo, col in (("puntual", "mu"), ("P90", "q90")):
        d = dimensionar(pron, rutas, cfg, ocupacion=ocupacion, columna=col, factor_demanda=cfg.get("factor_demanda", 1.0),
                        acoplar_sentidos=cfg.get("acoplar_sentidos", True))
        dia = d.groupby("fecha")[["vehiculos", "conductores", "demanda"]].sum()
        for nombre, a, b, ra in ventanas:
            a, b, ra = pd.Timestamp(a), pd.Timestamp(b), pd.Timestamp(ra)
            n = (b - a).days + 1
            if a < fmin or b > fmax or ra < fmin:
                continue
            t = dia.loc[a:b]
            r = dia.loc[ra:ra + pd.Timedelta(days=n - 1)]
            filas.append(dict(
                ventana=nombre, demanda_tipo=tipo, dias=n, demanda_temporada=t["demanda"].sum(),
                demanda_normal=r["demanda"].sum(), var_demanda_pct=100 * (t["demanda"].sum() / r["demanda"].sum() - 1),
                veh_pico_temporada=int(t["vehiculos"].max()), veh_pico_normal=int(r["vehiculos"].max()),
                veh_adicionales_pico=int(t["vehiculos"].max() - r["vehiculos"].max()),
                vehdia_temporada=int(t["vehiculos"].sum()), vehdia_normal=int(r["vehiculos"].sum()),
                vehdia_adicionales=int(t["vehiculos"].sum() - r["vehiculos"].sum()),
                cond_pico_temporada=int(t["conductores"].max()), cond_pico_normal=int(r["conductores"].max()),
                cond_adicionales_pico=int(t["conductores"].max() - r["conductores"].max()),
                conddia_adicionales=int(t["conductores"].sum() - r["conductores"].sum())))
    return pd.DataFrame(filas)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raiz", default=str(C.RAIZ))
    C.anadir_args_comunes(ap)
    ap.add_argument("--pred-sufijo", default="", dest="pred_sufijo", help="sufijo de las predicciones de las redes")
    ap.add_argument("--figuras-dir", default=None, dest="figuras_dir", help="carpeta de las figuras (defecto: figuras/)")
    ap.add_argument("--ocupacion", type=float, default=None)
    ap.add_argument("--red", default=None, help="forzar familia (mlp|rnn)")
    a = ap.parse_args(argv)
    raiz = Path(a.raiz)
    t0 = time.time()
    sets = list(a.set) + ([f"ocupacion_objetivo={a.ocupacion}"] if a.ocupacion is not None else [])         + ([f"q3.red={a.red}"] if a.red else [])
    cfgs = C.cargar_configs("dimensionamiento", sets, None, raiz, a.config)
    cfg, fig_cfg = cfgs["operacion"], cfgs["figuras"]
    suf = a.sufijo if a.sufijo is not None else ("_mod" if sets else "")
    plt.rcParams["savefig.dpi"] = fig_cfg["dpi"]
    occ = cfg["ocupacion_objetivo"]
    fd, acopl = cfg["factor_demanda"], cfg["acoplar_sentidos"]
    sens_cfg = cfg["sensibilidad"]
    rutas = C.cargar_rutas(raiz)
    pron, fam, origen, maes, nsem = pronostico_red(raiz, cfg["q3"]["red"], a.pred_sufijo)
    print(f"Mejor red por MAE: { {k: round(v, 1) for k, v in maes.items()} } -> {fam} ({nsem} semillas promediadas)")
    print(f"Origen {origen:%Y-%m-%d}; horizonte {pron['fecha'].min():%Y-%m-%d} a {pron['fecha'].max():%Y-%m-%d}; "
          f"{pron['ruta_id'].nunique()} rutas")

    dets = []
    for tipo, col in (("puntual", "mu"), ("P90", "q90")):
        d = dimensionar(pron, rutas, cfg, ocupacion=occ, columna=col, factor_demanda=fd, acoplar_sentidos=acopl)
        d.insert(2, "demanda_tipo", tipo)
        dets.append(d)
    det = pd.concat(dets, ignore_index=True)
    (raiz / "resultados").mkdir(exist_ok=True)
    det.to_csv(raiz / "resultados" / f"flota_30d{suf}.csv", index=False)
    print("\nOperación por ruta:")
    print(det[det["demanda_tipo"] == "puntual"].groupby("ruta_id")[["clase", "capacidad", "ciclo_h", "vueltas"]]
          .first().round(2).to_string())
    for tipo in ("puntual", "P90"):
        d = det[det["demanda_tipo"] == tipo]
        r = _resumen_flota(d)
        print(f"{tipo:8s}: vehículos-día {r['flota_total_vehdia']}, pico {r['pico_vehiculos']} vehículos, "
              f"pico {r['pico_conductores']} conductores, conductores-día {r['conductores_dia_total']}")
    figura_flota(det, fam, origen, raiz, a.figuras_dir, suf, fig_cfg["top_rutas_flota"])

    sens = []
    for tipo, col in (("puntual", "mu"), ("P90", "q90")):
        s = sensibilidad(pron, rutas, cfg, ocupacion=occ, columna=col, factores=sens_cfg["factores_demanda"],
                         variaciones=sens_cfg["variaciones"], acoplar_sentidos=acopl)
        s.insert(0, "demanda", tipo)
        sens.append(s)
    sens = pd.concat(sens, ignore_index=True)
    sens.to_csv(raiz / "resultados" / f"sensibilidad_flota{suf}.csv", index=False)
    s = sens[(sens["demanda"] == "puntual") & (sens["parametro"] != "base")]
    el = s.groupby("parametro")[["elasticidad_pico", "elasticidad_flota_total"]].apply(lambda g: g.abs().mean())
    print("\nElasticidad media |Δ% pico / Δ% parámetro| (puntual):")
    print(el.sort_values("elasticidad_pico", ascending=False).round(2).to_string())
    print(f"Parámetro más influyente: {el['elasticidad_pico'].idxmax()}")
    figura_sensibilidad(sens, raiz, a.figuras_dir, suf)

    ta = temporada_alta(pron, rutas, cfg, occ)
    ta.to_csv(raiz / "resultados" / f"temporada_alta{suf}.csv", index=False)
    print("\n=== Pregunta 4: temporada alta frente a ventana normal previa ===")
    if ta.empty:
        print("El horizonte del último origen no cubre las ventanas definidas.")
    else:
        pd.set_option("display.width", 250)
        print(ta[["ventana", "demanda_tipo", "var_demanda_pct", "veh_pico_normal", "veh_pico_temporada",
                  "veh_adicionales_pico", "vehdia_adicionales", "cond_pico_normal", "cond_pico_temporada",
                  "cond_adicionales_pico", "conddia_adicionales"]].round(1).to_string(index=False))
    print(f"\nGuardado en {raiz / 'resultados'} y {raiz / 'figuras'}. Tiempo: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    try:
        main()
    except C.FaltaInsumo as e:
        sys.exit(f"ERROR: {e}")
