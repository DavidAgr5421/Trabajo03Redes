"""Análisis descriptivo de la demanda (Módulo 1, Parte A): series, descomposición STL y contraste de hipótesis.

Uso: python src/descriptivo.py [--raiz DIR] [--set clave=valor ...] [--sufijo _x] [--figuras-dir DIR]
(umbrales, STL y periodos de las hipótesis en config/descriptivo.yaml; dpi en figuras.yaml)

Salidas:
  figuras/series_demanda.png              series diarias de las 10 rutas de evaluación (huecos = días no confiables)
  figuras/descomposicion_<ruta>.png       STL (periodo 7) de la ruta de mayor demanda + perfil mensual
  resultados/hipotesis_demanda.csv        contraste de hipótesis H1..H6 por ruta (y fila agregada 'TODAS')

Reglas de datos:
  * Un día es confiable si no es `dia_incompleto`, no es `corte_ruta` y tiene `pasajeros` observado.
    Los días no confiables NUNCA entran a los contrastes (ni como grupo de prueba ni como referencia).
  * Efecto % = demanda observada en el periodo de prueba frente a días ORDINARIOS del mismo día de la semana
    (sin festivo, puente, Semana Santa ni vacaciones escolares), por ruta:
        efecto = sum(y_d) / sum(media_ordinaria(ruta, dow(d))) - 1
    La prueba (Mann–Whitney bilateral) compara y_d / media_ordinaria(ruta, dow) del grupo frente al de los días
    ordinarios, de modo que el día de la semana queda controlado.
  * Un periodo es 'no evaluable' si tiene < 3 días confiables o cobertura < 50 % de sus días.
  * Veredicto: confirmada (p < 0,05 y |efecto| >= 5 %), parcial (p < 0,05 con |efecto| < 5 %, o 0,05 <= p < 0,10
    con |efecto| >= 5 %), no confirmada (resto). H1 usa Kruskal–Wallis y amplitud de 10 %. H6 exige pendiente positiva.
  * Con 10 rutas y 7 contrastes no se corrige por pruebas múltiples; la fila 'TODAS' agrupa las 10 rutas (razones
    normalizadas por ruta) y es la lectura más robusta.
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from statsmodels.tsa.seasonal import STL  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calendario as CAL  # noqa: E402
import comun_parteB as C  # noqa: E402

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "font.size": 10, "axes.titleweight": "bold",
                     "figure.dpi": 100, "savefig.dpi": 150})
DIAS = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]
MESES = {1: "ene", 2: "feb", 3: "mar", 4: "abr", 5: "may", 6: "jun", 7: "jul", 8: "ago", 9: "sep", 10: "oct",
         11: "nov", 12: "dic"}
GRIS, AZUL, ROJO, NARANJA = "#9a9a9a", "#1f77b4", "#d62728", "#c28a00"
CFG = C.leer_yaml(C.RAIZ / "config" / "descriptivo.yaml")  # main() la reemplaza (con --set)
DIR_FIG, SUF = None, ""


def fmt_mes(x, _=None):
    d = mdates.num2date(x)
    return f"{MESES[d.month]}-{str(d.year)[2:]}"


def guardar(fig, raiz, nombre):
    d = Path(DIR_FIG or Path(raiz) / "figuras")
    d.mkdir(parents=True, exist_ok=True)
    p = d / C.sufijar(nombre, SUF)
    fig.savefig(p, dpi=plt.rcParams["savefig.dpi"], bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  figura: {p}")


def preparar(raiz):
    """Series de las rutas de evaluación con calendario y bandera de día confiable."""
    s, r = C.cargar_series(raiz), C.cargar_rutas(raiz)
    ev = r[r["evaluar"].astype(bool)].copy()
    s = s[s["ruta_id"].isin(ev["ruta_id"])].copy()
    s["confiable"] = ~s["dia_incompleto"] & ~s["corte_ruta"] & s["pasajeros"].notna()
    cal = CAL.calendario(pd.DatetimeIndex(sorted(s["fecha"].unique())))
    s = s.merge(cal.reset_index(), on="fecha", how="left")
    s["dow"] = s["fecha"].dt.day_of_week
    return s, ev


def nombre_ruta(ev, rid):
    f = ev[ev["ruta_id"] == rid].iloc[0]
    return f"{f['nombre_origen']} → {f['nombre_destino']}".title().replace("�", "")


# ----------------------------------------------------------------------------- figura 1: series
def figura_series(s, ev, raiz):
    orden = ev.sort_values("pasajeros_media_dia", ascending=False)["ruta_id"].tolist()
    nf = max(1, -(-len(orden) // 2))
    fig, axs = plt.subplots(nf, 2, figsize=(14, 2.6 * nf), sharex=True, squeeze=False)
    for ax in axs.ravel()[len(orden):]:
        ax.axis("off")
    for ax, rid in zip(axs.ravel(), orden):
        d = s[s["ruta_id"] == rid].sort_values("fecha")
        y = d["pasajeros"].where(d["confiable"])
        ax.plot(d["fecha"], y, color=AZUL, lw=0.9)
        malo = ~d["confiable"].to_numpy()
        # sombrear tramos no confiables
        ini = None
        fechas = d["fecha"].to_numpy()
        for i, m in enumerate(malo):
            if m and ini is None:
                ini = fechas[i]
            if (not m or i == len(malo) - 1) and ini is not None:
                fin = fechas[i] if m else fechas[i - 1]
                ax.axvspan(ini, fin + np.timedelta64(1, "D"), color=GRIS, alpha=0.35, lw=0)
                ini = None
        ax.set_title(f"{nombre_ruta(ev, rid)} ({rid})", fontsize=9.5)
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(fmt_mes))
        ax.tick_params(axis="x", labelsize=8)
    for ax in axs[:, 0]:
        ax.set_ylabel("pasajeros/día")
    handles = [plt.Line2D([], [], color=AZUL, lw=1.2, label="pasajeros diarios (día confiable)"),
               plt.Rectangle((0, 0), 1, 1, color=GRIS, alpha=0.35,
                             label="día no confiable (hueco de reporte, carga parcial o corte de ruta): sin dato")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle(f"Demanda diaria de las {len(orden)} rutas de evaluación (abr-2025 a abr-2026)", fontsize=13,
                 fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    guardar(fig, raiz, "series_demanda.png")


# ----------------------------------------------------------------------------- figura 2: STL
def figura_stl(s, ev, raiz):
    rid = ev.sort_values("pasajeros_media_dia", ascending=False)["ruta_id"].iloc[0]
    d = s[s["ruta_id"] == rid].sort_values("fecha").set_index("fecha")
    conf = d["confiable"]
    # recorta la cola: termina en el último tramo confiable de >= 7 días consecutivos (no se extrapola)
    tramo = (conf != conf.shift()).cumsum()
    largos = conf.groupby(tramo).agg(["first", "size"])
    fin_tramos = conf.index.to_series().groupby(tramo).max()
    ultimo = fin_tramos[largos["first"] & (largos["size"] >= CFG["min_tramo_stl"])].max()
    d = d.loc[:ultimo]
    y = d["pasajeros"].where(d["confiable"])
    n_interp = int(y.isna().sum())
    yi = y.interpolate(method="time", limit_area="inside")
    res = STL(yi, period=int(CFG["stl"]["periodo"]), robust=bool(CFG["stl"]["robusto"])).fit()
    tend, est, resid = res.trend, res.seasonal, res.resid

    fig = plt.figure(figsize=(15, 9.5))
    gs = fig.add_gridspec(4, 2, width_ratios=[2.1, 1], hspace=0.35, wspace=0.18)
    axs = [fig.add_subplot(gs[i, 0]) for i in range(4)]
    axs[0].plot(yi.index, yi, color=GRIS, lw=0.7, label="interpolada (solo para STL)")
    axs[0].plot(y.index, y, color=AZUL, lw=0.9, label="observada (día confiable)")
    axs[0].set_ylabel("pasajeros/día")
    axs[0].legend(loc="lower left", fontsize=8, ncol=2, frameon=False)
    axs[1].plot(tend.index, tend, color=ROJO, lw=1.6)
    axs[1].set_ylabel("tendencia")
    axs[2].plot(est.index[:CFG["dias_estacional_figura"]], est.iloc[:CFG["dias_estacional_figura"]], color=NARANJA, lw=1.1)
    axs[2].set_ylabel("estacional\nsemanal")
    axs[3].plot(resid.index, resid, color="#555", lw=0.7)
    axs[3].axhline(0, color="k", lw=0.6)
    axs[3].set_ylabel("residuo")
    for ax in axs[:2] + axs[3:]:
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(plt.FuncFormatter(fmt_mes))
        ax.tick_params(axis="x", labelsize=8)
    axs[2].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0, interval=2))
    axs[2].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{mdates.num2date(x).day}-{MESES[mdates.num2date(x).month]}"))
    axs[2].tick_params(axis="x", labelsize=8)
    axs[2].set_title("Componente estacional semanal (se muestran las primeras 10 semanas; el patrón se repite)",
                     fontsize=9, fontweight="normal")
    axs[0].set_title(f"Descomposición STL (periodo = {CFG['stl']['periodo']}{', robusta' if CFG['stl']['robusto'] else ''}) — {nombre_ruta(ev, rid)} ({rid})")
    axs[1].set_title("Tendencia de largo plazo", fontsize=9, fontweight="normal")
    axs[3].set_title("Residuo", fontsize=9, fontweight="normal")

    # perfil mensual
    ax = fig.add_subplot(gs[:3, 1])
    dd = d[d["confiable"]].copy()
    dd["mes"] = dd.index.to_period("M")
    g = dd.groupby("mes")["pasajeros"].agg(["mean", "count"])
    g = g[g["count"] >= CFG["min_dias_mes_perfil"]]
    rel = 100 * (g["mean"] / dd["pasajeros"].mean() - 1)
    etiquetas = [f"{MESES[m.month]}-{str(m.year)[2:]}" for m in g.index]
    ax.bar(range(len(g)), rel.values, color=[AZUL if v >= 0 else ROJO for v in rel.values], alpha=0.85)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xticks(range(len(g)))
    ax.set_xticklabels(etiquetas, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("% frente a la media del periodo")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.12 * (hi - lo), hi)
    ax.set_title("Perfil mensual (media del mes / media de\nlos días confiables, %)", fontsize=10)
    for i, (v, c) in enumerate(zip(rel.values, g["count"].values)):
        ax.text(i, v + (1.2 if v >= 0 else -1.2), f"{v:+.0f}", ha="center", va="bottom" if v >= 0 else "top",
                fontsize=7.5)
        ax.text(i, ax.get_ylim()[0], f"n={c}", ha="center", va="bottom", fontsize=6.5, color="#555", rotation=90)
    ax.grid(False, axis="x")
    nota = fig.add_subplot(gs[3, 1])
    nota.axis("off")
    nota.text(0, 1, (
        "Limitación (componente anual): con ~12 meses de datos NO se puede\n"
        "estimar formalmente una estacionalidad anual (se requieren ≥ 2 ciclos\n"
        "completos). Se muestra el perfil mensual descriptivo y la tendencia STL\n"
        "de largo plazo, que mezclan estacionalidad anual y tendencia real.\n"
        f"Nota: {n_interp} días no confiables (p. ej. hueco de reporte dic-2025) se\n"
        "interpolaron linealmente SOLO para poder aplicar STL; los meses con\n"
        "< 10 días confiables se omiten del perfil mensual."),
        va="top", fontsize=8.3, color="#222",
        bbox=dict(boxstyle="round,pad=0.4", fc="#fff8e1", ec="#c28a00", lw=0.8))
    guardar(fig, raiz, f"descomposicion_{rid}.png")
    return rid


# ----------------------------------------------------------------------------- hipótesis
def _veredicto(p, efecto, umbral=None):
    umbral = CFG["umbral_efecto_pct"] if umbral is None else umbral
    a1, a2 = CFG["alfa"], CFG["alfa_parcial"]
    if p < a1 and abs(efecto) >= umbral:
        return "confirmada"
    if p < a1 or (p < a2 and abs(efecto) >= umbral):
        return "parcial"
    return "no confirmada"


def _razones(d, ordinarios):
    """Razón y / media ordinaria(ruta, dow) para cada fila de d (columna 'razon')."""
    base = ordinarios.groupby(["ruta_id", "dow"])["pasajeros"].mean().rename("base")
    d = d.join(base, on=["ruta_id", "dow"])
    d["razon"] = d["pasajeros"] / d["base"]
    return d


def _contraste(grupo, ordinarios, n_dias_periodo, nombre, ruta, periodo):
    """Fila de resultado de un contraste grupo vs ordinarios (mismo día de la semana)."""
    fila = dict(hipotesis=nombre, ruta_id=ruta, periodo=periodo, n_dias_periodo=n_dias_periodo,
                n_dias_confiables=len(grupo), n_dias_referencia=len(ordinarios))
    cob = len(grupo) / n_dias_periodo if n_dias_periodo else 0
    if len(grupo) < CFG["min_dias"] or cob < CFG["min_cobertura"] or len(ordinarios) < CFG["min_dias_referencia"]:
        fila.update(efecto_pct=np.nan, prueba="", estadistico=np.nan, p_valor=np.nan, veredicto="no evaluable",
                    detalle=f"{len(grupo)} días confiables de {n_dias_periodo} (mín. {CFG['min_dias']} y "
                            f"{int(CFG['min_cobertura'] * 100)} % de cobertura)")
        return fila
    g = _razones(grupo, ordinarios)
    o = _razones(ordinarios, ordinarios)
    base = g["base"]
    efecto = 100 * (g["pasajeros"].sum() / base.sum() - 1)
    u, p = stats.mannwhitneyu(g["razon"].dropna(), o["razon"].dropna(), alternative="two-sided")
    fila.update(efecto_pct=efecto, prueba="Mann–Whitney (razón al promedio ordinario del mismo día de semana)",
                estadistico=u, p_valor=p, veredicto=_veredicto(p, efecto),
                detalle="sube" if efecto > 0 else "baja")
    return fila


def hipotesis(s):
    fil = []
    c = s[s["confiable"]].copy()
    especial = ((c["festivo"] == 1) | (c["puente"] == 1) | (c["semana_santa"] == 1) | (c["vacaciones_escolares"] == 1))
    ord_all = c[~especial]

    def dias_periodo(a, b):
        return (pd.Timestamp(b) - pd.Timestamp(a)).days + 1

    PER = CFG["periodos"]

    def en(k):
        a, b = PER[k]
        return lambda x: (x["fecha"] >= a) & (x["fecha"] <= b)

    def lab(k):
        return f"{PER[k][0]} a {PER[k][1]}"

    periodos = [
        ("H2_festivo", "días festivos (Ley Emiliani)", lambda x: x["festivo"] == 1, None),
        ("H2_puente", "puentes (vie-sáb-dom previos a lunes festivo; fin de semana largo)",
         lambda x: (x["puente"] == 1) & (x["festivo"] == 0),
         None),
        ("H3_fin_de_anio", lab("fin_de_anio"), en("fin_de_anio"), dias_periodo(*PER["fin_de_anio"])),
        ("H4_semana_santa_2025", lab("semana_santa_2025"), en("semana_santa_2025"), dias_periodo(*PER["semana_santa_2025"])),
        ("H4_semana_santa_2026", lab("semana_santa_2026"), en("semana_santa_2026"), dias_periodo(*PER["semana_santa_2026"])),
        ("H5_vacaciones_mitad_anio", lab("vacaciones_mitad_anio") + " (sin festivos/puentes)",
         lambda x: en("vacaciones_mitad_anio")(x) & (x["festivo"] == 0) & (x["puente"] == 0), None),
    ]
    todas = s["fecha"].drop_duplicates()
    grupos = list(s["ruta_id"].unique()) + ["TODAS"]
    for rid in grupos:
        cc = c if rid == "TODAS" else c[c["ruta_id"] == rid]
        oo = ord_all if rid == "TODAS" else ord_all[ord_all["ruta_id"] == rid]
        ss = s if rid == "TODAS" else s[s["ruta_id"] == rid]
        nr = ss["ruta_id"].nunique()
        # H1: día de la semana (días ordinarios)
        grp = [x["pasajeros"].to_numpy() for _, x in oo.groupby("dow")]
        medias = oo.groupby("dow")["pasajeros"].mean()
        if rid == "TODAS":
            r = oo.copy()
            r["razon"] = r["pasajeros"] / r.groupby("ruta_id")["pasajeros"].transform("mean")
            grp = [x["razon"].to_numpy() for _, x in r.groupby("dow")]
            medias = r.groupby("dow")["razon"].mean()
        h, p = stats.kruskal(*grp)
        amp = 100 * (medias.max() - medias.min()) / medias.mean()
        fil.append(dict(hipotesis="H1_dia_semana", ruta_id=rid, periodo="días ordinarios (perfil lun-dom)",
                        n_dias_periodo=len(oo), n_dias_confiables=len(oo), n_dias_referencia=len(oo),
                        efecto_pct=amp, prueba="Kruskal–Wallis entre los 7 días", estadistico=h, p_valor=p,
                        veredicto=_veredicto(p, amp, CFG["umbral_amplitud_pct"]),
                        detalle=f"máx {DIAS[int(medias.idxmax())]}, mín {DIAS[int(medias.idxmin())]}; "
                                f"amplitud (máx-mín)/media; perfil/media: "
                                + " ".join(f"{DIAS[i]}={100 * medias[i] / medias.mean() - 100:+.0f}%" for i in medias.index)))
        # H2-H5
        for nombre, per, filtro, ndp in periodos:
            gr = cc[filtro(cc)]
            ref = oo[~oo.index.isin(gr.index)]
            ndp_ = int(filtro(ss).sum()) if ndp is None else ndp * nr
            fil.append(_contraste(gr, ref, ndp_, nombre, rid, per))
        # H6: tendencia lineal en días ordinarios (razón al promedio de su día de semana)
        r = _razones(oo, oo).dropna(subset=["razon"])
        t = (r["fecha"] - r["fecha"].min()).dt.days.to_numpy(float)
        lr = stats.linregress(t, r["razon"].to_numpy())
        efecto = 100 * lr.slope * CFG["tendencia_dias_anio"] / r["razon"].mean()
        # prueba robusta a valores atípicos: tau de Kendall
        tau, pk = stats.kendalltau(t, r["razon"].to_numpy())
        ver = _veredicto(lr.pvalue, efecto)
        if lr.slope <= 0 and ver != "no confirmada":
            ver = "no confirmada"
        fil.append(dict(hipotesis="H6_recuperacion_pospandemia", ruta_id=rid,
                        periodo="días ordinarios abr-2025 a mar-2026", n_dias_periodo=len(r),
                        n_dias_confiables=len(r), n_dias_referencia=len(r), efecto_pct=efecto,
                        prueba="regresión lineal (pendiente a 365 d); Kendall como verificación",
                        estadistico=lr.slope, p_valor=lr.pvalue, veredicto=ver,
                        detalle=f"{'creciente' if lr.slope > 0 else 'decreciente'}; Kendall tau={tau:+.2f} (p={pk:.3g}); "
                                "confunde tendencia con estacionalidad anual (solo 1 año)"))
    orden = {"H1_dia_semana": 1, "H2_festivo": 2, "H2_puente": 3, "H3_fin_de_anio": 4, "H4_semana_santa_2025": 5,
             "H4_semana_santa_2026": 6, "H5_vacaciones_mitad_anio": 7, "H6_recuperacion_pospandemia": 8}
    df = pd.DataFrame(fil)
    df["_o"] = df["hipotesis"].map(orden)
    df["_t"] = (df["ruta_id"] == "TODAS").astype(int)
    df = df.sort_values(["_o", "_t", "ruta_id"]).drop(columns=["_o", "_t"]).reset_index(drop=True)
    return df


def imprimir_resumen(h):
    print("\n=== Contraste de hipótesis (fila agregada TODAS) ===")
    t = h[h["ruta_id"] == "TODAS"][["hipotesis", "n_dias_confiables", "efecto_pct", "p_valor", "veredicto"]]
    print(t.round({"efecto_pct": 1}).to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print("\n=== Veredictos por ruta (conteo sobre las 10 rutas) ===")
    r = h[h["ruta_id"] != "TODAS"]
    ct = r.groupby(["hipotesis", "veredicto"]).size().unstack(fill_value=0)
    ef = r.groupby("hipotesis")["efecto_pct"].agg(["median", "min", "max"]).round(1)
    print(ct.join(ef).to_string())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raiz", default=str(C.RAIZ))
    C.anadir_args_comunes(ap)
    ap.add_argument("--figuras-dir", default=None, dest="figuras_dir", help="carpeta de las figuras (defecto: figuras/)")
    a = ap.parse_args(argv)
    raiz = Path(a.raiz)
    global CFG, DIR_FIG, SUF
    cfgs = C.cargar_configs("descriptivo", a.set, None, raiz, a.config)
    CFG, DIR_FIG = cfgs["descriptivo"], a.figuras_dir
    SUF = a.sufijo if a.sufijo is not None else ("_mod" if a.set else "")
    plt.rcParams["savefig.dpi"] = cfgs["figuras"]["dpi"]
    t0 = time.time()
    s, ev = preparar(raiz)
    print(f"Rutas de evaluación: {s['ruta_id'].nunique()}; días: {s['fecha'].nunique()}; "
          f"confiables: {100 * s['confiable'].mean():.1f} %")
    figura_series(s, ev, raiz)
    rid = figura_stl(s, ev, raiz)
    print(f"Ruta de mayor demanda: {rid}")
    h = hipotesis(s)
    (raiz / "resultados").mkdir(exist_ok=True)
    h.to_csv(raiz / "resultados" / f"hipotesis_demanda{SUF}.csv", index=False, encoding="utf-8-sig")
    print(f"  tabla: {raiz / 'resultados' / f'hipotesis_demanda{SUF}.csv'}")
    imprimir_resumen(h)
    print(f"\nTiempo: {time.time() - t0:.1f} s")
    return h


if __name__ == "__main__":
    try:
        main()
    except C.FaltaInsumo as e:
        sys.exit(f"ERROR: {e}")
