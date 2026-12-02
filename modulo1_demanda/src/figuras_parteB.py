"""Figuras de la Parte B (PNG 150 dpi en figuras/). Cada figura tiene su función y se omite con aviso
si falta su insumo.

Uso: python src/figuras_parteB.py [--raiz DIR] [--solo pronostico error_horizonte arquitectura curvas
        busqueda semillas q3] [--origen primero|ultimo|AAAA-MM-DD] [--banda minmax|sd] [--set clave=valor ...]
        [--pred-sufijo _demo] [--sufijo _x] [--figuras-dir DIR]
(dpi, origen, banda, dias_pasado, por_ruta y top en config/figuras.yaml. --pred-sufijo lee los insumos *_demo*
 (predicciones, modelos, historiales, q3, búsqueda); --sufijo y --figuras-dir controlan el destino de los PNG)

Figuras: pronostico_vs_real_<ruta>.png, pronostico_vs_real_panel.png, error_por_horizonte.png,
arquitectura_<familia>.png, curvas_aprendizaje_<familia>.png, busqueda_<familia>.png,
comparacion_semillas.png, q3_costos.png, q3_barras.png.
"""
import argparse
import json
import re
import sys
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun_parteB as C  # noqa: E402
import metricas as M  # noqa: E402

FAMILIAS = ("mlp", "rnn")
SUF_IN, SUF_OUT, DIR_FIG = "", "", None     # main() los fija (insumos, nombre de salida, carpeta de salida)
CFG = C.leer_yaml(C.RAIZ / "config" / "figuras.yaml")
COLOR = {"naive_estacional": "#6b6b6b", "regresion_poisson": "#c28a00", "mlp": "#1f77b4", "rnn": "#d62728"}
NOMBRE = {"naive_estacional": "Naive estacional", "regresion_poisson": "Regresión Poisson",
          "mlp": "MLP", "rnn": "RNN (LSTM/GRU)"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "font.size": 10, "axes.titleweight": "bold",
                     "figure.dpi": 100, "savefig.dpi": 150})


def nom(m):
    return NOMBRE.get(m, m)


def col(m):
    return COLOR.get(m, "#444444")


def guardar(fig, raiz, nombre):
    d = Path(DIR_FIG or Path(raiz) / "figuras")
    d.mkdir(parents=True, exist_ok=True)
    p = d / C.sufijar(nombre, SUF_OUT)
    fig.savefig(p, dpi=plt.rcParams["savefig.dpi"], bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  figura: {p}")
    return p


def buscar_col(df, patrones):
    for pat in patrones:
        for c in df.columns:
            if re.search(pat, str(c), re.I):
                return c
    return None


# ============================================================================ a. pronóstico vs real
def _origen_elegido(refs, opcion):
    os_ = np.sort(refs["origen"].unique())
    if opcion == "primero":
        return pd.Timestamp(os_[0])
    if opcion == "ultimo":
        return pd.Timestamp(os_[-1])
    t = pd.Timestamp(opcion)
    return pd.Timestamp(os_[np.argmin(np.abs(os_ - np.datetime64(t)))])


def _sombrear(ax, fechas):
    from calendario import calendario
    cal = calendario(pd.DatetimeIndex(fechas))
    for f, row in cal.iterrows():
        if row["semana_santa"] > 0:
            ax.axvspan(f - pd.Timedelta(hours=12), f + pd.Timedelta(hours=12), color="#4c9be8", alpha=0.13, lw=0)
        if row["festivo"] > 0:
            ax.axvspan(f - pd.Timedelta(hours=12), f + pd.Timedelta(hours=12), color="#f28e2b", alpha=0.35, lw=0)


def _panel_ruta(ax, ruta, T, series, refs, red_df, ref_mejor, red_mejor, etiqueta_ruta, compacto=False):
    s = series[series["ruta_id"] == ruta].set_index("fecha")["pasajeros"]
    f0, f1 = T - pd.Timedelta(days=int(CFG["dias_pasado"]) - 1), T + pd.Timedelta(days=int(refs["h"].max()))
    real = s.loc[f0:f1]
    ax.plot(real.index, real.values, color="black", lw=1.2, label="Demanda real", zorder=3)
    _sombrear(ax, pd.date_range(f0, f1))
    r = refs[(refs["modelo"] == ref_mejor) & (refs["ruta_id"] == ruta) & (refs["origen"] == T)].sort_values("fecha")
    if len(r):
        ax.plot(r["fecha"], r["mu"], color=col(ref_mejor), ls="--", lw=1.3, label=f"{nom(ref_mejor)} (μ)", zorder=2)
    if red_df is not None:
        n = red_df[(red_df["ruta_id"] == ruta) & (red_df["origen"] == T)]
        n = n.groupby("fecha")[["mu", "q90"]].mean().sort_index()
        if len(n):
            ax.fill_between(n.index, n["mu"], n["q90"], color=col(red_mejor), alpha=0.22, lw=0, label="Banda μ–P90 (red)")
            ax.plot(n.index, n["mu"], color=col(red_mejor), lw=1.5, label=f"{nom(red_mejor)} (μ, media semillas)", zorder=4)
    ax.axvline(T, color="gray", ls=":", lw=1)
    ax.set_title(etiqueta_ruta, fontsize=9 if compacto else 11)
    ax.tick_params(axis="x", rotation=30, labelsize=7 if compacto else 9)
    if compacto:
        ax.tick_params(axis="y", labelsize=7)


def _leyenda_cal(handles):
    return handles + [Patch(color="#f28e2b", alpha=0.35, label="Festivo / puente"),
                      Patch(color="#4c9be8", alpha=0.13, label="Semana Santa")]


def fig_pronostico(raiz, a):
    refs = C.cargar_referencias(raiz)
    redes = C.cargar_redes(raiz, FAMILIAS, SUF_IN)
    series = C.cargar_series(raiz)
    rutas = C.cargar_rutas(raiz).set_index("ruta_id")
    ref_mejor, _ = C.mejor_referencia(refs)
    red_mejor, _ = C.mejor_red(redes)
    red_df = redes.get(red_mejor) if red_mejor else None
    if red_df is None:
        print("  AVISO: sin predicciones de redes; solo se dibuja la referencia.")
    T = _origen_elegido(refs, a.origen)
    sufijo = "" if a.origen == "primero" else f"_{'ultimo' if a.origen == 'ultimo' else T.date()}"
    ids = [r for r in refs["ruta_id"].unique()]

    def etq(r):
        try:
            return f"{rutas.loc[r, 'nombre_origen']} → {rutas.loc[r, 'nombre_destino']}"
        except KeyError:
            return r

    for r in (ids if CFG["por_ruta"] else []):
        fig, ax = plt.subplots(figsize=(10, 4.2))
        _panel_ruta(ax, r, T, series, refs, red_df, ref_mejor, red_mejor, f"{etq(r)} — origen {T.date()}")
        h, _ = ax.get_legend_handles_labels()
        ax.legend(handles=_leyenda_cal(h), fontsize=8, loc="upper left", ncol=2)
        ax.set_ylabel("Pasajeros por día")
        ax.set_xlabel("Fecha")
        guardar(fig, raiz, f"pronostico_vs_real_{r}{sufijo}.png")
    n = len(ids)
    nc = 2 if n <= 4 else 5 if n >= 9 else 3
    nf = int(np.ceil(n / nc))
    fig, axs = plt.subplots(nf, nc, figsize=(4.2 * nc, 2.9 * nf), squeeze=False)
    for ax, r in zip(axs.ravel(), ids):
        _panel_ruta(ax, r, T, series, refs, red_df, ref_mejor, red_mejor, etq(r), compacto=True)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    h, _ = axs.ravel()[0].get_legend_handles_labels()
    fig.legend(handles=_leyenda_cal(h), loc="lower center", ncol=min(6, len(h) + 2), fontsize=9, frameon=False)
    fig.suptitle(f"Pronóstico a 30 días vs demanda real — origen {T.date()}", fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    guardar(fig, raiz, f"pronostico_vs_real_panel{sufijo}.png")


# ============================================================================ b. error por horizonte
def _curva_h(df, escalas):
    """DataFrame (semilla, h) -> MAE y MASE (MASE = media entre rutas de MAE_r,h / escala_r)."""
    d = df.assign(e=(df["y"] - df["mu"]).abs())
    mae = d.groupby(["semilla", "h"])["e"].mean().rename("MAE")
    pr = d.groupby(["semilla", "h", "ruta_id"])["e"].mean().reset_index()
    pr["m"] = pr["e"] / pr["ruta_id"].map(escalas)
    mase = pr.groupby(["semilla", "h"])["m"].mean().rename("MASE")
    return pd.concat([mae, mase], axis=1).reset_index()


def fig_error_horizonte(raiz, a):
    refs = C.cargar_referencias(raiz)
    redes = C.cargar_redes(raiz, FAMILIAS, SUF_IN)
    esc = C.escalas_mase(C.cargar_series(raiz), raiz)
    Hmax = int(refs["h"].max())
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    for modelo, df in list(refs.groupby("modelo")) + list(redes.items()):
        cv = _curva_h(df, esc)
        for ax, met in zip(axs, ("MAE", "MASE")):
            g = cv.groupby("h")[met]
            m = g.mean()
            ax.plot(m.index, m.values, color=col(modelo), lw=2, label=nom(modelo) + (f" ({cv['semilla'].nunique()} semillas)" if cv["semilla"].nunique() > 1 else ""))
            if cv["semilla"].nunique() > 1:
                lo, hi = (g.min(), g.max()) if a.banda == "minmax" else (m - g.std(), m + g.std())
                ax.fill_between(m.index, lo.values, hi.values, color=col(modelo), alpha=0.2, lw=0)
    axs[0].set_ylabel("MAE (pasajeros/día)")
    axs[1].set_ylabel("MASE")
    for ax in axs:
        ax.set_xlabel("Horizonte h (días)")
        ax.set_xlim(1, Hmax)
    axs[1].axhline(1, color="gray", ls=":", lw=1)
    axs[0].legend(fontsize=9)
    fig.suptitle("Error por horizonte en prueba (todos los orígenes y rutas de evaluación)"
                 + (" — banda: " + ("mín–máx" if a.banda == "minmax" else "±1 sd") + " entre semillas" if redes else ""),
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    guardar(fig, raiz, "error_por_horizonte.png")


# ============================================================================ c. arquitectura
def _cargar_final(raiz, fam):
    p = C.exigir(Path(raiz) / "modelos" / f"{fam}_final{SUF_IN}.json", f"configuración final de {fam}; la genera semillas.py/busqueda.py")
    j = json.loads(p.read_text(encoding="utf-8"))
    cfg = j.get("cfg", j)
    cfg = dict(cfg)
    cfg.setdefault("tipo", fam)
    return cfg, j


def _parametros_por_capa(cfg, raiz):
    """Instancia el modelo con src/modelos.py y devuelve (lista [(nombre, n)], dims, n_rutas) o None."""
    try:
        import modelos as mod
        from calendario import COLUMNAS
        series = C.cargar_series(raiz)
        n_rutas = series["ruta_id"].nunique()
        if cfg.get("rutas_entrenamiento") == "evaluacion":
            rt = C.cargar_rutas(raiz)
            n_rutas = int(rt["evaluar"].sum()) if "evaluar" in rt else n_rutas
        dims = {"Fp": 2 + len(COLUMNAS), "Fc": len(COLUMNAS), "H": cfg.get("H", 30)}
        m = mod.crear_modelo(cfg, n_rutas, dims)
        capas = {}
        for nombre, p in m.named_parameters():
            k = nombre.rsplit(".", 1)[0]
            capas[k] = capas.get(k, 0) + p.numel()
        return capas, dims, n_rutas
    except Exception as e:  # noqa: BLE001
        print(f"  AVISO: no se pudo instanciar el modelo para contar parámetros ({type(e).__name__}: {e}).")
        return None


def _caja(ax, x, y, w, h, texto, fc="#e8f0fb", ec="#33608f", fs=9, bold_first=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.3))
    lineas = texto.split("\n")
    n = len(lineas)
    for i, ln in enumerate(lineas):
        ax.text(x + w / 2, y + h / 2 + (n / 2 - i - 0.5) * 0.34 * fs / 9, ln, ha="center", va="center", fontsize=fs,
                fontweight="bold" if (i == 0 and bold_first) else "normal")
    return (x, y, w, h)


def _flecha(ax, p, q, txt=None):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color="#333", lw=1.3))
    if txt:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.12, txt, ha="center", fontsize=7.5, color="#333")


def fig_arquitectura(raiz, a, fam):
    cfg, meta = _cargar_final(raiz, fam)
    info = _parametros_por_capa(cfg, raiz)
    capas, dims, n_rutas = info if info else ({}, {"Fp": 11, "Fc": 9, "H": cfg.get("H", 30)}, None)
    L, H, Fp, Fc = cfg["L"], dims["H"], dims["Fp"], dims["Fc"]
    emb = cfg["dim_embedding_ruta"]
    es_rnn = cfg["tipo"] == "rnn"
    total = meta.get("n_parametros") or sum(capas.values()) or None
    if capas:
        total_calc = sum(capas.values())
        total = total_calc if not total else total

    def pc(clave):
        return f"{capas[clave]:,} par." if clave in capas else ""

    fig, ax = plt.subplots(figsize=(17, 7.2))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 7.6)
    ax.axis("off")
    ax.grid(False)
    # entradas
    ent = [(5.3, f"Pasado\n{L} días × {Fp} variables\n(log1p(y/escala), faltante, calendario)", "#fdf0d5"),
           (3.3, f"Calendario futuro\n{H} días × {Fc} variables", "#fdf0d5"),
           (1.3, f"Ruta (índice)\n→ Embedding{(' (' + str(n_rutas) + ' rutas)') if n_rutas else ''}\n{emb} dim · {pc('emb')}", "#fdf0d5")]
    cajas_ent = [_caja(ax, 0.2, y, 3.3, 1.5, t, fc=c, ec="#a8761c", fs=8.5) for y, t, c in ent]
    # procesado
    drop_txt = f"{cfg['dropout']:.2f}"
    if es_rnn:
        cel = cfg.get("cell", "lstm").upper()
        proc = _caja(ax, 4.3, 5.3, 3.0, 1.5, f"{cel} ({cfg['capas']} capa(s))\nentrada {Fp} → estado {cfg['unidades']}\n"
                     f"dropout {drop_txt if cfg['capas'] > 1 else '0'}\núltimo estado oculto\n{pc('rnn')}", fc="#e1f0e1", ec="#2f7a2f", fs=8.5)
        d_past = cfg["unidades"]
        _flecha(ax, (3.5, 6.05), (4.3, 6.05))
        p_out = (7.3, 6.05)
        txt_past = f"{d_past}"
    else:
        proc = _caja(ax, 4.3, 5.3, 3.0, 1.5, f"Aplanar\n{L}×{Fp} = {L * Fp}", fc="#e1f0e1", ec="#2f7a2f", fs=8.5)
        d_past = L * Fp
        _flecha(ax, (3.5, 6.05), (4.3, 6.05))
        p_out = (7.3, 6.05)
        txt_past = f"{d_past}"
    flat = _caja(ax, 4.3, 3.3, 3.0, 1.5, f"Aplanar\n{H}×{Fc} = {H * Fc}", fc="#e1f0e1", ec="#2f7a2f", fs=8.5)
    _flecha(ax, (3.5, 4.05), (4.3, 4.05))
    d_in = d_past + H * Fc + emb
    cc = _caja(ax, 8.1, 3.3, 1.7, 3.5, f"Concatenar\n{txt_past}\n+ {H * Fc}\n+ {emb}\n= {d_in}", fc="#f1e4f5", ec="#7a3b8c", fs=8.5)
    _flecha(ax, p_out, (8.1, 6.05))
    _flecha(ax, (7.3, 4.05), (8.1, 4.55))
    _flecha(ax, (3.5, 2.05), (8.1, 3.6))
    ax.text(5.8, 2.25, "embedding de ruta", ha="center", va="top", fontsize=8, color="#333")
    # densas
    nd = cfg["capas"] if not es_rnn else cfg.get("capas_densas", 1)
    ud = cfg["unidades"] if not es_rnn else cfg.get("unidades_densas", 128)
    lineas, din = ["Capas densas (ReLU + Dropout)"], d_in
    for i in range(nd):
        clave = f"mlp.{3 * i}"
        lineas.append(f"Densa {i + 1}: {din} → {ud}")
        lineas.append(f"   ReLU, dropout {drop_txt}" + (f", {capas[clave]:,} par." if clave in capas else ""))
        din = ud
    den = _caja(ax, 10.5, 3.3, 3.4, 3.5, "\n".join(lineas), fc="#e8f0fb", ec="#33608f", fs=8.3)
    _flecha(ax, (9.8, 4.9), (10.5, 4.9))
    sal_par = f"\n{capas['salida']:,} par." if "salida" in capas else ""
    sal = _caja(ax, 14.6, 4.0, 1.9, 2.1, f"Salida lineal\n{ud} → {2 * H}\n(a_h, b_h){sal_par}", fc="#fde2e2", ec="#b03030", fs=8.5)
    _flecha(ax, (13.9, 5.05), (14.6, 5.05))
    rel = cfg.get("salida", "relativa") == "relativa"
    t_mu = (f"μ_h = base_h · exp(3 tanh(a_h/3))\nbase_h: naive estacional de la entrada" if rel else "μ_h = softplus(a_h) · escala_ruta")
    t_q = ("q_h = μ_h + base_h · softplus(b_h)  (≥ μ_h)" if rel else "q_h = μ_h + softplus(b_h) · escala_ruta")
    _caja(ax, 16.9, 5.4, 1.0, 1.1, "μ_h\nh=1..30", fc="#fff2cc", ec="#b8860b", fs=8)
    _caja(ax, 16.9, 3.8, 1.0, 1.1, "q_h\n(P90)", fc="#fff2cc", ec="#b8860b", fs=8)
    _flecha(ax, (16.5, 5.4), (16.9, 5.9))
    _flecha(ax, (16.5, 4.7), (16.9, 4.35))
    if cfg["perdida"] == "negbin":
        _caja(ax, 14.0, 1.4, 3.8, 1.2, "Dispersión α por ruta\nexp(log_alpha[ruta])" + (f"  [{capas['log_alpha']:,} par.]" if "log_alpha" in capas else ""),
              fc="#eeeeee", ec="#666", fs=8)
    ax.text(0.2, 0.75, f"{t_mu}\n{t_q}", fontsize=8.5, va="center")
    perd = "Binomial Negativa" if cfg["perdida"] == "negbin" else "Poisson"
    lam_txt = f"{cfg.get('lambda_cuantil', 1.0):.2f}"
    lr_val = cfg.get("lr")
    lr_txt = f"{lr_val:.2e}" if isinstance(lr_val, (int, float)) else "—"
    ax.text(9.0, 0.75, f"Pérdida: NLL {perd} sobre μ + {lam_txt}·pinball(τ={cfg.get('tau', 0.9)}) sobre q\n"
            f"Optimizador {cfg.get('optimizador', 'adamw')}, lr {lr_txt}, lote {cfg.get('batch_size', '—')}",
            fontsize=8.5, va="center")
    ttl = f"Arquitectura {'RNN (' + cfg.get('cell', 'lstm').upper() + ')' if es_rnn else 'MLP con ventana de rezagos'}"
    ax.set_title(ttl + (f" — {total:,} parámetros entrenables" if total else ""), fontsize=13, fontweight="bold")
    guardar(fig, raiz, f"arquitectura_{fam}.png")


# ============================================================================ d. curvas de aprendizaje
def _leer_historial(p):
    j = json.loads(Path(p).read_text(encoding="utf-8"))
    if "historial" in j and isinstance(j["historial"], dict):
        j = {**j, **j["historial"]}
    if isinstance(j.get("validacion"), list) and j["validacion"] and isinstance(j["validacion"][0], dict):
        # formato de semillas.py: lista de épocas con 'epoca' 0-indexada; el eje x empieza en 1
        h = j["validacion"]
        tr = np.array([e["train_loss"] for e in h], float)
        va = np.array([e.get("val_loss", np.nan) for e in h], float)
        return tr, va, int(j.get("mejor_epoca", int(np.nanargmin(va)))) + 1
    ktr = next((k for k, v in j.items() if "train" in k.lower() and isinstance(v, list)), None)
    kva = next((k for k, v in j.items() if "val" in k.lower() and isinstance(v, list)), None)
    kme = next((k for k in j if "mejor" in k.lower() and "epoca" in k.lower()), None) or next((k for k in j if "best" in k.lower()), None)
    if ktr is None or kva is None:
        raise C.FaltaInsumo(f"{p} sin listas train/val (claves: {list(j)})")
    tr, va = np.asarray(j[ktr], float), np.asarray(j[kva], float)
    me = j.get(kme) if kme else int(np.nanargmin(va)) + 1
    return tr, va, me


def fig_curvas(raiz, a, fam):
    pat = re.compile(rf"^historial_{fam}_semilla(\d+){re.escape(SUF_IN)}\.json$")
    archivos = sorted(
        [p for p in Path(raiz, "resultados").glob(f"historial_{fam}_semilla*{SUF_IN}.json") if pat.match(p.name)],
        key=lambda p: int(pat.match(p.name).group(1)),
    )
    if not archivos:
        raise C.FaltaInsumo(f"no hay resultados/historial_{fam}_semilla*.json")
    fig, ax = plt.subplots(figsize=(9, 5))
    for p in archivos:
        k = int(re.search(r"semilla(\d+)", p.name).group(1))
        tr, va, me = _leer_historial(p)
        ep = np.arange(1, len(tr) + 1)
        if k == 0:
            continue
        ax.plot(ep, tr, color="#1f77b4", alpha=0.18, lw=1)
        ax.plot(np.arange(1, len(va) + 1), va, color="#d62728", alpha=0.18, lw=1)
        ax.axvline(me, color="gray", alpha=0.15, lw=0.8)
    for p in archivos:
        if int(re.search(r"semilla(\d+)", p.name).group(1)) == 0:
            tr, va, me = _leer_historial(p)
            ax.plot(np.arange(1, len(tr) + 1), tr, color="#1f77b4", lw=2.4, label="Entrenamiento (semilla 0)")
            ax.plot(np.arange(1, len(va) + 1), va, color="#d62728", lw=2.4, label="Validación (semilla 0)")
            ax.axvline(me, color="black", ls="--", lw=1.4, label=f"Mejor época semilla 0 ({me})")
    ax.plot([], [], color="gray", alpha=0.5, label=f"Otras semillas (n={len(archivos) - 1})")
    ax.set_xlabel("Época")
    ax.set_ylabel("Pérdida")
    ax.set_title(f"Curvas de aprendizaje — {nom(fam)}")
    ax.legend(fontsize=9)
    guardar(fig, raiz, f"curvas_aprendizaje_{fam}.png")


# ============================================================================ e. búsqueda
def _tabla_busqueda(path):
    df = pd.read_csv(path)
    cm = buscar_col(df, [r"^(val(idacion)?[_ ]?)mae", r"mae.*val", r"^(value|valor|objetivo)$", r"^mae$", r"mae"])
    if cm is None:
        raise C.FaltaInsumo(f"{path}: no se encontró columna de MAE de validación ({list(df.columns)})")
    ct = buscar_col(df, [r"^trial$", r"^number$", r"^numero$", r"^n$", r"trial"])
    df = df.rename(columns={c: re.sub(r"^params?_", "", c) for c in df.columns if re.match(r"params?_", c)})
    cm = re.sub(r"^params?_", "", cm)
    df["_trial"] = df[ct] if ct and ct in df else np.arange(len(df))
    df["_mae"] = pd.to_numeric(df[cm], errors="coerce")
    excl = re.compile(r"mae|mase|rmse|loss|pinball|cobert|seg|tiempo|dur|epoca|state|datetime|^_|trial|number|numero|^n$|value|valor", re.I)
    params = [c for c in df.columns if not excl.search(c) and pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 1]
    return df.sort_values("_trial"), params, cm


def fig_busqueda(raiz, a, fam):
    df, params, cm = _tabla_busqueda(C.exigir(Path(raiz) / "resultados" / f"busqueda_{fam}{SUF_IN}.csv", "ejecute busqueda.py"))
    corr = {p: abs(df[p].corr(df["_mae"], method="spearman")) for p in params}
    clave = sorted(params, key=lambda p: -(corr[p] if np.isfinite(corr[p]) else -1))[:3]
    fig, axs = plt.subplots(1, 1 + len(clave), figsize=(5 * (1 + len(clave)), 4.4), squeeze=False)
    axs = axs[0]
    ax = axs[0]
    ax.scatter(df["_trial"], df["_mae"], s=22, color=col(fam), alpha=0.7, label=f"Trials {nom(fam)}")
    ax.step(df["_trial"], df["_mae"].cummin(), where="post", color="black", lw=1.8, label="Mejor acumulado")
    pr = Path(raiz) / "resultados" / "busqueda_referencias.csv"
    if pr.exists():
        try:
            dr, _, _ = _tabla_busqueda(pr)
            ax.scatter(dr["_trial"], dr["_mae"], s=26, facecolors="none", edgecolors="#c28a00", label="Búsqueda referencias")
        except C.FaltaInsumo as e:
            print(f"  AVISO: {e}")
    ax.set_xlabel("Trial")
    ax.set_ylabel("MAE de validación")
    ax.set_title("Progreso de la búsqueda")
    ax.legend(fontsize=8)
    for ax, p in zip(axs[1:], clave):
        ax.scatter(df[p], df["_mae"], s=22, color=col(fam), alpha=0.7)
        mejor = df.loc[df["_mae"].idxmin()]
        ax.scatter([mejor[p]], [mejor["_mae"]], s=90, marker="*", color="black", zorder=5, label="Mejor trial")
        v = df[p].dropna()
        if v.min() > 0 and v.max() / v.min() > 50:
            ax.set_xscale("log")
        ax.set_xlabel(p)
        ax.set_ylabel("MAE de validación")
        ax.set_title(f"MAE vs {p}  (|ρ|={corr[p]:.2f})")
        ax.legend(fontsize=8)
    fig.suptitle(f"Búsqueda de hiperparámetros — {nom(fam)} ({len(df)} trials)", fontweight="bold")
    fig.tight_layout()
    guardar(fig, raiz, f"busqueda_{fam}.png")


# ============================================================================ f. comparación de semillas
def _semillas_csv(raiz, fam):
    p = Path(raiz) / "resultados" / f"semillas_{fam}{SUF_IN}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    cmae = buscar_col(df, [r"prueba.*h1-\d+.*MAE$", r"prueba.*MAE$"])
    cmase = buscar_col(df, [r"prueba.*h1-\d+.*MASE$", r"prueba.*MASE$"])
    if cmae is None:
        return None
    return pd.DataFrame({"MAE": df[cmae], "MASE": df[cmase] if cmase else np.nan})


def fig_semillas(raiz, a):
    refs = C.cargar_referencias(raiz)
    redes = C.cargar_redes(raiz, FAMILIAS, SUF_IN)
    esc = C.escalas_mase(C.cargar_series(raiz), raiz)
    datos = {}
    for fam in FAMILIAS:
        if fam in redes:
            datos[fam] = C.metricas_por_semilla(redes[fam], esc)
        else:
            d = _semillas_csv(raiz, fam)
            if d is not None:
                datos[fam] = d
    if not datos:
        raise C.FaltaInsumo("no hay pred_<familia>_semillas_prueba.parquet ni semillas_<familia>.csv")
    ref_met = {m: dict(MAE=M.mae(g["y"], g["mu"]), MASE=C.mase_agregado(g, esc)) for m, g in refs.groupby("modelo")}
    fig, axs = plt.subplots(1, 2, figsize=(11, 5))
    rng = np.random.default_rng(1)
    for ax, met in zip(axs, ("MAE", "MASE")):
        fams = list(datos)
        bp = ax.boxplot([datos[f][met].dropna() for f in fams], positions=range(len(fams)), widths=0.5,
                        patch_artist=True, showfliers=False, medianprops=dict(color="black"))
        for patch, f in zip(bp["boxes"], fams):
            patch.set_facecolor(col(f))
            patch.set_alpha(0.45)
        for i, f in enumerate(fams):
            v = datos[f][met].dropna()
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=14, color=col(f), edgecolor="white", lw=0.4, zorder=3)
        for m, d in ref_met.items():
            ax.axhline(d[met], color=col(m), ls="--", lw=1.6, label=f"{nom(m)} (determinista)")
        ax.set_xticks(range(len(fams)))
        ax.set_xticklabels([f"{nom(f)}\n(n={len(datos[f])} semillas)" for f in fams])
        ax.set_ylabel(met + (" (pasajeros/día)" if met == "MAE" else ""))
        ax.set_title(f"{met} en prueba, h=1..30")
        ax.legend(fontsize=8)
    fig.suptitle("Variabilidad entre semillas de las redes frente a las referencias", fontweight="bold")
    fig.tight_layout()
    guardar(fig, raiz, "comparacion_semillas.png")


# ============================================================================ g. Q3
ESTILO_Q3 = {("referencia", "puntual"): ("-", "o"), ("referencia", "q"): ("--", "o"),
             ("red", "puntual"): ("-", "s"), ("red", "q"): ("--", "s")}


def _etq_comb(modelo, demanda):
    return f"{nom(modelo)} — {'puntual (μ)' if demanda == 'puntual' else demanda}"


def fig_q3_costos(raiz, a):
    cs = pd.read_csv(C.exigir(Path(raiz) / "resultados" / f"q3_costos{SUF_IN}.csv", "ejecute valor_pronostico.py"))
    alcs = [x for x in ("primer_origen", "todos") if x in set(cs["alcance"])]
    fig, axs = plt.subplots(2, len(alcs), figsize=(6.5 * len(alcs), 8), squeeze=False)
    titulos = {"primer_origen": "Primer origen de prueba (30 días)", "todos": "Todos los orígenes de prueba"}
    for j, alc in enumerate(alcs):
        sub = cs[cs["alcance"] == alc]
        ref0 = sub[(sub["grupo"] == "referencia") & (sub["demanda"] == "puntual")].set_index("razon_cv_cu")["costo_media"]
        for (modelo, dem), g in sub.groupby(["modelo", "demanda"], sort=False):
            grupo = g["grupo"].iloc[0]
            ls, mk = ESTILO_Q3[(grupo, "puntual" if dem == "puntual" else "q")]
            g = g.sort_values("razon_cv_cu")
            x = g["razon_cv_cu"].to_numpy()
            for i, (ax, y, sd) in enumerate(((axs[0, j], g["costo_media"].to_numpy(), g["costo_sd"].to_numpy()),
                                              (axs[1, j], 100 * (g["costo_media"].to_numpy() / ref0.reindex(x).to_numpy() - 1),
                                               100 * g["costo_sd"].to_numpy() / ref0.reindex(x).to_numpy()))):
                ax.plot(x, y, ls=ls, marker=mk, ms=4, color=col(modelo), label=_etq_comb(modelo, dem))
                if grupo == "red" and sd.max() > 0:
                    ax.fill_between(x, y - sd, y + sd, color=col(modelo), alpha=0.18, lw=0)
        gan = sub[sub["ganador"]].sort_values("razon_cv_cu")
        axs[0, j].scatter(gan["razon_cv_cu"], gan["costo_media"], s=150, facecolors="none", edgecolors="black", lw=1.6, zorder=6,
                          label="Combinación ganadora")
        # razón a la que tau* = 0.9
        t = sub.drop_duplicates("razon_cv_cu")
        t = t[(t["tau_optimo"] > 0) & (t["tau_optimo"] < 1)]
        if len(t):
            cap_dia = float(np.median(t["razon_cv_cu"] / (1 / t["tau_optimo"] - 1)))
            for ax in axs[:, j]:
                ax.axvline(cap_dia / 9, color="gray", ls=":", lw=1.2)
            axs[0, j].text(cap_dia / 9, axs[0, j].get_ylim()[1], " τ*=0,9", fontsize=8, va="top", color="gray")
        axs[0, j].set_xscale("log")
        axs[0, j].set_yscale("log")
        axs[1, j].set_xscale("log")
        axs[1, j].axhline(0, color="black", lw=0.8)
        axs[0, j].set_title(titulos.get(alc, alc))
        axs[0, j].set_ylabel("Costo total (pasajeros-equivalentes, c_u=1)")
        axs[1, j].set_ylabel("Costo relativo a la referencia puntual (%)")
        axs[1, j].set_xlabel("Razón c_v / c_u (pasajeros no atendidos por vehículo-día sobrante)")
    axs[0, 0].legend(fontsize=8)
    fig.suptitle("Pregunta 3: costo de dimensionar con pronóstico puntual o cuantil alto", fontweight="bold")
    fig.tight_layout()
    guardar(fig, raiz, "q3_costos.png")


def fig_q3_barras(raiz, a):
    rs = pd.read_csv(C.exigir(Path(raiz) / "resultados" / f"q3_resumen{SUF_IN}.csv", "ejecute valor_pronostico.py"))
    rs = rs[rs["seleccion"].fillna("") != ""]
    alcs = [x for x in ("primer_origen", "todos") if x in set(rs["alcance"])]
    fig, axs = plt.subplots(len(alcs), 2, figsize=(12, 4.4 * len(alcs)), squeeze=False)
    titulos = {"primer_origen": "primer origen", "todos": "todos los orígenes"}
    for i, alc in enumerate(alcs):
        s = rs[rs["alcance"] == alc].sort_values(["grupo", "demanda"], ascending=[False, False]).reset_index(drop=True)
        etq = [_etq_comb(m, d).replace(" — ", "\n") for m, d in zip(s["modelo"], s["demanda"])]
        for ax, met, tit in ((axs[i, 0], "sin_atender", "Pasajeros sin atender"), (axs[i, 1], "veh_sobrantes", "Vehículos-día sobrantes")):
            ax.bar(range(len(s)), s[met + "_media"], yerr=s[met + "_sd"], color=[col(m) for m in s["modelo"]],
                   alpha=[1.0 if d == "puntual" else 0.55 for d in s["demanda"]][0], capsize=4, edgecolor="black", lw=0.6)
            for b, d in zip(ax.patches, s["demanda"]):
                b.set_alpha(1.0 if d == "puntual" else 0.55)
                if d != "puntual":
                    b.set_hatch("//")
            ax.set_xticks(range(len(s)))
            ax.set_xticklabels(etq, fontsize=8)
            ax.set_title(f"{tit} — {titulos.get(alc, alc)}")
    fig.suptitle("Pregunta 3: compromiso entre servicio y flota ociosa (barras: media; bigotes: ±1 sd entre semillas)", fontweight="bold")
    fig.tight_layout()
    guardar(fig, raiz, "q3_barras.png")


# ============================================================================ ejecución
def _actualizar_nombre_rnn(raiz):
    p = Path(raiz) / "modelos" / f"rnn_final{SUF_IN}.json"
    if not p.exists():
        return
    try:
        j = json.loads(p.read_text(encoding="utf-8"))
        cell = j.get("cfg", j).get("cell")
        if cell:
            NOMBRE["rnn"] = f"RNN ({str(cell).upper()})"
    except Exception:  # noqa: BLE001
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raiz", default=str(C.RAIZ))
    ap.add_argument("--solo", nargs="*", default=None,
                    choices=["pronostico", "error_horizonte", "arquitectura", "curvas", "busqueda", "semillas", "q3"])
    ap.add_argument("--origen", default=None, help="primero | ultimo | AAAA-MM-DD (defecto: figuras.yaml -> origen)")
    ap.add_argument("--banda", default=None, choices=["minmax", "sd"])
    C.anadir_args_comunes(ap)
    ap.add_argument("--pred-sufijo", default="", dest="pred_sufijo", help="sufijo de los insumos (p. ej. _demo)")
    ap.add_argument("--figuras-dir", default=None, dest="figuras_dir", help="carpeta de salida (defecto: figuras/)")
    a = ap.parse_args(argv)
    raiz = Path(a.raiz)
    global SUF_IN, SUF_OUT, DIR_FIG, CFG
    cfgs = C.cargar_configs("figuras_parteB", a.set, None, raiz, a.config)
    CFG = cfgs["figuras"]
    SUF_IN, DIR_FIG = a.pred_sufijo, a.figuras_dir
    SUF_OUT = a.sufijo if a.sufijo is not None else ("_mod" if a.set else "")
    a.origen = a.origen or CFG["origen"]
    a.banda = a.banda or CFG["banda"]
    plt.rcParams["savefig.dpi"] = CFG["dpi"]
    _actualizar_nombre_rnn(raiz)
    tareas = [("pronostico", "pronóstico vs real", lambda: fig_pronostico(raiz, a)),
              ("error_horizonte", "error por horizonte", lambda: fig_error_horizonte(raiz, a))]
    for fam in FAMILIAS:
        tareas += [("arquitectura", f"arquitectura {fam}", lambda f=fam: fig_arquitectura(raiz, a, f)),
                   ("curvas", f"curvas de aprendizaje {fam}", lambda f=fam: fig_curvas(raiz, a, f)),
                   ("busqueda", f"búsqueda {fam}", lambda f=fam: fig_busqueda(raiz, a, f))]
    tareas += [("semillas", "comparación de semillas", lambda: fig_semillas(raiz, a)),
               ("q3", "Q3 costos", lambda: fig_q3_costos(raiz, a)),
               ("q3", "Q3 barras", lambda: fig_q3_barras(raiz, a))]
    ok = 0
    for clave, desc, fn in tareas:
        if a.solo and clave not in a.solo:
            continue
        print(f"[{desc}]")
        try:
            fn()
            ok += 1
        except C.FaltaInsumo as e:
            print(f"  AVISO: se omite ({e})")
        except Exception as e:  # noqa: BLE001
            print(f"  ERROR en '{desc}': {type(e).__name__}: {e}")
            traceback.print_exc(limit=3)
    print(f"Listo: {ok} grupos de figuras generados en {DIR_FIG or raiz / 'figuras'}")


if __name__ == "__main__":
    main()
