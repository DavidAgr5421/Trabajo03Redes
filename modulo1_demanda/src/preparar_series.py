"""Prepara series diarias por ruta (contratos 1 y 2) desde el CSV crudo de despachos.

Uso: python modulo1_demanda/src/preparar_series.py [--config config/datos.yaml] [--csv RUTA] [--set clave=valor ...]
(todos los parámetros están en config/datos.yaml; p. ej. --set n_rutas=15 --set salida=data/processed_demo)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import sys

RAIZ_MOD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun_parteB as C  # noqa: E402

RAIZ_REPO = RAIZ_MOD.parent


def _ruta(p, base):
    p = Path(p)
    return p if p.is_absolute() else (base / p).resolve()


def agregar_csv(csv_path, umbral_atipico):
    """Lee el CSV por bloques y agrega por (origen, destino, fecha). Devuelve (df, stats)."""
    cols = ["TERMINAL", "MUNICIPIO_ORIGEN_RUTA", "MUNICIPIO_DESTINO_RUTA", "FECHA_DESPACHO", "PASAJEROS"]
    tipos = {c: pa.string() for c in cols[:4]}
    tipos["PASAJEROS"] = pa.float64()
    conv = pacsv.ConvertOptions(column_types=tipos, include_columns=cols)
    lector = pacsv.open_csv(csv_path, read_options=pacsv.ReadOptions(block_size=64 << 20),
                            convert_options=conv)
    partes = []
    stats = {"n_registros": 0, "n_cero": 0, "n_nulos": 0, "n_atipicos": 0, "max_pasajeros": 0.0,
             "n_negativos": 0}
    for lote in lector:
        t = pa.Table.from_batches([lote])
        p = t["PASAJEROS"]
        stats["n_registros"] += t.num_rows
        stats["n_nulos"] += p.null_count
        stats["n_cero"] += int(pc.sum(pc.equal(p, 0)).as_py() or 0)
        stats["n_negativos"] += int(pc.sum(pc.less(p, 0)).as_py() or 0)
        stats["n_atipicos"] += int(pc.sum(pc.greater(p, umbral_atipico)).as_py() or 0)
        stats["max_pasajeros"] = max(stats["max_pasajeros"], pc.max(p).as_py() or 0.0)
        # "2026 Apr 07 12:00:00 AM" -> "2026 Apr 07"
        t = t.append_column("dia", pc.utf8_slice_codeunits(t["FECHA_DESPACHO"], 0, 11))
        t = t.append_column("pas0", pc.fill_null(p, 0.0))
        t = t.append_column("uno", pa.array(np.ones(t.num_rows)))
        g = t.group_by(["MUNICIPIO_ORIGEN_RUTA", "MUNICIPIO_DESTINO_RUTA", "dia"]).aggregate(
            [("pas0", "sum"), ("uno", "sum")])
        partes.append(g.to_pandas())
    df = pd.concat(partes, ignore_index=True)
    df.columns = ["origen", "destino", "dia", "pasajeros_crudo", "despachos"]
    df = df.groupby(["origen", "destino", "dia"], as_index=False).sum()
    df["fecha"] = pd.to_datetime(df["dia"], format="%Y %b %d")
    return df.drop(columns="dia"), stats


def marcar_incompletos(total, umbral, ventana, max_iter=50, min_periodos=7):
    """Marca días incompletos: total < umbral * mediana móvil centrada de `ventana` días.

    La mediana se calcula solo con días aún no marcados y se itera hasta converger (así un hueco
    más largo que la ventana también se detecta). Además se fuerza el último día de la base.
    Arranque: se marcan primero los días por debajo de `umbral` × mediana global; sin este paso,
    un hueco más largo que la ventana (dic-2025) contamina su propia mediana y queda sin marcar.
    """
    flag = total < umbral * total.median()
    for _ in range(max_iter):
        ref = total.where(~flag).rolling(ventana, center=True, min_periods=min_periodos).median().ffill().bfill()
        nuevo = flag | (total < umbral * ref)
        if nuevo.equals(flag):
            break
        flag = nuevo
    flag.iloc[-1] = True
    return flag, ref


def haversine(lat1, lon1, lat2, lon2):
    """Distancia en km entre dos puntos (grados)."""
    a = np.radians
    d = np.sin((a(lat2) - a(lat1)) / 2) ** 2 + np.cos(a(lat1)) * np.cos(a(lat2)) * np.sin((a(lon2) - a(lon1)) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(d))


def leer_divipola(path):
    """Lee DIVIPOLA (decimales con coma) -> DataFrame indexado por código de municipio."""
    d = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            d = pd.read_csv(path, dtype=str, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    d = d.rename(columns={"Código Municipio": "cod", "Nombre Municipio": "nombre", "longitud": "lon",
                          "Latitud": "lat"})
    d["lon"] = d["lon"].str.replace(",", ".").astype(float)
    d["lat"] = d["lat"].str.replace(",", ".").astype(float)
    d["cod"] = d["cod"].str.zfill(5)
    return d.drop_duplicates("cod").set_index("cod")[["nombre", "lat", "lon"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=None, help="CSV de transporte (sobreescribe la config)")
    C.anadir_args_comunes(ap)
    a = ap.parse_args()
    t0 = time.time()
    cfg = C.cargar_configs("preparar_series", a.set, None, RAIZ_MOD, a.config)["datos"]
    csv = _ruta(a.csv or cfg["csv_transporte"], RAIZ_REPO)
    salida = _ruta(cfg["salida"], RAIZ_MOD)
    salida.mkdir(parents=True, exist_ok=True)

    print(f"Leyendo {csv} ...")
    df, st = agregar_csv(str(csv), cfg["umbral_atipico_pasajeros"])
    print(f"  {st['n_registros']:,} registros en {time.time() - t0:.0f}s")

    # --- días incompletos (nivel global) ---
    fechas = pd.date_range(df["fecha"].min(), df["fecha"].max(), freq="D")
    total = df.groupby("fecha")["despachos"].sum().reindex(fechas, fill_value=0.0)
    flag, _ = marcar_incompletos(total, cfg["umbral_incompleto"], cfg["ventana_mediana"], cfg["max_iter_incompletos"],
                                 cfg["min_periodos_mediana"])
    inc = list(flag[flag].index)
    print(f"Días marcados incompletos ({len(inc)}):")
    i = 0
    while i < len(inc):
        j = i
        while j + 1 < len(inc) and (inc[j + 1] - inc[j]).days == 1:
            j += 1
        if i == j:
            print(f"  {inc[i].date()}  registros: {int(total[inc[i]])}")
        else:
            print(f"  {inc[i].date()} a {inc[j].date()} ({j - i + 1} d)  registros: "
                  f"{int(total[inc[i]:inc[j]].min())}..{int(total[inc[i]:inc[j]].max())}")
        i = j + 1

    # --- selección de rutas ---
    df["ruta_id"] = df["origen"] + "-" + df["destino"]
    conf = df[~df["fecha"].isin(inc)]
    n_conf = int((~flag).sum())
    por_ruta = conf.groupby("ruta_id").agg(pasajeros_total=("pasajeros_crudo", "sum"),
                                           despachos_total=("despachos", "sum"))
    dias_pos = conf[conf["pasajeros_crudo"] > 0].groupby("ruta_id")["fecha"].nunique()
    por_ruta["frac_dias"] = dias_pos.reindex(por_ruta.index).fillna(0) / n_conf
    n_rutas_total = df["ruta_id"].nunique()
    elegibles = por_ruta[por_ruta["frac_dias"] >= cfg["criterio_rutas"]["min_frac_dias_con_pasajeros"]]
    elegibles = elegibles.drop(index=[r for r in cfg.get("excluir_rutas", []) if r in elegibles.index])
    elegidas = elegibles.sort_values("pasajeros_total", ascending=False).head(
        max(cfg["n_rutas"], cfg.get("n_rutas_entrenamiento", cfg["n_rutas"]))).index.tolist()
    evaluables = set(elegidas[:cfg["n_rutas"]])
    print(f"Rutas totales: {n_rutas_total}; elegibles (>=90% días con pasajeros): {len(elegibles)}")

    # --- contrato 1 ---
    sel = df[df["ruta_id"].isin(elegidas)].set_index(["ruta_id", "fecha"])
    idx = pd.MultiIndex.from_product([elegidas, fechas], names=["ruta_id", "fecha"])
    s = sel[["pasajeros_crudo", "despachos"]].reindex(idx, fill_value=0.0).reset_index()
    s["dia_incompleto"] = s["fecha"].map(flag).astype(bool)
    # Cortes de reporte POR RUTA (p. ej. Medellín→Rionegro reporta 0 desde mediados de mar-2026):
    # día con pasajeros < umbral_corte_ruta × mediana de los 28 días confiables previos de la ruta.
    # Una ruta con miles de pasajeros/día no cae a ~0 por demanda; se trata como dato faltante.
    u = cfg.get("umbral_corte_ruta", 0.15)
    s = s.sort_values(["ruta_id", "fecha"]).reset_index(drop=True)
    ref = (s["pasajeros_crudo"].where(~s["dia_incompleto"])
           .groupby(s["ruta_id"]).transform(lambda x: x.shift(1).rolling(cfg["ventana_corte_ruta"],
                                                    min_periods=cfg["min_periodos_corte_ruta"]).median()))
    corte = (~s["dia_incompleto"]) & ref.notna() & (s["pasajeros_crudo"] < u * ref)
    s["corte_ruta"] = corte
    s["dia_incompleto"] = s["dia_incompleto"] | corte
    ev = set(elegidas[:cfg["n_rutas"]]) if "n_rutas" in cfg else set()
    print(f"Cortes de reporte por ruta (umbral {u}): {int(corte.sum())} ruta-días en "
          f"{s.loc[corte, 'ruta_id'].nunique()} rutas; en rutas de evaluación: "
          f"{s.loc[corte & s['ruta_id'].isin(ev)].groupby('ruta_id')['fecha'].agg(['min', 'max', 'count']).to_string()}")
    s["pasajeros"] = s["pasajeros_crudo"].where(~s["dia_incompleto"], np.nan)
    s["despachos"] = s["despachos"].where(~s["dia_incompleto"], np.nan)
    s = s[["ruta_id", "fecha", "pasajeros", "despachos", "pasajeros_crudo", "dia_incompleto", "corte_ruta"]]
    s.to_parquet(salida / f"series_diarias{a.sufijo or ''}.parquet", index=False)

    # --- contrato 2 ---
    div = leer_divipola(_ruta(cfg["csv_divipola"], RAIZ_REPO))
    todas = set(df["ruta_id"].unique())
    filas = []
    for rid in elegidas:
        o, d = rid.split("-")
        r = por_ruta.loc[rid]
        reg = f"{d}-{o}"
        dist = np.nan
        if o in div.index and d in div.index:
            dist = float(haversine(div.loc[o, "lat"], div.loc[o, "lon"], div.loc[d, "lat"], div.loc[d, "lon"]))
        filas.append(dict(ruta_id=rid, origen=o, destino=d,
                          nombre_origen=div["nombre"].get(o, o), nombre_destino=div["nombre"].get(d, d),
                          dist_km=dist, pasajeros_total=float(r["pasajeros_total"]),
                          pasajeros_media_dia=float(r["pasajeros_total"] / n_conf),
                          pasajeros_por_despacho_media=float(r["pasajeros_total"] / r["despachos_total"]),
                          tiene_regreso=reg in todas, ruta_regreso_id=reg if reg in todas else None,
                          evaluar=rid in evaluables))
    rutas = pd.DataFrame(filas)
    rutas.to_parquet(salida / f"rutas{a.sufijo or ''}.parquet", index=False)

    # --- resumen ---
    resumen = dict(
        n_registros=st["n_registros"],
        variables=["TERMINAL", "MUNICIPIO_ORIGEN_RUTA", "MUNICIPIO_DESTINO_RUTA", "FECHA_DESPACHO", "PASAJEROS"],
        periodo=[str(fechas[0].date()), str(fechas[-1].date())],
        n_dias=len(fechas),
        n_rutas_total=int(n_rutas_total),
        n_rutas_elegibles=int(len(elegibles)),
        rutas_elegidas=elegidas,
        rutas_evaluacion=elegidas[:cfg["n_rutas"]],
        n_dias_incompletos=len(inc),
        dias_incompletos=[str(x.date()) for x in inc],
        n_despachos_cero_pasajeros=st["n_cero"],
        nota_ceros="Se cuentan como despacho (despachos +1) pero suman 0 pasajeros; no se eliminan.",
        n_pasajeros_nulos=st["n_nulos"],
        n_pasajeros_negativos=st["n_negativos"],
        umbral_atipico=cfg["umbral_atipico_pasajeros"],
        n_pasajeros_atipicos_gt_umbral=st["n_atipicos"],
        max_pasajeros_por_despacho=st["max_pasajeros"],
        nota_atipicos="Solo se cuentan y reportan; no se recortan.",
        umbral_incompleto=cfg["umbral_incompleto"],
    )
    json.dump(resumen, open(salida / f"resumen_datos{a.sufijo or ''}.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"Despachos con 0 pasajeros: {st['n_cero']:,}; PASAJEROS > {cfg['umbral_atipico_pasajeros']}: "
          f"{st['n_atipicos']:,} (máx {st['max_pasajeros']:.0f}); nulos: {st['n_nulos']}")
    pd.set_option("display.width", 200)
    print(rutas[rutas["evaluar"]][["ruta_id", "nombre_origen", "nombre_destino", "dist_km", "pasajeros_total",
                                   "pasajeros_media_dia", "tiene_regreso"]].to_string(index=False))
    print(f"(+ {int((~rutas['evaluar']).sum())} rutas adicionales solo de entrenamiento)")
    print(f"Listo en {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
