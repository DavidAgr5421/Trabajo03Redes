"""Verificación de fuga de información entre particiones (Módulo 2, Parte A, tarea 3).

La partición actual agrupa con SHA-256 + dHash (distancia de Hamming <= 2). Eso NO prueba
por sí solo que no haya fuga: el SHA-256 siempre pasa (los duplicados exactos ya quedan en
el mismo clúster) y dHash es frágil ante volteos, rotaciones, recortes o cambios de brillo,
justo lo que trae el aumento de datos previo a la publicación del dataset.

Este script hace tres verificaciones independientes del agrupamiento:
  1. Similitud coseno de embeddings (ResNet18 congelada): para cada imagen de val/prueba, su
     vecino más cercano en entrenamiento, también con la imagen volteada horizontalmente.
  2. Distancia de Hamming mínima de dHash hacia entrenamiento, con umbrales mayores a 2.
  3. Sensibilidad: cuánto cambian las métricas de prueba al excluir las imágenes sospechosas.

Referencias para interpretar (calculadas con los mismos embeddings):
  - Similitud entre vecinos del MISMO clúster dHash (copias conocidas).
  - Similitud de cada imagen de entrenamiento con su vecino más cercano de OTRO clúster.

Salidas en resultados/: fuga_resumen.csv, fuga_pares_sospechosos.csv, fuga_sensibilidad.csv
y figuras/fuga_similitud.png (+ fuga_pares_top.png si las imágenes crudas están disponibles).

Parametros en config/fuga.yaml (tau, umbrales_similitud, umbrales_hamming, ...); se cambian con --set.
Uso: python modulo2_conduccion/src/verificar_fuga.py [--demo] [--tau 0.95 | --tau auto] [--set umbrales_hamming=[2,4]]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import caracteristicas as K  # noqa: E402
import comun_m2 as C  # noqa: E402

_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def normalizar(X: np.ndarray) -> np.ndarray:
    X = X.astype(np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True).clip(min=1e-12)


def vecino_mas_cercano(Q, R, grupos_q=None, grupos_r=None, bs=1024):
    """Similitud coseno máxima de cada fila de Q contra R (filas ya normalizadas).
    Si se dan grupos, se ignoran los elementos de R del mismo grupo que la consulta."""
    mejor = np.empty(len(Q), dtype=np.float32)
    arg = np.empty(len(Q), dtype=np.int64)
    for i in range(0, len(Q), bs):
        S = Q[i:i + bs] @ R.T
        if grupos_q is not None:
            S[grupos_q[i:i + bs, None] == grupos_r[None, :]] = -np.inf
        a = S.argmax(axis=1)
        arg[i:i + bs] = a
        mejor[i:i + bs] = S[np.arange(S.shape[0]), a]
    return mejor, arg


def similitud_intracluster(X, grupos, max_por_cluster=40, semilla=0):
    """Para cada imagen en un clúster de >=2, similitud con su vecino más cercano del clúster."""
    rng = np.random.default_rng(semilla)
    vals = []
    for _, idx in pd.Series(np.arange(len(grupos))).groupby(grupos).indices.items():
        if len(idx) < 2:
            continue
        if len(idx) > max_por_cluster:
            idx = rng.choice(idx, max_por_cluster, replace=False)
        S = X[idx] @ X[idx].T
        np.fill_diagonal(S, -np.inf)
        vals.extend(S.max(axis=1).tolist())
    return np.array(vals, dtype=np.float32)


def min_hamming(Q: np.ndarray, R: np.ndarray, bs=256) -> np.ndarray:
    """Distancia de Hamming mínima entre hashes uint64 de Q y de R."""
    out = np.empty(len(Q), dtype=np.int64)
    for i in range(0, len(Q), bs):
        x = Q[i:i + bs, None] ^ R[None, :]
        d = _LUT[x.view(np.uint8).reshape(x.shape[0], x.shape[1], 8)].sum(axis=2)
        out[i:i + bs] = d.min(axis=1)
    return out


def hashes_u64(df: pd.DataFrame) -> np.ndarray:
    return np.array([int(h, 16) for h in df["dhash_hex"]], dtype=np.uint64)


def adyacencia_por_numeracion(X, dfs, tau, max_dif=3):
    """Los archivos se llaman img_N.jpg. Si los números consecutivos corresponden a la misma
    sesión o a variantes de una misma foto, pares con N cercano deben ser muy parecidos y NO
    deberían quedar en particiones distintas. Devuelve un DataFrame con un par por fila."""
    todo = pd.concat([dfs[sp].assign(part_=sp, pos_=np.arange(len(dfs[sp]))) for sp in K.SPLITS],
                     ignore_index=True)
    todo["num_"] = pd.to_numeric(todo["ruta_rel"].str.extract(r"/img_(\d+)\.[A-Za-z]+$")[0], errors="coerce")
    todo["carp_"] = todo["ruta_rel"].str.extract(r"/([^/]+)/[^/]+$")[0]
    todo = todo.dropna(subset=["num_"]).sort_values(["carp_", "num_"]).reset_index(drop=True)
    if todo.empty:
        return pd.DataFrame()
    emb = np.vstack([X[sp] for sp in K.SPLITS])
    base = {sp: sum(len(dfs[s2]) for s2 in K.SPLITS[:K.SPLITS.index(sp)]) for sp in K.SPLITS}
    idx = np.array([base[r.part_] + r.pos_ for r in todo.itertuples()])
    a, b = todo.iloc[:-1].reset_index(drop=True), todo.iloc[1:].reset_index(drop=True)
    cerca = (a["carp_"] == b["carp_"]) & ((b["num_"] - a["num_"]) <= max_dif)
    a, b = a[cerca].reset_index(drop=True), b[cerca].reset_index(drop=True)
    ia, ib = idx[:-1][cerca.to_numpy()], idx[1:][cerca.to_numpy()]
    sim = (emb[ia] * emb[ib]).sum(axis=1)
    return pd.DataFrame({"ruta_a": a["ruta_rel"], "ruta_b": b["ruta_rel"], "particion_a": a["part_"],
                         "particion_b": b["part_"], "misma_particion": a["part_"] == b["part_"],
                         "mismo_cluster": a["cluster_id"] == b["cluster_id"], "similitud": sim})


def metricas_subconjunto(y, probs, mantener):
    accs, f1s = [], []
    for s in range(probs.shape[0]):
        p = probs[s].argmax(axis=1)[mantener]
        accs.append(accuracy_score(y[mantener], p))
        f1s.append(f1_score(y[mantener], p, average="macro", zero_division=0))
    return float(np.mean(accs)), float(np.mean(f1s))


def figura_similitud(ref_intra, ref_otro, sim_val, sim_test, tau, destino: Path, dpi=180):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    bins = np.linspace(0.0, 1.0, 101)
    for datos, etiqueta in [
        (ref_intra, "Vecino del mismo clúster dHash (copias conocidas)"),
        (ref_otro, "Entrenamiento → vecino de otro clúster"),
        (sim_val, "Validación → entrenamiento"),
        (sim_test, "Prueba → entrenamiento"),
    ]:
        ax.hist(datos, bins=bins, density=True, histtype="step", linewidth=1.6, label=etiqueta)
    ax.axvline(tau, color="red", linestyle="--", label=f"Umbral de sospecha τ = {tau:g}")
    ax.set_xlabel("Similitud coseno máxima (embeddings ResNet18)")
    ax.set_ylabel("Densidad")
    ax.set_title("Vecino más cercano entre particiones")
    ax.legend(fontsize=8)
    plt.tight_layout()
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=dpi)
    plt.close(fig)


def figura_pares(pares: pd.DataFrame, destino: Path, n=6, dpi=170):
    import matplotlib.pyplot as plt
    from PIL import Image, ImageOps

    pares = pares.sort_values("similitud", ascending=False).head(n)
    if pares.empty:
        return
    fig, axes = plt.subplots(2, len(pares), figsize=(3.2 * len(pares), 6.6), squeeze=False)
    try:
        for j, (_, r) in enumerate(pares.iterrows()):
            for i, (col, tit) in enumerate([("ruta_consulta", "Consulta"), ("ruta_train", "Entren.")]):
                with Image.open(C.RAIZ_REPO / r[col]) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB").resize((224, 224))
                if i == 0 and r["volteo"]:
                    im = ImageOps.mirror(im)
                axes[i, j].imshow(im)
                axes[i, j].axis("off")
                axes[i, j].set_title(
                    f"{tit}: {r['clase_consulta' if i == 0 else 'clase_train']}\n"
                    + (f"sim={r['similitud']:.3f}" + (" (volteada)" if r["volteo"] else "") if i == 0 else ""),
                    fontsize=8)
    except FileNotFoundError:
        print("  (imágenes crudas no disponibles: se omite fuga_pares_top.png)")
        plt.close(fig)
        return
    plt.tight_layout()
    fig.savefig(destino, dpi=dpi)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    C.agregar_args_cfg(ap)
    ap.add_argument("--tau", default=None,
                    help="Umbral de similitud coseno que marca sospecha (equivale a --set tau=X; 'auto' = percentil 5 "
                         "de la similitud entre copias conocidas del mismo cluster dHash, que suele ser demasiado bajo)")
    ap.add_argument("--recalcular", action="store_true")
    args = ap.parse_args()
    if args.tau is not None:
        args.set = list(args.set) + (["fuga.tau_auto=true"] if str(args.tau).lower() == "auto"
                                     else [f"fuga.tau={args.tau}"])
    cfg = C.cfg_desde_args(args)
    raiz, demo = Path(args.raiz), args.demo
    cfg_datos, fg = cfg["datos"], cfg["fuga"]
    res_dir = C.dir_salida(raiz, "resultados", demo)
    fig_dir = C.dir_salida(raiz, "figuras", demo)
    umbrales_sim, umbrales_ham = [float(t) for t in fg["umbrales_similitud"]], [int(h) for h in fg["umbrales_hamming"]]
    bs_sim, bs_ham, sem = int(fg["batch_similitud"]), int(fg["batch_hamming"]), int(fg["semilla"])

    d = K.cargar(cfg_datos, raiz, recalcular=args.recalcular, demo=demo, ext=cfg["referencia"]["extraccion"])
    # Las características de la ResNet (tras ReLU) son todas positivas: sin centrar, CUALQUIER par
    # de imágenes tiene coseno alto y el umbral no discrimina. Se centra con la media de entrenamiento.
    mu = d["X"]["train"].mean(axis=0, keepdims=True) if fg["centrar"] else 0.0
    X = {sp: normalizar(d["X"][sp] - mu) for sp in K.SPLITS}
    Xf = {sp: normalizar(d["Xf"][sp] - mu) for sp in ("val", "test")}
    dfs = d["df"]
    g_train = dfs["train"]["cluster_id"].to_numpy()

    # Referencias
    ref_intra = similitud_intracluster(X["train"], g_train, int(fg["max_por_cluster"]), sem)
    ref_otro, _ = vecino_mas_cercano(X["train"], X["train"], g_train, g_train, bs_sim)
    tau = float(np.percentile(ref_intra, float(fg["percentil_auto"]))) if fg["tau_auto"] else float(fg["tau"])
    print(f"Umbral de sospecha tau = {tau:.4f} "
          f"({'percentil %g de las copias conocidas' % fg['percentil_auto'] if fg['tau_auto'] else 'config/fuga.yaml o --set'})")

    filas, pares, sospechosa_test = [], [], None
    h_train = hashes_u64(dfs["train"])
    for sp in ("val", "test"):
        s_dir, a_dir = vecino_mas_cercano(X[sp], X["train"], bs=bs_sim)
        s_flip, a_flip = vecino_mas_cercano(Xf[sp], X["train"], bs=bs_sim)
        usa_flip = s_flip > s_dir
        s_max = np.where(usa_flip, s_flip, s_dir)
        a_max = np.where(usa_flip, a_flip, a_dir)
        ham = min_hamming(hashes_u64(dfs[sp]), h_train, bs_ham)

        fila = {"particion": sp, "n_imagenes": len(s_max),
                "sim_mediana": float(np.median(s_max)), "sim_p99": float(np.percentile(s_max, 99))}
        for t in umbrales_sim:
            fila[f"n_sim>={t:g}"] = int((s_max >= t).sum())
        fila["n_sim>=tau"] = int((s_max >= tau).sum())
        fila["frac_sim>=tau"] = float((s_max >= tau).mean())
        fila[f"n_sim>={tau:g}_solo_con_volteo"] = int(((s_max >= tau) & (s_dir < tau)).sum())
        for h in umbrales_ham:
            fila[f"n_hamming<={h}"] = int((ham <= h).sum())
        filas.append(fila)

        sosp = s_max >= tau
        if sp == "test":
            sospechosa_test = sosp
        for i in np.where(sosp)[0]:
            j = int(a_max[i])
            pares.append({
                "particion": sp, "ruta_consulta": dfs[sp].loc[i, "ruta_rel"],
                "clase_consulta": dfs[sp].loc[i, "clase"],
                "ruta_train": dfs["train"].loc[j, "ruta_rel"], "clase_train": dfs["train"].loc[j, "clase"],
                "similitud": float(s_max[i]), "volteo": bool(usa_flip[i]),
                "hamming_min": int(ham[i]),
            })
        if sp == "val":
            sim_val = s_max
        else:
            sim_test = s_max

    filas.append({"particion": "train→otro clúster (referencia)", "n_imagenes": len(ref_otro),
                  "n_sim>=tau": int((ref_otro >= tau).sum()), "frac_sim>=tau": float((ref_otro >= tau).mean()),
                  "sim_mediana": float(np.median(ref_otro)), "sim_p99": float(np.percentile(ref_otro, 99)),
                  **{f"n_sim>={t:g}": int((ref_otro >= t).sum()) for t in umbrales_sim}})
    filas.append({"particion": "mismo clúster dHash (copias conocidas)", "n_imagenes": len(ref_intra),
                  "sim_mediana": float(np.median(ref_intra)), "sim_p99": float(np.percentile(ref_intra, 99)),
                  "sim_p05": float(np.percentile(ref_intra, 5)),
                  **{f"n_sim>={t:g}": int((ref_intra >= t).sum()) for t in umbrales_sim}})
    frac_test = float((sim_test >= tau).mean())
    if frac_test > 0.5:
        print(f"\nAVISO: {100 * frac_test:.0f} % de prueba supera tau={tau:.3f}: el umbral no discrimina. "
              "Sube --tau o revisa las características.")
    resumen = pd.DataFrame(filas)
    resumen.to_csv(res_dir / "fuga_resumen.csv", index=False)
    df_pares = pd.DataFrame(pares)
    df_pares.to_csv(res_dir / "fuga_pares_sospechosos.csv", index=False)

    print("\n=== Resumen de fuga (similitud coseno de embeddings y Hamming de dHash) ===")
    print(resumen.round(4).to_string(index=False))
    if len(df_pares):
        n_dist = int((df_pares["clase_consulta"] != df_pares["clase_train"]).sum())
        print(f"\nPares sospechosos (sim >= {tau:g}): {len(df_pares)} "
              f"({n_dist} con clase distinta entre consulta y entrenamiento)")
    else:
        print(f"\nNinguna imagen de val/prueba supera sim >= {tau:g} con entrenamiento.")


    # Adyacencia por numeración de archivo (img_N.jpg)
    ady = adyacencia_por_numeracion(X, dfs, tau, int(fg["adyacencia_max_dif"]))
    if len(ady):
        ady.to_csv(res_dir / "fuga_adyacencia.csv", index=False)
        cruz = ady[~ady["misma_particion"]]
        print("\n=== Pares con numeración consecutiva (img_N, diferencia <= 3) ===")
        print(f"Pares: {len(ady)} | en particiones distintas: {len(cruz)} ({100 * len(cruz) / len(ady):.1f} %)")
        print(f"Similitud mediana: misma partición={ady.loc[ady.misma_particion, 'similitud'].median():.3f} | "
              f"particiones distintas={cruz['similitud'].median():.3f}")
        rng_b = np.random.default_rng(sem)
        todos = np.vstack([X[sp] for sp in K.SPLITS])
        n_al = int(fg["n_pares_aleatorios"])
        ia_r, ib_r = rng_b.integers(0, len(todos), n_al), rng_b.integers(0, len(todos), n_al)
        print(f"Similitud mediana de pares ALEATORIOS (línea base): {np.median((todos[ia_r] * todos[ib_r]).sum(axis=1)):.3f}")
        print(f"Pares en particiones distintas con sim >= {tau:g}: {int((cruz['similitud'] >= tau).sum())}")
    else:
        print("\n(No se encontraron nombres img_N.jpg: se omite la verificación por numeración.)")

    # Sensibilidad: métricas de prueba sin las imágenes sospechosas
    y_te = dfs["test"]["clase_idx"].to_numpy()
    mantener = ~sospechosa_test
    sens = []
    for fam in ("cnn", "transfer", "logreg"):
        p = C.ruta_entrada(raiz, "resultados", f"pred_{fam}_test_semillas.npz", demo)
        if not p.exists():
            continue
        z = np.load(p)
        if not np.array_equal(z["y_true"], y_te):
            print(f"  AVISO: el orden de prueba de {p.name} no coincide con particiones.csv; se omite.")
            continue
        a_all, f_all = metricas_subconjunto(y_te, z["probs"], np.ones(len(y_te), bool))
        a_fil, f_fil = metricas_subconjunto(y_te, z["probs"], mantener)
        sens.append({"familia": fam, "n_prueba": len(y_te), "n_excluidas": int((~mantener).sum()),
                     "acc_completa": a_all, "acc_sin_sospechosas": a_fil,
                     "f1_macro_completa": f_all, "f1_macro_sin_sospechosas": f_fil})
    if sens:
        df_sens = pd.DataFrame(sens)
        df_sens.to_csv(res_dir / "fuga_sensibilidad.csv", index=False)
        print("\n=== Sensibilidad: prueba completa vs. sin imágenes sospechosas (media entre semillas) ===")
        print(df_sens.round(4).to_string(index=False))

    figura_similitud(ref_intra, ref_otro, sim_val, sim_test, tau, fig_dir / "fuga_similitud.png", int(fg["dpi_similitud"]))
    if len(df_pares):
        figura_pares(df_pares[df_pares["particion"] == "test"], fig_dir / "fuga_pares_top.png",
                     int(fg["n_pares_figura"]), int(fg["dpi_pares"]))
    print(f"\nFiguras en {fig_dir}")


if __name__ == "__main__":
    main()
