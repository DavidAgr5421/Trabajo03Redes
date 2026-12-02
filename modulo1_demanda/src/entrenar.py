"""Entrenamiento de las redes (MLP / LSTM / GRU) con parada temprana + CLI.

Esquema de validacion interna (parada temprana) para un modelo con corte C (= primer origen del bloque):
  - Entrenamiento: origenes T con T+H <= C-30 (el objetivo completo termina 30 dias antes del corte).
  - Validacion interna: origenes con C-30 < T+H <= C (el objetivo cae en los ultimos 30 dias antes del corte).
  Ningun objetivo supera C. Los objetivos de la validacion interna se solapan parcialmente en el tiempo
  con los del final del entrenamiento (inevitable con horizonte 30); sirve solo para elegir la epoca.
  Los pesos finales son los de la mejor epoca (no se re-entrena incluyendo la validacion interna).
Perdida total = NLL ponderada (media por objetivo valido) + lambda * pinball_tau.
  - NLL ponderada: la NLL de cada objetivo (Poisson o NB) se divide por la escala s_r de su ruta
    (verosimilitud ponderada con peso 1/s_r). Con mu ~ s_r, el gradiente de la NLL respecto a la
    pre-activacion de la salida es ~ s_r * (1 - y/mu), que crece con el tamano de la ruta (miles de
    pasajeros -> gradientes y perdida enormes, Poisson inestable). Dividir por s_r lo deja O(1)
    (error relativo) y todas las rutas pesan parecido.
  - pinball calculado sobre y/escala y q/escala (misma razon).

Protocolo por bloque (robusto a la mala validacion interna de ene-2026, recien salida del hueco):
  - bloque validacion: parada temprana con la validacion interna de arriba; se guarda `mejor_epoca` y
    `mejor_paso` = (mejor_epoca+1) * pasos_por_epoca (pasos de gradiente hasta la mejor epoca).
  - bloque prueba: se reentrena con TODOS los ejemplos hasta el corte (T+H <= corte) un numero FIJO de
    pasos de gradiente = mejor_paso de la misma configuracion/semilla en validacion (`pasos_fijos`).
    Se usan pasos y no epocas porque en prueba hay mas ejemplos por epoca (mas datos): con el mismo
    numero de epocas se darian mas pasos que los que resultaron optimos; fijar los pasos mantiene el
    "presupuesto de optimizacion" elegido en validacion. No hay parada temprana en prueba.
  - `--corte` (modo demo/legado): un solo entrenamiento con parada temprana interna.

Uso:
  python modulo1_demanda/src/entrenar.py --modelo mlp|rnn --bloque validacion|prueba [--set k=v ...]
         [--salida modelos/nombre] [--corte YYYY-MM-DD] [--pasos_fijos N] [--mejor]
  (--mejor usa config/mejor_<familia>.yaml como base de la configuracion)
"""
import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import datos_red as dr  # noqa: E402
import modelos as mod  # noqa: E402
import perdidas as pe  # noqa: E402
import metricas as M  # noqa: E402
import particiones as P  # noqa: E402
import comun_parteB as C  # noqa: E402

BASE = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- configuracion
def cargar_cfg(modelo, sets=(), ruta_yaml=None):
    """Mezcla comun + seccion del modelo ('mlp'|'rnn') y aplica los overrides 'clave=valor' (validados)."""
    cfg = C.cargar_cfg_red(modelo, BASE)
    if ruta_yaml:
        y = C.leer_yaml(ruta_yaml)
        cfg = dict(y["comun"])
        cfg.update(y[modelo])
        cfg["tipo"] = modelo
    C.aplicar_sets_multi({"redes": cfg}, sets)
    return sincronizar_H(cfg, sets)


def sincronizar_H(cfg, sets=()):
    """H de la red = evaluacion.horizonte salvo que se fije H explícitamente (entonces deben coincidir)."""
    hz = int(P.cargar_config()["horizonte"])
    explicito = any(s.split("=", 1)[0].strip() == "H" for s in sets)
    if int(cfg["H"]) != hz:
        if explicito:
            sys.exit(f"ERROR: H={cfg['H']} no coincide con evaluacion.horizonte={hz}; cambie ambos "
                     f"(--set H={cfg['H']} --set horizonte={cfg['H']}).")
        cfg["H"] = hz
    return cfg


def etiqueta_modelo(cfg):
    return "mlp" if cfg["tipo"] == "mlp" else cfg["cell"]


def fijar_semillas(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def elegir_dispositivo(d):
    if d == "auto":
        d = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(d)


# ----------------------------------------------------------------------------- perdida y bucles
def perdida_total(salida, y, esc, cfg, reduccion="media"):
    """Devuelve (total, nll, pinball). Con reduccion='suma' devuelve sumas (para promediar por epoca)."""
    mu, q, alpha = salida
    mask = (~torch.isnan(y)).float()
    if cfg["perdida"] == "negbin":
        nll = pe.nll_negbin(y, mu, alpha, mask, "ninguna")
    else:
        nll = pe.nll_poisson(y, mu, mask, "ninguna")
    pond = cfg.get("ponderar_escala", True)
    esc = esc if pond else torch.ones_like(esc)
    nll = nll / esc  # verosimilitud ponderada por 1/escala de ruta
    nll = nll.sum() if reduccion == "suma" else nll.sum() / mask.sum().clamp_min(1.0)
    pin = pe.pinball(y / esc, q / esc, cfg["tau"], mask, reduccion)
    return nll + cfg["lambda_cuantil"] * pin, nll, pin


@torch.no_grad()
def _perdida_conjunto(modelo, datos, cfg, dev, bs=None):
    bs = bs or int(cfg.get("batch_eval", 4096))
    modelo.eval()
    n = len(datos)
    tot = nv = 0.0
    for i in range(0, n, bs):
        idx = torch.arange(i, min(i + bs, n), device=dev)
        xp, xf, r, esc, y = datos.lote(idx, dev)
        t, _, _ = perdida_total(modelo(xp, xf, r, esc), y, esc, cfg, "suma")
        tot += float(t)
        nv += float((~torch.isnan(y)).sum())
    return tot / max(nv, 1.0)


def dividir_train_val(panel, L, fecha_corte):
    """Ver docstring del modulo: (train, val) para la parada temprana."""
    H = panel.H
    c = pd.Timestamp(fecha_corte)
    c30 = c - pd.Timedelta(days=H)
    tr = dr.ejemplos_entrenamiento(panel, L, c30)
    va = dr.ejemplos_entrenamiento(panel, L, c, objetivo_despues_de=c30)
    return tr, va


def entrenar(cfg, datos_train, datos_val=None, verbose=True, pasos_fijos=None):
    """Entrena una red. Dos modos:
      - parada temprana (datos_val dado, pasos_fijos None): pierde de validacion NLL/n_validos + lambda*pinball,
        restaura los mejores pesos. info incluye mejor_epoca, mejor_paso y pasos_por_epoca.
      - pasos fijos (pasos_fijos=N): exactamente N pasos de gradiente sobre datos_train, sin validacion;
        se queda con los ultimos pesos.
    Devuelve (modelo, info) con info = {historial, mejor_epoca, mejor_paso, pasos_por_epoca, n_parametros,
    tiempo_s, n_train, n_val}."""
    t0 = time.time()
    fijar_semillas(cfg["semilla"])
    dev = elegir_dispositivo(cfg["dispositivo"])
    panel = datos_train.panel
    modelo = mod.crear_modelo(cfg, panel.n_rutas, panel.dims).to(dev)
    if cfg["optimizador"] == "sgd":
        opt = torch.optim.SGD(modelo.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                              momentum=cfg.get("momentum", 0.9))
    else:
        Opt = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[cfg["optimizador"]]
        opt = Opt(modelo.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    n, bs = len(datos_train), cfg["batch_size"]
    ppe = -(-n // bs)  # pasos por epoca
    hist, mejor, mejor_ep, mejor_estado, sin_mejora = [], float("inf"), -1, None, 0
    pasos = 0
    max_ep = cfg["max_epocas"] if pasos_fijos is None else -(-int(pasos_fijos) // ppe)
    for ep in range(max_ep):
        modelo.train()
        perm = torch.randperm(n, device=dev)
        s = nv = 0.0
        for i in range(0, n, bs):
            if pasos_fijos is not None and pasos >= pasos_fijos:
                break
            xp, xf, r, esc, y = datos_train.lote(perm[i:i + bs], dev)
            tot, _, _ = perdida_total(modelo(xp, xf, r, esc), y, esc, cfg)
            opt.zero_grad(set_to_none=True)
            tot.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), cfg.get("clip_grad", 5.0))
            opt.step()
            pasos += 1
            k = float((~torch.isnan(y)).sum())
            s += float(tot) * k
            nv += k
        tr_loss = s / max(nv, 1.0)  # media sobre la epoca (con dropout activo)
        fila = {"epoca": ep, "train_loss": tr_loss, "pasos": pasos}
        if pasos_fijos is None:
            va_loss = _perdida_conjunto(modelo, datos_val, cfg, dev)
            fila["val_loss"] = va_loss
            if np.isfinite(va_loss) and va_loss < mejor - cfg.get("min_delta", 1e-6):
                mejor, mejor_ep, sin_mejora = va_loss, ep, 0
                mejor_estado = copy.deepcopy(modelo.state_dict())
            else:
                sin_mejora += 1
        hist.append(fila)
        if verbose:
            print(f"  ep {ep:3d}  train {tr_loss:.4f}  val {fila.get('val_loss', float('nan')):.4f}  "
                  f"mejor ep {mejor_ep}", flush=True)
        if pasos_fijos is None and sin_mejora >= cfg["paciencia"]:
            break
    if pasos_fijos is None:
        if mejor_estado is not None:
            modelo.load_state_dict(mejor_estado)
        else:
            mejor_ep = 0
    info = {"historial": hist, "mejor_epoca": mejor_ep if pasos_fijos is None else None,
            "mejor_val_loss": mejor if pasos_fijos is None else None,
            "mejor_paso": (mejor_ep + 1) * ppe if pasos_fijos is None else int(pasos_fijos),
            "pasos_por_epoca": ppe, "n_parametros": mod.contar_parametros(modelo),
            "tiempo_s": time.time() - t0, "n_train": n, "n_val": len(datos_val) if datos_val is not None else 0}
    return modelo, info


def construir(cfg, series, rev, corte):
    return dr.construir_panel(series, corte, H=cfg["H"], rutas_evaluar=rev,
                              rutas_entrenamiento=cfg["rutas_entrenamiento"],
                              lags_imputacion=cfg.get("lags_imputacion", dr.N_LAGS_IMPUTACION),
                              escala_minima=cfg.get("escala_minima", 1.0))


def entrenar_validacion(cfg, series, rev, origenes_val, verbose=False):
    """Bloque validacion: parada temprana interna. Devuelve (modelo, info, panel)."""
    corte = pd.Timestamp(origenes_val.min())
    panel = construir(cfg, series, rev, corte)
    tr, va = dividir_train_val(panel, cfg["L"], corte)
    modelo, info = entrenar(cfg, tr, va, verbose=verbose)
    return modelo, info, panel


def entrenar_prueba(cfg, series, rev, origenes_pru, pasos, verbose=False):
    """Bloque prueba: todos los ejemplos con T+H <= corte, `pasos` pasos de gradiente fijos."""
    corte = pd.Timestamp(origenes_pru.min())
    panel = construir(cfg, series, rev, corte)
    tr = dr.ejemplos_entrenamiento(panel, cfg["L"], corte)
    modelo, info = entrenar(cfg, tr, None, verbose=verbose, pasos_fijos=pasos)
    return modelo, info, panel


def escalas_mase(series, corte):
    """Escala MASE por ruta (MAE in-sample del naive estacional hasta el corte), como en referencias.py."""
    r, f, Y = P.matriz_pasajeros(series)
    t0 = int(f.get_loc(pd.Timestamp(corte)))
    return pd.Series(M.escala_naive(Y[:, :t0 + 1]), index=r)


def metricas_pred(pred, escalas, tau=0.9):
    """Filas TODAS por bloque de horizonte: DataFrame [bloque, MAE, RMSE, MASE, pinball, cobertura]."""
    m = M.resumen_por_horizonte(pred, escalas, None, tau)
    m = m[m["ruta_id"] == "TODAS"]
    return m[["bloque", "n", "MAE", "RMSE", "MASE", "pinball", "cobertura"]].reset_index(drop=True)


def cargar_mejor(familia, ruta=None):
    """Configuracion guardada por busqueda.py (config/mejor_<familia>.yaml o `ruta`), completada con los
    valores de config/redes.yaml para las claves que el archivo no trae."""
    return C.cargar_cfg_red(familia, BASE, mejor=True, ruta=ruta)


# ----------------------------------------------------------------------------- prediccion
@torch.no_grad()
def predecir(modelo, ejemplos, etiqueta="red", bs=4096):
    """DataFrame largo: modelo, ruta_id, origen, fecha, h, y, mu, q90 (una fila por ejemplo y h=1..H).
    `y` es NaN donde no hay objetivo confiable. La columna q90 guarda el cuantil tau del modelo."""
    modelo.eval()
    dev = next(modelo.parameters()).device
    mus, qs, ys = [], [], []
    for i in range(0, len(ejemplos), bs):
        idx = torch.arange(i, min(i + bs, len(ejemplos)), device=dev)
        xp, xf, r, esc, y = ejemplos.lote(idx, dev)
        mu, q, _ = modelo(xp, xf, r, esc)
        mus.append(mu.cpu().numpy())
        qs.append(q.cpu().numpy())
        ys.append(y.cpu().numpy())
    mu, q, y = (np.concatenate(a) for a in (mus, qs, ys))
    H, n = mu.shape[1], mu.shape[0]
    pan = ejemplos.panel
    orig = pan.fechas[ejemplos.t]
    h = np.tile(np.arange(1, H + 1), n)
    origen = np.repeat(orig.values, H)
    return pd.DataFrame({
        "modelo": etiqueta,
        "ruta_id": np.repeat(np.asarray(pan.rutas, dtype=object)[ejemplos.r], H),
        "origen": origen,
        "fecha": origen + h.astype("timedelta64[D]"),
        "h": h.astype(np.int16),
        "y": y.reshape(-1).astype(np.float64),
        "mu": mu.reshape(-1).astype(np.float64),
        "q90": q.reshape(-1).astype(np.float64),
    })


# ----------------------------------------------------------------------------- CLI
def rutas_evaluacion(ruta_series):
    """Ids con evaluar=True segun rutas.parquet (junto a series_diarias.parquet); None si no existe."""
    f = Path(ruta_series).with_name("rutas.parquet")
    if f.exists():
        r = pd.read_parquet(f)
        if "evaluar" in r:
            return list(r.loc[r["evaluar"], "ruta_id"])
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", choices=["mlp", "rnn"], required=True)
    ap.add_argument("--bloque", choices=["validacion", "prueba"], required=True)
    C.anadir_args_comunes(ap)
    ap.add_argument("--mejor", action="store_true", help="partir de config/mejor_<familia>.yaml")
    ap.add_argument("--salida", default=None, help="nombre/ruta de salida, p.ej. modelos/mlp_demo")
    ap.add_argument("--corte", default=None, help="modo legado: corte explicito con parada temprana interna")
    ap.add_argument("--pasos_fijos", type=int, default=None, help="bloque prueba: pasos de gradiente fijos")
    ap.add_argument("--datos", default=str(BASE / "data" / "processed" / "series_diarias.parquet"))
    ap.add_argument("--raiz", default=str(BASE), help="raiz donde escribir modelos/ y resultados/")
    a = ap.parse_args(argv)

    cfgs = C.cargar_configs("semillas" if a.mejor else "entrenar", a.set, a.modelo, BASE, a.config)
    cfg = sincronizar_H(cfgs["mejor" if a.mejor else "redes"], a.set)
    etq = etiqueta_modelo(cfg)
    nombre = (Path(a.salida).name if a.salida else f"{etq}_{a.bloque}") + (a.sufijo or "")
    raiz = Path(a.raiz)
    series = pd.read_parquet(a.datos)
    rev = rutas_evaluacion(a.datos)
    if a.corte:  # modo legado
        corte = pd.Timestamp(a.corte)
        panel0 = construir(cfg, series, rev, pd.Timestamp("2100-01-01"))
        n = len(panel0.fechas)
        ult = panel0.fechas[~np.isnan(panel0.Y[:, :n]).all(axis=0)].max()
        origenes = pd.date_range(corte, ult - pd.Timedelta(days=panel0.H), freq="7D")
        panel = construir(cfg, series, rev, corte)
        tr, va = dividir_train_val(panel, cfg["L"], corte)
        modelo, info = entrenar(cfg, tr, va)
    else:
        origenes = P.origenes(series, a.bloque)
        corte = origenes.min()
        if a.bloque == "validacion":
            modelo, info, panel = entrenar_validacion(cfg, series, rev, origenes, verbose=True)
        else:
            pasos = a.pasos_fijos
            if pasos is None:  # obtener los pasos de la misma configuracion/semilla en validacion
                _, iv, _ = entrenar_validacion(cfg, series, rev, P.origenes(series, "validacion", verbose=False))
                pasos = iv["mejor_paso"]
                print(f"pasos fijos para prueba (mejor epoca en validacion {iv['mejor_epoca']}): {pasos}")
            modelo, info, panel = entrenar_prueba(cfg, series, rev, origenes, pasos, verbose=True)
    print(f"{etq} | bloque {a.bloque} | corte {pd.Timestamp(corte).date()} | train {info['n_train']} "
          f"| origenes {len(origenes)} | rutas {panel.n_rutas} | {info['n_parametros']} parametros "
          f"| {info['tiempo_s']:.1f} s")

    (raiz / "modelos").mkdir(parents=True, exist_ok=True)
    (raiz / "resultados").mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": modelo.state_dict(), "cfg": cfg, "dims": panel.dims, "n_rutas": panel.n_rutas,
                "rutas": panel.rutas, "fecha_corte": str(pd.Timestamp(corte).date())},
               raiz / "modelos" / f"{nombre}.pt")
    meta = {"cfg": cfg, "corte": str(pd.Timestamp(corte).date()), "bloque": a.bloque, **info}
    with open(raiz / "modelos" / f"{nombre}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, default=str)
    pred = predecir(modelo, dr.ejemplos_en_origenes(panel, cfg["L"], origenes), etq)
    pred.to_parquet(raiz / "resultados" / f"pred_{nombre}_{a.bloque}.parquet", index=False)
    print("guardado:", raiz / "modelos" / f"{nombre}.pt", "|", raiz / "resultados" / f"pred_{nombre}_{a.bloque}.parquet")
    return modelo, info, pred


if __name__ == "__main__":
    main()
