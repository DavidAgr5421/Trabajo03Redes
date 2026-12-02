"""Módulo 1: experimento completo o demostración con UN solo comando.

    python modulo1_demanda/ejecutar_parteB.py --demo          # < 2 min: Parte A rápida + red (3 semillas) + Q3 + figuras
    python modulo1_demanda/ejecutar_parteB.py --completo      # series, referencias, búsqueda, 30 semillas, Parte A, Q3, figuras
    python modulo1_demanda/ejecutar_parteB.py --demo --set lr=0.003 --set dropout=0.4   # modificación en vivo
    python modulo1_demanda/ejecutar_parteB.py --demo --familia rnn --set cell=gru --set tau=0.8
    python modulo1_demanda/ejecutar_parteB.py --demo --set ocupacion_objetivo=0.7 --set personal.ausentismo=0.1

Cualquier parámetro de config/*.yaml se cambia con --set clave=valor (repetible; claves anidadas con puntos; valor
interpretado como YAML). Cada --set se reenvía a TODOS los scripts de la ejecución cuyo espacio de claves lo contiene
(p. ej. `tau` llega a las referencias y a las redes; `lr` solo a las redes; `personal.ausentismo` a Q3 y flota); una
clave que ningún script acepta es un error con la lista de claves válidas. Las claves demo.* (config/demo.yaml) las
usa este script. Atajos: --ocupacion (= ocupacion_objetivo), --cuantil-col (= q3.cuantil_col).

La demo escribe SOLO archivos *_demo* (resultados/, modelos/ y resultados/figuras_demo/); no toca los finales.
Cada paso se puede lanzar por separado (python modulo1_demanda/src/<script>.py --help).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

MOD = Path(__file__).resolve().parent
sys.path.insert(0, str(MOD / "src"))
import comun_parteB as C  # noqa: E402

PY = sys.executable


def correr(script, args, tiempos):
    cmd = [PY, str(MOD / "src" / f"{script}.py"), *map(str, args)]
    print(f"\n>>> {script}.py {' '.join(str(a) for a in args)}", flush=True)
    t = time.time()
    subprocess.run(cmd, check=True, cwd=MOD.parent)
    tiempos.append((script, time.time() - t))
    print(f"    ({time.time() - t:.0f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--demo", action="store_true")
    g.add_argument("--completo", action="store_true")
    ap.add_argument("--familia", default="mlp", choices=["mlp", "rnn"], help="familia de la demo")
    ap.add_argument("--n_trials", type=int, default=None, help="completo: trials de la búsqueda (defecto busqueda.yaml)")
    ap.add_argument("--n_semillas", type=int, default=None, help="semillas (defecto: demo.yaml / evaluacion.yaml)")
    ap.add_argument("--busqueda", action="store_true", help="demo: añade una búsqueda corta (demo.n_trials)")
    ap.add_argument("--sin-figuras", action="store_true", dest="sin_figuras")
    ap.add_argument("--set", action="append", default=[], metavar="clave=valor",
                    help="sobrescribe cualquier parámetro de config/*.yaml (repetible; ver encabezado de cada yaml)")
    ap.add_argument("--ocupacion", type=float, default=None)
    ap.add_argument("--cuantil-col", default=None, dest="cuantil_col")
    a = ap.parse_args()
    t0 = time.time()
    sets = list(a.set)
    if a.ocupacion is not None:
        sets.append(f"ocupacion_objetivo={a.ocupacion}")
    if a.cuantil_col:
        sets.append(f"q3.cuantil_col={a.cuantil_col}")

    # claves demo.* : las usa este script
    demo_cfg = C.leer_yaml(MOD / "config" / "demo.yaml")
    propios = [s for s in sets if s.split("=", 1)[0].strip().startswith("demo.")]
    sets = [s for s in sets if s not in propios]
    if propios:
        C.aplicar_sets_multi({"demo": demo_cfg}, propios)
    demo = demo_cfg["demo"]
    S = demo["sufijo"] if a.demo else ""
    fam_demo = a.familia

    # ---- plan de pasos: (script, familia o None, argumentos fijos)
    pasos = []
    figdir = ["--figuras-dir", MOD / "resultados" / f"figuras{S}"] if a.demo else []
    pred = ["--pred-sufijo", S] if a.demo else []
    suf = ["--sufijo", S]
    if a.demo:
        fams = [fam_demo]
        pasos.append(("descriptivo", None, [*suf, *figdir]))
        if a.busqueda:
            pasos.append(("busqueda", fam_demo, ["--familia", fam_demo, "--demo",
                                                 *(["--n_trials", a.n_trials] if a.n_trials else [])]))
        cfg_mejor = ["--config", MOD / "resultados" / f"mejor_{fam_demo}{S}.yaml"] if a.busqueda else []
        pasos.append(("semillas", fam_demo, ["--familia", fam_demo, "--demo", *cfg_mejor,
                                             *(["--n_semillas", a.n_semillas] if a.n_semillas else [])]))
        pasos.append(("tabla_comparacion", None, [*pred, *suf]))
        pasos.append(("valor_pronostico", None, [*pred, *suf]))
        pasos.append(("dimensionamiento", None, [*pred, *suf, *figdir]))
        if not a.sin_figuras:
            figs = ["--solo", *demo["figuras"]]
            extra = [] if demo["por_ruta"] else ["--set", "por_ruta=false"]
            pasos.append(("figuras_parteB", None, [*pred, *suf, *figdir, *figs, *extra]))
    else:
        fams = ["mlp", "rnn"]
        if not (MOD / "data/processed/series_diarias.parquet").exists():
            pasos.append(("preparar_series", None, ["--sufijo", ""]))
        pasos.append(("referencias", None, ["--sufijo", ""]))
        for f in fams:
            pasos.append(("busqueda", f, ["--familia", f, "--sufijo", "", *(["--n_trials", a.n_trials] if a.n_trials else [])]))
        for f in fams:
            pasos.append(("semillas", f, ["--familia", f, "--sufijo", "", *(["--n_semillas", a.n_semillas] if a.n_semillas else [])]))
        pasos.append(("tabla_comparacion", None, ["--sufijo", ""]))
        pasos.append(("descriptivo", None, ["--sufijo", ""]))
        pasos.append(("valor_pronostico", None, ["--sufijo", ""]))
        pasos.append(("dimensionamiento", None, ["--sufijo", ""]))
        if not a.sin_figuras:
            pasos.append(("figuras_parteB", None, ["--sufijo", ""]))
            pasos.append(("figuras_parteB", None, ["--sufijo", "", "--solo", "pronostico", "--origen", "ultimo"]))

    # ---- reparto y validación de --set (antes de ejecutar nada)
    claves = {}
    for sc, fam, _ in pasos:
        if (sc, fam) not in claves:
            claves[(sc, fam)] = C.claves_script(sc, fam or "mlp")
    reparto = {}
    for st in sets:
        k = st.split("=", 1)[0].strip()
        dest = [t for t, cl in claves.items() if any(k == c or c.startswith(k + ".") or k.startswith(c + ".") for c in cl)]
        if not dest:
            validas = sorted(set().union(*claves.values()) | {f"demo.{x}" for x in demo})
            sys.exit(f"ERROR: la clave '{k}' no existe en ningún script de esta ejecución.\nClaves válidas:\n  "
                     + "\n  ".join(validas))
        for t in dest:
            reparto.setdefault(t, []).append(st)
    for (sc, fam), ss in reparto.items():  # valida tipos/valores antes de gastar tiempo
        C.cargar_configs(sc, ss, fam or "mlp", quiet=True)

    print(f"Modo {'DEMO' if a.demo else 'COMPLETO'}; --set: {sets or 'ninguno'}")
    if a.demo:  # evita mezclar con salidas *_demo* de la otra familia (ejecuciones anteriores)
        for f in ("mlp", "rnn"):
            if f != fam_demo:
                (MOD / "resultados" / f"pred_{f}_semillas_prueba{S}.parquet").unlink(missing_ok=True)
    tiempos = []
    for sc, fam, args in pasos:
        s_args = [x for s in reparto.get((sc, fam), []) for x in ("--set", s)]
        correr(sc, [*args, *s_args], tiempos)
    print("\nResumen de tiempos:")
    for sc, t in tiempos:
        print(f"  {sc:20s} {t:6.1f} s")
    print(f"\nTotal: {time.time() - t0:.0f} s")
    if a.demo:
        print(f"Salidas de la demo: resultados/*{S}*, modelos/*{S}*, resultados/figuras{S}/ (no se tocó ningún resultado final)")


if __name__ == "__main__":
    main()
