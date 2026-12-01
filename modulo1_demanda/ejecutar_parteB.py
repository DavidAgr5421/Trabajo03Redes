"""Módulo 1 — Parte B: experimento completo o demostración con un solo comando.

    python modulo1_demanda/ejecutar_parteB.py --demo          # < 2 min: 3 semillas MLP + Q3 + figuras
    python modulo1_demanda/ejecutar_parteB.py --completo      # series, referencias, búsqueda, 30 semillas, Q3, figuras
    python modulo1_demanda/ejecutar_parteB.py --demo --set lr=0.003 --set dropout=0.4   # modificación en vivo

Los argumentos --set se pasan a semillas.py (sobreescriben config/mejor_<familia>.yaml) y los de
--ocupacion / --cuantil-col a valor_pronostico.py, de modo que nada exige editar el código.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

MOD = Path(__file__).resolve().parent
PY = sys.executable


def correr(*args):
    print(f"\n>>> {' '.join(str(a) for a in args)}", flush=True)
    t = time.time()
    subprocess.run([PY, *map(str, args)], check=True, cwd=MOD.parent)
    print(f"    ({time.time() - t:.0f} s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--demo", action="store_true")
    g.add_argument("--completo", action="store_true")
    ap.add_argument("--familia", default="mlp", choices=["mlp", "rnn"], help="familia para la demo")
    ap.add_argument("--n_trials", type=int, default=40)
    ap.add_argument("--n_semillas", type=int, default=30)
    ap.add_argument("--set", action="append", default=[], metavar="clave=valor")
    ap.add_argument("--ocupacion", type=float, default=None)
    ap.add_argument("--cuantil-col", default=None, dest="cuantil_col")
    a = ap.parse_args()
    t0 = time.time()
    src = MOD / "src"
    sets = [x for s in a.set for x in ("--set", s)]
    q3 = (["--ocupacion", a.ocupacion] if a.ocupacion else []) + (["--cuantil-col", a.cuantil_col] if a.cuantil_col else [])

    if a.demo:
        correr(src / "semillas.py", "--familia", a.familia, "--demo", *sets)
    else:
        if not (MOD / "data/processed/series_diarias.parquet").exists():
            correr(src / "preparar_series.py")
        correr(src / "referencias.py")
        for fam in ("mlp", "rnn"):
            correr(src / "busqueda.py", "--familia", fam, "--n_trials", a.n_trials)
        for fam in ("mlp", "rnn"):
            correr(src / "semillas.py", "--familia", fam, "--n_semillas", a.n_semillas, *sets)
        correr(src / "tabla_comparacion.py")
    correr(src / "valor_pronostico.py", *q3)
    correr(src / "figuras_parteB.py")
    correr(src / "figuras_parteB.py", "--solo", "pronostico", "--origen", "ultimo")
    print(f"\nTotal: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
