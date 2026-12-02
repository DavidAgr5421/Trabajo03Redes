"""Módulo 2 completo con un solo comando: Parte B (modelos, Grad-CAM, alertas) y Parte A (referencia y fuga).

  python modulo2_conduccion/ejecutar_modulo2.py --demo        # < 2 min en total; no toca resultados finales
  python modulo2_conduccion/ejecutar_modulo2.py --completo    # ~100 min en GPU
  python modulo2_conduccion/ejecutar_modulo2.py --demo --set umbral=0.5 --set C=0.5 --set transfer.dropout=0.4

--set clave=valor (repetible) y --config otro.yaml se reenvían a ambas partes (ver config/*.yaml).
"""
import argparse
import sys
import time
from pathlib import Path

RAIZ_MOD = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ_MOD))
import ejecutar_parteA as A  # noqa: E402
import ejecutar_parteB as B  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--demo", action="store_true")
    g.add_argument("--completo", action="store_true")
    ap.add_argument("--saltar-datos", action="store_true")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="clave=valor")
    args = ap.parse_args()
    if not (args.demo or args.completo):
        ap.error("indica --demo o --completo")
    modo = ["--demo"] if args.demo else ["--completo"]
    comun = modo + (["--config", args.config] if args.config else []) + [x for s in args.set for x in ("--set", s)]
    t0 = time.time()
    B.main(comun + (["--saltar-datos"] if args.saltar_datos else []))
    A.main(comun)
    print(f"\nMódulo 2 completado en {time.time() - t0:.0f} s.")


if __name__ == "__main__":
    main()
