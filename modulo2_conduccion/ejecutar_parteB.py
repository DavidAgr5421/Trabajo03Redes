"""Orquestador del Módulo 2 (Parte B): Transfer Learning, Grad-CAM y Política de Alertas.

Uso:
  python modulo2_conduccion/ejecutar_parteB.py --completo
  python modulo2_conduccion/ejecutar_parteB.py --demo
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

RAIZ_MOD = Path(__file__).resolve().parent
SRC = RAIZ_MOD / "src"
PY = sys.executable


def correr(script: str, *args):
    cmd = [PY, "-u", str(SRC / script), *args]
    print(f"\n>>> Ejecutando: {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, check=True)
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="Ejecución rápida (3 trials, 3 semillas)")
    ap.add_argument("--completo", action="store_true", help="Ejecución completa (según config/modelos.yaml: 8 trials, 30 semillas)")
    ap.add_argument("--saltar-datos", action="store_true", help="No re-ejecutar preparar_datos.py si ya existe")
    args = ap.parse_args()

    t0 = time.time()
    proc_csv = RAIZ_MOD / "data" / "processed" / "particiones.csv"
    if not (args.saltar_datos and proc_csv.exists()):
        correr("preparar_datos.py")

    if args.demo:
        correr("busqueda.py", "--familia", "ambas", "--trials", "3")
        correr("semillas.py", "--familia", "ambas", "--n-semillas", "3")
    else:
        correr("busqueda.py", "--familia", "ambas")
        correr("semillas.py", "--familia", "ambas")

    correr("evaluar.py")
    correr("interpretabilidad.py")
    correr("politica_alertas.py")
    correr("figuras.py")
    print(f"\nPipeline Módulo 2 Parte B completado en {(time.time() - t0)/60:.1f} min.")


if __name__ == "__main__":
    main()
