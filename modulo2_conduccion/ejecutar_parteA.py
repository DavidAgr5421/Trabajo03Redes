"""Orquestador del Módulo 2 (Parte A): modelo de referencia y verificación de fuga.

Reutiliza las particiones (particiones.csv), el preprocesamiento y las predicciones de la
Parte B (pred_cnn/transfer_test_semillas.npz) para la comparación justa.

Uso:
  python modulo2_conduccion/ejecutar_parteA.py --completo
  python modulo2_conduccion/ejecutar_parteA.py --demo
  python modulo2_conduccion/ejecutar_parteA.py --completo --recalcular   # re-extrae características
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
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="Ejecución rápida (menos valores de C y remuestreos)")
    ap.add_argument("--completo", action="store_true", help="Ejecución completa")
    ap.add_argument("--recalcular", action="store_true", help="Re-extraer las características de la ResNet18")
    ap.add_argument("--tau", type=float, default=None, help="Umbral de similitud coseno (por defecto, automático)")
    args = ap.parse_args()

    t0 = time.time()
    extra = ["--recalcular"] if args.recalcular else []
    correr("referencia_logreg.py", *(["--demo"] if args.demo else []), *extra)
    correr("verificar_fuga.py", *(["--tau", str(args.tau)] if args.tau is not None else []))
    print(f"\nPipeline Módulo 2 Parte A completado en {(time.time() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    main()
