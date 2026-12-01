"""Orquestador del Módulo 2 (Parte A): modelo de referencia y verificación de fuga.

Reutiliza las particiones (particiones.csv), el preprocesamiento y las predicciones de la
Parte B (pred_cnn/transfer_test_semillas.npz) para la comparación justa.

Uso:
  python modulo2_conduccion/ejecutar_parteA.py --completo
  python modulo2_conduccion/ejecutar_parteA.py --demo
  python modulo2_conduccion/ejecutar_parteA.py --completo --recalcular   # re-extrae características
Si existe resultados/features_resnet18.npz no hace falta GPU ni el dataset. Las figuras descriptivas
que sí necesitan las imágenes se generan aparte: python modulo2_conduccion/src/figuras_parteA.py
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
    ap.add_argument("--tau", default="0.90", help="Umbral de similitud coseno para la verificación de fuga ('auto' = calculado)")
    args = ap.parse_args()

    t0 = time.time()
    extra = ["--recalcular"] if args.recalcular else []
    correr("referencia_logreg.py", *(["--demo"] if args.demo else []), *extra)
    correr("verificar_fuga.py", "--tau", str(args.tau))
    res = RAIZ_MOD / "resultados"
    if (res / "semillas_cnn.csv").exists() and (res / "semillas_transfer.csv").exists():
        correr("figuras_comparacion.py")
    else:
        print("\n(Se omite figuras_comparacion.py: faltan semillas_cnn.csv o semillas_transfer.csv de la Parte B.)")
    print(f"\nPipeline Módulo 2 Parte A completado en {(time.time() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    main()
