"""Orquestador del Módulo 2 (Parte A): modelo de referencia y verificación de fuga.

Reutiliza las particiones (particiones.csv), el preprocesamiento y las predicciones de la
Parte B (pred_cnn/transfer_test_semillas.npz) para la comparación justa.

Uso:
  python modulo2_conduccion/ejecutar_parteA.py --demo        # < 1 min, no toca los resultados finales
  python modulo2_conduccion/ejecutar_parteA.py --completo
  python modulo2_conduccion/ejecutar_parteA.py --completo --recalcular   # re-extrae características (requiere imágenes)

Cualquier parámetro se cambia con --set clave=valor (repetible) o --config otro.yaml
(documentados en config/referencia.yaml y config/fuga.yaml):
  python modulo2_conduccion/ejecutar_parteA.py --demo --set C=0.5 --set tau=0.95

Si existe resultados/features_resnet18.npz no hace falta GPU ni el dataset. En --demo las salidas van a
resultados/demo y figuras/demo (ignoradas por git).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

RAIZ_MOD = Path(__file__).resolve().parent
SRC = RAIZ_MOD / "src"
PY = sys.executable
sys.path.insert(0, str(SRC))
import comun_m2 as C  # noqa: E402


def correr(script: str, *args):
    cmd = [PY, "-u", str(SRC / script), *map(str, args)]
    print(f"\n>>> {script} {' '.join(map(str, args))}", flush=True)
    t = time.time()
    subprocess.run(cmd, check=True)
    print(f"    ({time.time() - t:.0f} s)", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--demo", action="store_true", help="Demostración (< 2 min)")
    g.add_argument("--completo", action="store_true", help="Ejecución completa")
    ap.add_argument("--recalcular", action="store_true", help="Re-extraer las características de la ResNet18")
    ap.add_argument("--tau", default=None, help="Umbral de similitud coseno de la fuga ('auto' = calculado); equivale a --set tau=X")
    ap.add_argument("--config", default=None, help="YAML con sobrescrituras")
    ap.add_argument("--set", action="append", default=[], metavar="clave=valor", help="Sobrescribe un parámetro (repetible)")
    args = ap.parse_args(argv)
    args.raiz = str(RAIZ_MOD)
    if not (args.demo or args.completo):
        ap.error("indica --demo o --completo")
    if args.tau is not None:
        args.set = list(args.set) + (["fuga.tau_auto=true"] if str(args.tau).lower() == "auto" else [f"fuga.tau={args.tau}"])

    t0 = time.time()
    cfg = C.cfg_desde_args(args)          # valida las claves antes de lanzar nada
    com = C.args_reenvio(args)
    lr = cfg["referencia"]["logreg"]
    print(f"Parte A | {'DEMO' if args.demo else 'COMPLETO'} | C={lr['C']} bootstrap={lr['bootstrap']['n']} | "
          f"tau={'auto' if cfg['fuga']['tau_auto'] else cfg['fuga']['tau']}")
    extra = ["--recalcular"] if args.recalcular else []
    correr("referencia_logreg.py", *com, *extra)
    correr("verificar_fuga.py", *com)
    res = RAIZ_MOD / "resultados"
    hay = lambda n: (args.demo and (res / "demo" / n).exists()) or (res / n).exists()  # noqa: E731
    if hay("semillas_cnn.csv") and hay("semillas_transfer.csv"):
        correr("figuras_comparacion.py", *com)
    else:
        print("\n(Se omite figuras_comparacion.py: faltan semillas_cnn.csv o semillas_transfer.csv de la Parte B.)")
    print(f"\nPipeline Módulo 2 Parte A completado en {(time.time() - t0) / 60:.1f} min ({time.time() - t0:.0f} s).")


if __name__ == "__main__":
    main()
