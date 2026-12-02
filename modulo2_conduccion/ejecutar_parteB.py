"""Orquestador del Módulo 2 (Parte B): Transfer Learning, Grad-CAM y Política de Alertas.

Uso:
  python modulo2_conduccion/ejecutar_parteB.py --demo        # < 2 min, no toca los resultados finales
  python modulo2_conduccion/ejecutar_parteB.py --completo    # experimento completo (~100 min en GPU)

Cualquier parámetro se cambia sin editar código con --set clave=valor (repetible) o con un
archivo --config otro.yaml. Los parámetros están documentados al inicio de cada config/*.yaml:
  python modulo2_conduccion/ejecutar_parteB.py --demo --set umbral=0.5 --set razon_recomendada=10
  python modulo2_conduccion/ejecutar_parteB.py --demo --set transfer.lr_head=0.003 --set transfer.dropout=0.4
  python modulo2_conduccion/ejecutar_parteB.py --demo --set max_epocas_final=4 --set n_semillas=2

Modo demo (--demo): salidas en resultados/demo, modelos/demo y figuras/demo (ignoradas por git).
  - Con imágenes en la máquina: 1 trial, 2 semillas, 1-2 épocas sobre un subconjunto de imágenes.
  - Sin imágenes: se entrena la cabeza densa del Transfer sobre las características ResNet18 guardadas
    (resultados/features_resnet18.npz); la CNN, los ejemplos y Grad-CAM usan lo ya guardado.
Las claves inválidas imprimen la lista de claves válidas.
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
    g.add_argument("--completo", action="store_true", help="Ejecución completa (según config/modelos.yaml)")
    ap.add_argument("--saltar-datos", action="store_true", help="No re-ejecutar preparar_datos.py si ya existe")
    ap.add_argument("--config", default=None, help="YAML con sobrescrituras")
    ap.add_argument("--set", action="append", default=[], metavar="clave=valor", help="Sobrescribe un parámetro (repetible)")
    args = ap.parse_args(argv)
    args.raiz = str(RAIZ_MOD)
    if not (args.demo or args.completo):
        ap.error("indica --demo o --completo")

    t0 = time.time()
    cfg = C.cfg_desde_args(args)          # valida las claves antes de lanzar nada
    com = C.args_reenvio(args)
    cm = cfg["modelos"]["comun"]
    modo = "imágenes" if cfg["_hay_imagenes"] and cm["modo_entrenamiento"] != "cabeza" else "cabeza (sin imágenes)"
    print(f"Parte B | {'DEMO' if args.demo else 'COMPLETO'} | entrenamiento: {modo} | trials={cm['n_trials']} "
          f"semillas={cm['n_semillas']} épocas(final)={cm['max_epocas_final']} | umbral={cfg['alertas']['alertas']['umbral']}")

    correr("arquitectura.py", *com)
    if not args.demo:
        proc_csv = RAIZ_MOD / "data" / "processed" / "particiones.csv"
        if not (args.saltar_datos and proc_csv.exists()):
            correr("preparar_datos.py", *com)
    correr("busqueda.py", "--familia", "ambas", *com)
    correr("semillas.py", "--familia", "ambas", *com)
    correr("evaluar.py", *com)
    correr("interpretabilidad.py", *com)
    correr("politica_alertas.py", *com)
    correr("figuras.py", *com)
    print(f"\nPipeline Módulo 2 Parte B completado en {(time.time() - t0)/60:.1f} min "
          f"({time.time() - t0:.0f} s).")


if __name__ == "__main__":
    main()
