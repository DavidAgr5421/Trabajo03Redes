"""Orquestador del Módulo 3. Funciona desde la raíz del repositorio o desde modulo3/.

    python modulo3/run_project.py --mode demo --config modulo3/configs/final.json
    python modulo3/run_project.py --mode demo --set neural.embedding_dim=16 --set "k_values=[5,10]"

Los --set se validan aquí y se reenvían a cada script lanzado.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from src.config import add_config_arguments, config_from_args, overrides_to_argv, resolve_config_path  # noqa: E402


def command(args: list[str]) -> None:
    subprocess.run([sys.executable, *args], cwd=PROJECT_DIR, check=True)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Orquestador del proyecto Módulo 3")
    parser.add_argument("--mode", choices=["demo", "experimental", "report", "full"], default="full")
    parser.add_argument("--tests", action="store_true", help="en modo demo, ejecuta también las pruebas unitarias")
    add_config_arguments(parser)
    args = parser.parse_args()
    config_path = resolve_config_path(PROJECT_DIR, args.config)
    config = config_from_args(PROJECT_DIR, args)  # valida --config y --set antes de lanzar nada
    common = ["--config", str(config_path), *overrides_to_argv(args.overrides)]

    started = time.perf_counter()
    print(f"Configuración: {config_path}")
    print(f"Modo: {args.mode}")
    if args.overrides:
        print("Sobrescrituras: " + ", ".join(args.overrides))

    if args.mode == "demo":
        command(["demo.py", *common])
    elif args.mode in {"experimental", "full"}:
        command(["run_pipeline.py", *common])
        command(["run_hyperparameter_search.py", *common])
        command(["run_seed_experiment.py", *common])
    if args.mode in {"report", "experimental", "full"}:
        command(["generate_report.py", *common])
    if args.mode != "demo" or args.tests:
        command(["-m", "unittest", "discover", "-s", "tests", "-v"])

    elapsed = time.perf_counter() - started
    log = {"mode": args.mode, "config": str(config_path), "overrides": args.overrides, "elapsed_seconds": elapsed}
    # La demo no sobrescribe el log versionado de la corrida final: va a su propia carpeta.
    log_dir = PROJECT_DIR / (config["paths"]["demo"] if args.mode == "demo" else config["paths"]["results"])
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "orchestrator_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
