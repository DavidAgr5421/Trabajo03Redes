from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def command(args: list[str]) -> None:
    subprocess.run([sys.executable, *args], cwd=Path(__file__).resolve().parent, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Orquestador del proyecto Módulo 3")
    parser.add_argument("--mode", choices=["demo", "experimental", "report", "full"], default="full")
    parser.add_argument("--config", default="configs/final.json")
    args = parser.parse_args()
    project_dir = Path(__file__).resolve().parent
    config_path = project_dir / args.config
    if not config_path.exists():
        raise SystemExit(f"Configuración no encontrada: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))

    started = time.perf_counter()
    print(f"Configuración: {config_path}")
    print(f"Modo: {args.mode}")

    if args.mode in {"demo"}:
        command(["demo.py", "--config", args.config])
    elif args.mode in {"experimental", "full"}:
        command(["run_pipeline.py", "--config", args.config])
        command(["run_hyperparameter_search.py", "--config", args.config, "--epochs", str(config["neural"]["epochs"]), "--seed", str(config["seed"])])
        command([
            "run_seed_experiment.py",
            "--config",
            args.config,
            "--seeds",
            str(config["seed_experiment"]["count"]),
            "--epochs",
            str(config["neural"]["epochs"]),
            "--start-seed",
            str(config["seed_experiment"]["start_seed"]),
        ])
    if args.mode in {"report", "experimental", "full"}:
        command(["generate_report.py"])
    if args.mode in {"demo", "experimental", "report", "full"}:
        command(["-m", "unittest", "discover", "-s", "tests", "-v"])

    elapsed = time.perf_counter() - started
    log = {
        "mode": args.mode,
        "config": str(config_path),
        "elapsed_seconds": elapsed,
    }
    project_dir.joinpath("results").mkdir(parents=True, exist_ok=True)
    project_dir.joinpath("results", "orchestrator_log.json").write_text(
        json.dumps(log, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
