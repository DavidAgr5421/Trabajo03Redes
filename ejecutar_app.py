"""Lanza la aplicación web con un solo comando:  python ejecutar_app.py

Usa el mismo intérprete de Python con el que se ejecuta este script (debe tener streamlit instalado,
p. ej. el de .venv). Argumentos adicionales se pasan a streamlit (por ejemplo --server.port 8600).
"""
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent


def main() -> int:
    cmd = [sys.executable, "-m", "streamlit", "run", str(RAIZ / "app" / "app.py"), *sys.argv[1:]]
    try:
        return subprocess.call(cmd, cwd=RAIZ)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
