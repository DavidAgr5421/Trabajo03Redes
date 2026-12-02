"""Publica la aplicación en un Space de Hugging Face (SDK Docker) con un solo comando.

Requisito: haber iniciado sesión una vez con `hf auth login` (token con permiso de escritura).
Uso (desde la raíz del repositorio):
    python app/desplegar_hf.py --space transporte-redes
Sube solo los archivos que necesita la aplicación (ver app/DESPLIEGUE.md); los archivos grandes (.pt) se
suben con el almacenamiento de archivos grandes de Hugging Face sin pasos adicionales.
"""
import argparse
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

RAIZ = Path(__file__).resolve().parents[1]
PATRONES = [
    "app/*.py", "app/requirements_app.txt", "app/paginas/*.py", "app/config_app.yaml", "app/ejemplos/*",
    ".streamlit/config.toml",
    "modulo1_demanda/src/*.py", "modulo1_demanda/config/*.yaml",
    "modulo1_demanda/modelos/rnn_final.*", "modulo1_demanda/modelos/mlp_final.*",
    "modulo1_demanda/data/processed/series_diarias.parquet", "modulo1_demanda/data/processed/rutas.parquet",
    "modulo1_demanda/resultados/pred_rnn_semillas_prueba.parquet",
    "modulo1_demanda/resultados/pred_mlp_semillas_prueba.parquet",
    "modulo1_demanda/resultados/pred_referencias.parquet",
    "modulo1_demanda/resultados/tabla_comparacion_prueba.csv",
    "modulo2_conduccion/src/*.py", "modulo2_conduccion/config/*.yaml",
    "modulo2_conduccion/modelos/transfer_mejor.pt", "modulo2_conduccion/modelos/cnn_mejor.pt",
    "modulo2_conduccion/resultados/politica_alertas_umbrales.csv",
    "modulo3/src/*.py", "modulo3/configs/final.json", "modulo3/data/*.csv",
    "modulo3/results/models/content_ncf.pt",
]
EXCLUIR = ["**/__pycache__/**", "app/prueba_*.py", "app/desplegar_hf.py"]

CABECERA = """---
title: Transporte intermunicipal - Redes neuronales
emoji: 🚌
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 8501
pinned: false
---
Aplicación web del Trabajo 3 de Redes Neuronales y Algoritmos Bioinspirados (Universidad Nacional de Colombia):
pronóstico de demanda y dimensionamiento de flota, detección de conducción distractiva y recomendación de destinos.
Código y reporte técnico: https://github.com/DavidAgr5421/Trabajo03Redes
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space", default="transporte-redes", help="nombre del Space (se crea si no existe)")
    ap.add_argument("--privado", action="store_true")
    a = ap.parse_args()
    api = HfApi()
    usuario = api.whoami()["name"]
    repo_id = f"{usuario}/{a.space}"
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", private=a.privado, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "README.md").write_text(CABECERA, encoding="utf-8")
        shutil.copy(RAIZ / "app" / "Dockerfile", tmp / "Dockerfile")
        api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=tmp,
                          commit_message="Configuración del Space")
    api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=RAIZ, allow_patterns=PATRONES,
                      ignore_patterns=EXCLUIR, commit_message="Despliegue de la aplicación")
    print(f"Publicado: https://huggingface.co/spaces/{repo_id}")
    print(f"Aplicación: https://{usuario.lower()}-{a.space.lower()}.hf.space (la primera construcción tarda minutos)")


if __name__ == "__main__":
    main()
