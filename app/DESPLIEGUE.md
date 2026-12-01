# Despliegue gratuito de la aplicación

La aplicación (Streamlit) usa los modelos ya entrenados: no reentrena, no usa GPU y no necesita los CSV crudos
(`Base_de_Datos_de_Transporte_doce_meses.csv`, `DIVIPOLA.csv`, imágenes de conducción). Todas las rutas de archivo
son relativas a la raíz del repositorio (se calculan con `Path(__file__)`).

## 0. Ejecución local (un solo comando)

```
.venv\Scripts\python.exe ejecutar_app.py
```

(Linux/macOS: `python ejecutar_app.py`). Abre `http://localhost:8501`. Los argumentos extra pasan a Streamlit, por
ejemplo `--server.port 8600`. Requiere las dependencias de `app/requirements_app.txt` (el entorno del proyecto ya las tiene).

## 1. Qué archivos necesita la app (≈ 50,4 MB en total)

| Carpeta | Archivos | Tamaño |
|---|---|---|
| `app/` | páginas, servicios, `config_app.yaml`, `ejemplos/` (los `prueba_*.py` son opcionales) | < 0,2 MB |
| `.streamlit/` | `config.toml` | ~0 |
| `modulo1_demanda/src/` | todo el código | 0,3 MB |
| `modulo1_demanda/config/` | `operacion.yaml` | ~0 |
| `modulo1_demanda/modelos/` | `rnn_final.pt/.json`, `mlp_final.pt/.json` | 1,9 MB |
| `modulo1_demanda/data/processed/` | `series_diarias.parquet`, `rutas.parquet` | 0,2 MB |
| `modulo1_demanda/resultados/` | `pred_rnn_semillas_prueba.parquet`, `pred_mlp_semillas_prueba.parquet`, `pred_referencias.parquet`, `tabla_comparacion_prueba.csv` | 1,3 MB |
| `modulo2_conduccion/src/` y `config/*.yaml` | código y configuración | 0,2 MB |
| `modulo2_conduccion/modelos/` | `transfer_mejor.pt` (**45,06 MB**), `cnn_mejor.pt` | 46,0 MB |
| `modulo2_conduccion/resultados/` | `politica_alertas_umbrales.csv` | ~0 |
| `modulo3/` | `src/`, `configs/final.json`, `data/*.csv` (4), `results/models/content_ncf.pt` | 0,7 MB |

Se comprobó que con **solo** estos archivos las cuatro páginas se ejecutan sin errores. El único archivo grande es
`transfer_mejor.pt` (45 MB): está bajo el límite de 100 MB de GitHub, pero **Hugging Face exige Git LFS/Xet para
archivos de más de 10 MB** (ver pasos).

Memoria: PyTorch CPU más los modelos ocupan unos cientos de MB en ejecución. Streamlit Community Cloud ofrece
~1 GB de RAM; Hugging Face Spaces gratuito, 16 GB.

## 2. Hugging Face Spaces (SDK Docker), recomendado

1. Cree una cuenta en <https://huggingface.co> y un token con permiso de escritura (Settings, Access Tokens).
2. **New Space**: nombre, p. ej. `transporte-redes`; **SDK: Docker**; plantilla *Blank*; hardware *CPU basic (gratis)*;
   *Public*; Create Space.
3. Clone el Space vacío y entre a la carpeta:
   ```
   git clone https://huggingface.co/spaces/<usuario>/transporte-redes
   cd transporte-redes
   git lfs install
   git lfs track "*.pt" "*.parquet"
   ```
4. Copie dentro del Space (misma estructura de carpetas que el repositorio) los archivos de la tabla anterior. Desde la
   raíz de este repositorio, en PowerShell (ajuste `$S` a la ruta del Space clonado):
   ```
   $S = "..\transporte-redes"
   robocopy app $S\app /E /XD __pycache__ /XF prueba_*.py
   robocopy .streamlit $S\.streamlit /E
   robocopy modulo1_demanda\src $S\modulo1_demanda\src /E /XD __pycache__
   robocopy modulo1_demanda\config $S\modulo1_demanda\config operacion.yaml
   robocopy modulo1_demanda\modelos $S\modulo1_demanda\modelos rnn_final.pt rnn_final.json mlp_final.pt mlp_final.json
   robocopy modulo1_demanda\data\processed $S\modulo1_demanda\data\processed series_diarias.parquet rutas.parquet
   robocopy modulo1_demanda\resultados $S\modulo1_demanda\resultados pred_rnn_semillas_prueba.parquet pred_mlp_semillas_prueba.parquet pred_referencias.parquet tabla_comparacion_prueba.csv
   robocopy modulo2_conduccion\src $S\modulo2_conduccion\src /E /XD __pycache__
   robocopy modulo2_conduccion\config $S\modulo2_conduccion\config *.yaml
   robocopy modulo2_conduccion\modelos $S\modulo2_conduccion\modelos transfer_mejor.pt cnn_mejor.pt
   robocopy modulo2_conduccion\resultados $S\modulo2_conduccion\resultados politica_alertas_umbrales.csv
   robocopy modulo3\src $S\modulo3\src /E /XD __pycache__
   robocopy modulo3\configs $S\modulo3\configs final.json
   robocopy modulo3\data $S\modulo3\data *.csv
   robocopy modulo3\results\models $S\modulo3\results\models content_ncf.pt
   copy app\Dockerfile $S\Dockerfile
   ```
   (robocopy devuelve códigos de 0 a 7 cuando todo salió bien.)
5. Cree `README.md` en la raíz del Space con esta cabecera (indica a Hugging Face cómo ejecutarlo):
   ```
   ---
   title: Transporte intermunicipal - Redes neuronales
   colorFrom: blue
   colorTo: gray
   sdk: docker
   app_port: 8501
   pinned: false
   ---
   Aplicación web del Trabajo 3 de Redes Neuronales (demanda, conducción distractiva y recomendación).
   ```
6. Publique:
   ```
   git add .
   git commit -m "Despliegue de la aplicación"
   git push
   ```
   (usuario: su usuario de Hugging Face; contraseña: el token del paso 1). La primera construcción tarda unos minutos
   (descarga de PyTorch CPU); el progreso aparece en la pestaña *Logs* del Space.
7. La app queda en `https://<usuario>-transporte-redes.hf.space`. Si la subida de imágenes falla con error 403, verifique
   que el `Dockerfile` conserva `--server.enableXsrfProtection=false --server.enableCORS=false` (ya incluidos).

Variante: en lugar de Docker puede elegir **SDK: Streamlit**; entonces el `README.md` lleva `sdk: streamlit`,
`app_file: app/app.py` y `python_version: 3.12`, y las dependencias van en un `requirements.txt` **en la raíz** del Space
(copie `app/requirements_app.txt`, que ya incluye la línea `--extra-index-url https://download.pytorch.org/whl/cpu`).

## 3. Streamlit Community Cloud

1. El repositorio debe estar en GitHub y ser público (o dar acceso a Streamlit). Verifique que los `.pt` y `.parquet`
   listados arriba estén versionados (el `.gitignore` actual no los excluye).
2. **Dependencias:** el `requirements.txt` de la raíz es el del entrenamiento (PyTorch con CUDA, optuna, statsmodels...) y
   **no sirve** aquí. Streamlit Cloud busca el archivo de dependencias primero junto al archivo principal, por eso se
   incluye `app/requirements.txt`, copia idéntica de `app/requirements_app.txt`. Si modifica uno, copie el cambio al otro.
3. Entre a <https://share.streamlit.io>, inicie sesión con GitHub y pulse **Create app**, *Deploy a public app from GitHub*.
4. Complete: *Repository* `DavidAgr5421/Trabajo03Redes`, *Branch* `main`, *Main file path* `app/app.py`.
5. En **Advanced settings** elija **Python 3.12** y pulse **Deploy**. La primera instalación (PyTorch CPU) tarda varios
   minutos.
6. La URL queda del tipo `https://<nombre>.streamlit.app`.

Límites: ~1 GB de RAM (ajustado con PyTorch y los modelos; si la app se reinicia por memoria, use Hugging Face) y
suspensión tras días sin visitas (se reactiva con un clic).

## 4. Imágenes de ejemplo (opcional)

La carpeta `app/ejemplos/` está vacía porque el repositorio no incluye las fotos originales. Cualquier `.jpg` o `.png`
que se coloque allí aparece automáticamente en la pestaña «Usar una imagen de ejemplo» de la página de conducción.

## 5. Videos

Complete `app/config_app.yaml` (`video_promocional` y la lista `videos_contribucion`); mientras estén vacíos, la página
de inicio muestra «próximamente».
