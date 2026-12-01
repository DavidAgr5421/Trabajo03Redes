# Trabajo 3 — Redes neuronales para series de tiempo, imágenes y recomendación

Sistema integrado para una empresa de transporte intermunicipal: pronóstico de demanda y planeación de
la operación (Módulo 1), clasificación de conducción distractiva (Módulo 2) y recomendación de destinos
(Módulo 3). Curso Redes neuronales y algoritmos bioinspirados, Universidad Nacional de Colombia, 2026-02.

## Instalación

```bash
python -m venv .venv            # Python 3.12
.venv\Scripts\activate           # Windows  (Linux/macOS: source .venv/bin/activate)
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124   # o la rueda CPU
pip install -r requirements.txt
```

## Aplicación web y reporte técnico

| Comando | Qué hace |
|---|---|
| `python ejecutar_app.py` | levanta la aplicación (http://localhost:8501) con los tres módulos y los modelos guardados, sin reentrenar ni usar GPU |
| `python reporte/construir_blog.py` | regenera el reporte técnico (`reporte/blog.md` → `docs/index.html`, publicado con GitHub Pages) |

Despliegue de la aplicación: `app/DESPLIEGUE.md`. Enlaces del reporte, el repositorio y los videos: `app/config_app.yaml`.

## Módulo 1 — Pronóstico de demanda (`modulo1_demanda/`)

Datos crudos (no versionados por tamaño, 768 MB): *Operación de pasajeros y despacho de vehículos en la
modalidad de transporte de pasajeros por carretera* (Superintendencia de Transporte, datos.gov.co) y
DIVIPOLA (DANE), ubicados en la carpeta padre del repositorio. Las series procesadas que usan los modelos
sí están versionadas en `modulo1_demanda/data/processed/`, así que los experimentos no requieren los crudos.

| Comando | Qué hace | Tiempo (RTX 3060) |
|---|---|---|
| `python modulo1_demanda/ejecutar_parteB.py --demo` | 3 semillas de la red final + Pregunta 3 + figuras | ~1 min |
| `python modulo1_demanda/ejecutar_parteB.py --demo --familia rnn --set lr=0.003` | modificación en vivo de un hiperparámetro | ~1 min |
| `python modulo1_demanda/ejecutar_parteB.py --completo` | referencias, búsqueda (40 trials × 2), 30 semillas × 2, Q3, figuras | ~35 min |
| `python modulo1_demanda/src/preparar_series.py` | regenera las series desde el CSV crudo | ~10 s |
| `python modulo1_demanda/src/valor_pronostico.py --ocupacion 0.9 --cuantil-col q90` | Pregunta 3 con otros parámetros | segundos |
| `python modulo1_demanda/src/descriptivo.py` | series, descomposición STL e hipótesis sobre la serie completa | ~3 s |
| `python modulo1_demanda/src/dimensionamiento.py --ocupacion 0.9` | Preguntas 1, 2 y 4: flota, conductores, sensibilidad y temporada alta | ~3 s |

Configuración (sin editar código): `modulo1_demanda/config/*.yaml` (`datos`, `evaluacion`, `redes`,
`mejor_mlp`, `mejor_rnn`, `operacion`). Semillas: búsqueda con sampler de semilla 0; redes finales con
semillas 0–29. Documentación: `modulo1_demanda/docs/` (fundamentación matemática y resultados de la Parte B)
y `modulo1_demanda/DISENO_PARTE_B.md` (contratos entre scripts).

Parte A: `Modulo 1A/redes_neuronales_trabajo_3.py` (exportado desde Colab; lee los CSV crudos desde
`/content/`, por lo que se ejecuta en Colab o ajustando `ruta_transporte` y `ruta_divipola`).

## Módulo 2 — Clasificación de conducción distractiva (`modulo2_conduccion/`)

Datos crudos (no versionados por tamaño, 2,55 GB): *Multi-Class Driver Behavior Image Dataset* (Afridi et al., 2024; Mendeley Data V1, DOI: `10.17632/mzb4b6dff3.1`), descargados en `modulo2_conduccion/data/raw/`. Las particiones deduplicadas (dHash + SHA-256, sin fuga) y el resumen se guardan en `modulo2_conduccion/data/processed/particiones.csv` y `resumen_datos.json`.

| Comando | Qué hace | Tiempo (RTX 4050) |
|---|---|---|
| `python modulo2_conduccion/ejecutar_parteB.py --demo --saltar-datos` | 3 trials + 3 semillas (ambas familias) + Grad-CAM + alertas + figuras | ~10 min |
| `python modulo2_conduccion/ejecutar_parteB.py --completo` | preparación de datos, búsqueda (8 trials × 2), 30 semillas × 2, Grad-CAM, alertas, figuras | ~104 min |
| `python modulo2_conduccion/ejecutar_parteB.py --completo --saltar-datos` | reentrena todo conservando `particiones.csv` (útil al integrar Parte A) | ~103 min |
| `python modulo2_conduccion/ejecutar_parteA.py --demo` | Parte A: referencia (regresión logística sobre características) y verificación de fuga | — |
| `python modulo2_conduccion/ejecutar_parteA.py --completo` | Parte A completa (no requiere GPU si existe `resultados/features_resnet18.npz`) | — |
| `python modulo2_conduccion/src/politica_alertas.py` | recalcula la Pregunta 1 (falsas alarmas vs. no detectadas) según `config/alertas.yaml` | segundos |
| `python modulo2_conduccion/src/interpretabilidad.py` | regenera los paneles Grad-CAM sobre los 10 aciertos y 10 errores | segundos |

Configuración (sin editar código): `modulo2_conduccion/config/*.yaml` (`datos`, `modelos`, `alertas`, `mejor_cnn`, `mejor_transfer`). Semillas: búsqueda Optuna TPE con semilla 0; modelos finales con semillas 0–29. Documentación: `modulo2_conduccion/docs/fundamentacion_parteB.md` y `modulo2_conduccion/docs/resultados_parteB.md`.

## Módulo 3 — Sistema de recomendación turística (`modulo3/`)

Instrucciones completas (datos, instalación y salidas) en `modulo3/README_MODULO3.md`. Los comandos se
ejecutan desde la carpeta del módulo:

| Comando (desde `modulo3/`) | Qué hace |
|---|---|
| `python run_project.py --mode demo --config configs/final.json` | demostración (< 2 min) |
| `python run_project.py --mode full --config configs/final.json` | pipeline, 30 semillas, reporte HTML/PDF y pruebas |
| `python run_project.py --mode report --config configs/final.json` | solo regenera el reporte desde resultados existentes |
