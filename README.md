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

- Aplicación publicada: https://trabajo03redes.streamlit.app/
- Reporte técnico (blog): https://davidagr5421.github.io/Trabajo03Redes/
- Video promocional: https://www.youtube.com/watch?v=qy8Bsc3cl_0
- Videos de contribución individual:
  - Santiago Álvarez Martínez (Módulo 1, Parte A): https://youtu.be/Wx5M-04pLWg
  - David Agudelo Arboleda (Módulo 1, Parte B): https://youtu.be/FGGqWwkjJbM
  - Sara Osorio Piñerez (Módulo 2, Parte A): https://youtu.be/5AFVI1kEhQE
  - Daniel Felipe López Zapata (Módulo 2, Parte B): https://youtu.be/nlbVFjg-VMI
  - Alejandro Agudelo Anaya (Módulo 3): https://youtu.be/cQcQLPCz5M4

| Comando | Qué hace |
|---|---|
| `python ejecutar_app.py` | levanta la aplicación (http://localhost:8501) con los tres módulos y los modelos guardados, sin reentrenar ni usar GPU |
| `python reporte/construir_blog.py` | regenera el reporte técnico (`reporte/blog.md` → `docs/index.html`, publicado con GitHub Pages) |

Despliegue de la aplicación: `app/DESPLIEGUE.md`. Enlaces del reporte, el repositorio y los videos: `app/config_app.yaml`.

## Módulo 1 — Pronóstico de demanda (`modulo1_demanda/`)

Datos crudos versionados en `datos_crudos/`: *Operación de pasajeros y despacho de vehículos en la
modalidad de transporte de pasajeros por carretera* (Superintendencia de Transporte,
https://www.datos.gov.co/d/eh75-8ah6; 11 614 572 registros, 733 MB, guardado comprimido con zstd en 33 MB y
leído directamente por `preparar_series.py`) y DIVIPOLA (DANE). Las series procesadas que usan los modelos
también están versionadas en `modulo1_demanda/data/processed/`, así que ningún experimento depende de internet.

| Comando | Qué hace | Tiempo (RTX 3060) |
|---|---|---|
| `python modulo1_demanda/ejecutar_parteB.py --demo` | Parte A rápida + 3 semillas de la red (6 épocas) + tabla + Pregunta 3 + flota + figuras; escribe solo `*_demo*` | ~50 s |
| `python modulo1_demanda/ejecutar_parteB.py --demo --familia rnn --set lr=0.003` | modificación en vivo de cualquier parámetro | ~1 min |
| `python modulo1_demanda/ejecutar_parteB.py --completo` | series (si faltan), referencias, búsqueda (40 trials × 2), 30 semillas × 2, tabla, Parte A, Q3, flota, figuras | ~35 min |
| `python modulo1_demanda/src/preparar_series.py` | regenera las series desde el CSV crudo | ~10 s |
| `python modulo1_demanda/src/referencias.py` | naive estacional y regresión Poisson (con su mini-búsqueda) | ~40 s |
| `python modulo1_demanda/src/busqueda.py --familia mlp --n_trials 40` | búsqueda Optuna (espacio en `config/busqueda.yaml`); reescribe `config/mejor_<familia>.yaml` | ~10 min |
| `python modulo1_demanda/src/semillas.py --familia mlp --n_semillas 30` | repite la configuración final con N semillas | ~10 min |
| `python modulo1_demanda/src/tabla_comparacion.py` | tabla única de comparación en prueba | ~4 s |
| `python modulo1_demanda/src/valor_pronostico.py --ocupacion 0.9 --cuantil-col q90` | Pregunta 3 con otros parámetros | segundos |
| `python modulo1_demanda/src/descriptivo.py` | series, descomposición STL e hipótesis sobre la serie completa | ~5 s |
| `python modulo1_demanda/src/dimensionamiento.py --ocupacion 0.9` | Preguntas 1, 2 y 4: flota, conductores, sensibilidad y temporada alta | ~4 s |
| `python modulo1_demanda/src/figuras_parteB.py --solo q3` | figuras de la Parte B (todas, o las pedidas en `--solo`) | ~10 s |

**Configuración (sin editar código).** Todos los parámetros de modelado y operación viven en
`modulo1_demanda/config/*.yaml`; cada archivo empieza con un encabezado que documenta cada parámetro (qué hace, rango,
valor por defecto y ejemplo por línea de comandos): `datos`, `evaluacion` (horizonte, particiones, `tau`, semillas,
métricas, referencias), `redes`, `mejor_mlp`, `mejor_rnn`, `busqueda` (n_trials, sampler y espacio de Optuna),
`operacion` (flota, conductores, costos, Q3, sensibilidad, temporada alta), `descriptivo`, `figuras` y `demo`.
Todo script principal acepta `--set clave=valor` (repetible; claves anidadas con puntos; el valor se interpreta como
YAML) y `--config RUTA`; `ejecutar_parteB.py` reenvía cada `--set` a los scripts que contienen esa clave. Una clave
inexistente o de tipo equivocado es un error que lista las claves válidas. Las salidas con `--set` llevan sufijo `_mod`
y las de la demo `_demo` (ambos ignorados por git), así que los resultados finales no se sobrescriben.
Semillas: búsqueda con sampler de semilla 0; redes finales con semillas 0–29. Documentación:
`modulo1_demanda/docs/` (fundamentación matemática y resultados de la Parte B) y `modulo1_demanda/DISENO_PARTE_B.md`
(contratos entre scripts).

### Modificación en vivo

Se parte siempre del mismo comando y se añade `--set clave=valor` (cualquier clave de los yaml; también `--ocupacion`
y `--cuantil-col` como atajos):

| Quiero cambiar | Comando (añadir a `python modulo1_demanda/ejecutar_parteB.py --demo`) |
|---|---|
| tasa de aprendizaje, dropout, L2 | `--set lr=0.003 --set dropout=0.4 --set weight_decay=0.001` |
| arquitectura MLP | `--set capas=3 --set unidades=64` |
| celda y tamaño de la RNN | `--familia rnn --set cell=lstm --set unidades=96 --set capas_densas=2` |
| optimizador, lote, épocas, paciencia | `--set optimizador=sgd --set batch_size=128 --set max_epocas=10 --set paciencia=3` |
| pérdida / salida / base | `--set perdida=poisson --set salida=absoluta --set base=semana` |
| cuantil (y peso del pinball) | `--set tau=0.8 --set lambda_cuantil=2` |
| ventana y horizonte | `--set L=42` ; `--set horizonte=14 --set bloques_horizonte=[[1,7],[8,14]]` |
| semillas, rango de semillas | `--n_semillas 5` (o `--set demo.n_semillas=5`); `semillas.py --semilla_inicial 10` |
| primer origen de prueba | `--set prueba.primer_origen=2026-02-15` |
| ocupación objetivo, velocidad, horas | `--ocupacion 0.7` ; `--set velocidad_media_kmh=45 --set horas_operacion_dia=16` |
| ausentismo, jornada, descanso | `--set personal.ausentismo=0.1 --set personal.jornada_diaria_h=8` |
| capacidad de una clase, factor de demanda | `--set clases_vehiculo.bus=44 --set factor_demanda=1.1` |
| costos y razones c_v/c_u (Q3) | `--set costos.costo_vehiculo_dia_sobrante=5 --set "costos.rejilla_razon_cv_cu=[1,5,10]"` |
| cuantil que usa Q3 | `--cuantil-col q90` (o `--set q3.cuantil_col=q90`) |
| espacio de la búsqueda | `python modulo1_demanda/src/busqueda.py --familia mlp --demo --set espacio.entrenamiento.lr.alto=0.01 --set sampler=random` |
| dpi / origen de las figuras | `--set dpi=100 --set origen=ultimo --set dias_pasado=30` |

Con `--completo` se usan los mismos `--set`, pero los resultados finales se sobrescriben (usar con cuidado).

Parte A: `Modulo 1A/redes_neuronales_trabajo_3.py` (exportado desde Colab; lee los CSV crudos desde
`/content/`, por lo que se ejecuta en Colab o ajustando `ruta_transporte` y `ruta_divipola`).

## Módulo 2 — Clasificación de conducción distractiva (`modulo2_conduccion/`)

Datos crudos (no versionados por tamaño, 2,55 GB): *Multi-Class Driver Behavior Image Dataset* (Afridi et al., 2024; Mendeley Data V1, DOI: `10.17632/mzb4b6dff3.1`), descargados en `modulo2_conduccion/data/raw/`. Las particiones deduplicadas (dHash + SHA-256, sin fuga) y el resumen se guardan en `modulo2_conduccion/data/processed/particiones.csv` y `resumen_datos.json`.

Los comandos se lanzan **desde la raíz del repositorio**. Cada experimento principal es un solo comando:

| Comando | Qué hace | Tiempo medido |
|---|---|---|
| `python modulo2_conduccion/ejecutar_modulo2.py --demo` | demo de las dos partes (B y luego A), salidas en carpetas `demo/` | ~100 s en clon limpio (sin imágenes, RTX 3060) |
| `python modulo2_conduccion/ejecutar_parteB.py --demo` | Parte B: arquitecturas, búsqueda, semillas, evaluación, Grad-CAM, alertas, figuras | ~60 s |
| `python modulo2_conduccion/ejecutar_parteA.py --demo` | Parte A: regresión logística de referencia, verificación de fuga, comparación | ~40 s |
| `python modulo2_conduccion/ejecutar_parteB.py --completo` | preparación de datos, búsqueda (8 trials × 2), 30 semillas × 2, Grad-CAM, alertas, figuras (**sobrescribe los resultados finales**) | ~104 min |
| `python modulo2_conduccion/ejecutar_parteB.py --completo --saltar-datos` | igual, conservando `particiones.csv` | ~103 min |
| `python modulo2_conduccion/ejecutar_parteA.py --completo` | Parte A completa (no necesita GPU ni imágenes si existe `resultados/features_resnet18.npz`) | ~1 min |
| `python modulo2_conduccion/ejecutar_modulo2.py --completo` | ambas partes completas | ~105 min |
| `python modulo2_conduccion/src/politica_alertas.py` | recalcula solo la Pregunta 1 (falsas alarmas vs. no detectadas) | segundos |

**Qué hace la demo.** Escribe en `resultados/demo/`, `modelos/demo/` y `figuras/demo/` (ignoradas por git; los artefactos finales no se tocan). Si las imágenes **no** están en la máquina (caso por defecto: `data/raw` y `data/processed/images_256` no se versionan), la demo entrena la cabeza densa del Transfer Learning sobre las características ResNet18 ya extraídas (`resultados/features_resnet18.npz`: búsqueda Optuna de 2 trials y 3 semillas), usa las predicciones finales guardadas de la CNN, y ejecuta evaluación, política de alertas, referencia logística, verificación de fuga y figuras; se omiten solo los ejemplos y Grad-CAM, que necesitan las imágenes. Su F1 (~0,77) es menor que el del modelo final (~0,94) porque no hay ajuste fino ni aumentos. Si las imágenes **sí** están, entrena de verdad (1 trial, 2 semillas, 1-2 épocas, subconjunto de 640/160/160 imágenes) y genera también ejemplos y Grad-CAM. Los parámetros del modo demo están en `config/demo.yaml`.

Configuración (sin editar código): `modulo2_conduccion/config/*.yaml` — `datos` (particiones, tamaño de imagen, aumentos, subconjunto), `modelos` (arquitectura, entrenamiento, espacios de búsqueda Optuna), `mejor_cnn`/`mejor_transfer` (resultado de la búsqueda), `alertas` (umbral, razones de costo), `referencia` (C de la logística, bootstrap), `fuga` (umbral de similitud), `evaluacion` (ejemplos, Grad-CAM, figuras) y `demo`. Cada archivo empieza con un bloque que documenta cada parámetro: qué hace, valores posibles, valor por defecto y ejemplo de cambio. Semillas: búsqueda Optuna TPE con semilla 0; modelos finales con semillas 0–29. Documentación: `modulo2_conduccion/docs/`.

### Modificación en vivo (sin tocar el código)

Todos los scripts y orquestadores aceptan `--set clave=valor` (repetible; el valor se interpreta como YAML) y `--config archivo.yaml`. La clave puede ser el nombre corto si es único (`umbral`, `C`, `lr`) o con prefijo (`transfer.dropout`, `modelos.comun.n_trials`). Una clave inexistente, ambigua o de tipo incorrecto detiene la corrida con un mensaje y la lista de claves válidas. Precedencia: valores por defecto < preset `--demo` < `--config` < `--set`.

```bash
python modulo2_conduccion/ejecutar_parteB.py --demo --set umbral=0.5                  # umbral de alerta
python modulo2_conduccion/ejecutar_parteB.py --demo --set razon_recomendada=10 --set razones_costo_fn_fp='[1,10,20]'
python modulo2_conduccion/ejecutar_parteB.py --demo --set transfer.lr_head=0.0001     # tasa de aprendizaje
python modulo2_conduccion/ejecutar_parteB.py --demo --set transfer.dropout=0.5 --set max_epocas_final=3
python modulo2_conduccion/ejecutar_parteB.py --demo --set transfer.label_smoothing=0.0
python modulo2_conduccion/ejecutar_parteA.py --demo --set C=0.5 --set tau=0.95        # C de la logística, umbral de fuga
python modulo2_conduccion/src/arquitectura.py --set unfreeze_blocks=1 --set cnn.n_bloques=3 --set cnn.kernel=5
python modulo2_conduccion/ejecutar_modulo2.py --demo --set umbral=0.45 --set C=0.5 --set transfer.dropout=0.4
```

El umbral operativo y el costo esperado se imprimen al final de `politica_alertas.py`; `arquitectura.py` muestra parámetros entrenables y si los pesos guardados son compatibles. Con imágenes se pueden cambiar además `cnn.canales_base`, `imagen.tamano`, `aumento.strong.rotacion`, `cnn.aug_strength`, `busqueda.cnn.lr` (espacio de búsqueda), `capa_objetivo` de Grad-CAM, etc.

## Módulo 3 — Sistema de recomendación turística (`modulo3/`)

Instrucciones completas (datos, instalación y salidas) en `modulo3/README_MODULO3.md`. Los comandos funcionan
**desde la raíz del repositorio** (y también desde `modulo3/`, sin el prefijo `modulo3/`):

| Comando (desde la raíz) | Qué hace | Tiempo medido |
|---|---|---|
| `python modulo3/run_project.py --mode demo --config modulo3/configs/final.json` | demostración: entrena Popularidad, Item-KNN, SVD y Content-NCF, métricas @K, Top-N de un usuario y arranque en frío; escribe en `modulo3/results/demo_run/` (ignorada por git) | ~13-20 s (GPU RTX 3060) |
| `python modulo3/run_project.py --mode full --config modulo3/configs/final.json` | pipeline, búsqueda de hiperparámetros, 30 semillas, reporte HTML/PDF y pruebas | varios minutos |
| `python modulo3/run_project.py --mode report --config modulo3/configs/final.json` | solo regenera el reporte desde resultados existentes | segundos |

**Modificación en vivo (sin editar código).** Todo parámetro está en `modulo3/configs/final.json` (con su
documentación en la clave `_documentacion` y en `modulo3/configs/LEEME_CONFIGURACION.md`) y se cambia con
`--set clave.con.puntos=valor` (repetible; el valor es JSON o texto; una clave inválida muestra las claves válidas):

```bash
python modulo3/run_project.py --mode demo --set neural.embedding_dim=32            # dimensión de embeddings
python modulo3/run_project.py --mode demo --set "k_values=[3,7]" --set evaluation_k=5   # K
python modulo3/run_project.py --mode demo --set neural.learning_rate=0.01 --set neural.epochs=5
python modulo3/run_project.py --mode demo --set neural.negatives=10 --set neural.dropout=0.5
python modulo3/run_project.py --mode demo --set positive_rating_threshold=5        # umbral de calificación positiva
python modulo3/run_project.py --mode demo --set profile_recommendation.type_or_state_bonus=10 --set demo.top_n=3
```

