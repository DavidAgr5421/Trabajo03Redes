# Sistema de recomendación turística

Proyecto reproducible para comparar recomendadores de destinos turísticos con datos locales de Kaggle.

## Datos

El directorio `data/` contiene cuatro CSV:

- `Final_Updated_Expanded_Users.csv`: perfil de 999 usuarios.
- `Expanded_Destinations.csv`: catálogo de 1000 destinos.
- `Final_Updated_Expanded_Reviews.csv`: 999 interacciones de calificación sin fecha.
- `Final_Updated_Expanded_UserHistory.csv`: 999 interacciones con fecha y calificación.

Las cuatro tablas no tienen valores faltantes ni filas completamente duplicadas. No existen referencias inválidas. Las parejas usuario-destino no se solapan entre reviews e historial, por lo que se combinan sin duplicar interacciones.

Los datos proceden del [Travel Recommendation Dataset](https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset), publicado por Aman Mehra en Kaggle. Los archivos locales no permiten declarar por sí mismos si sus registros son reales o sintéticos; por tanto, el proyecto no presenta una clasificación no respaldada.

## Instalación

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Ejecución

```bash
python run_pipeline.py
```

## Ejecución final de una sola vez

Los comandos funcionan desde la raíz del repositorio o desde `modulo3/` (las rutas se resuelven respecto del
archivo). Ejemplos desde la raíz:

```bash
# Modo de demostración: ~13-20 s medidos (RTX 3060); límite exigido: 2 min
python modulo3/run_project.py --mode demo --config modulo3/configs/final.json

# Modo completo: pipeline, búsqueda de hiperparámetros, 30 semillas, reporte HTML/PDF y pruebas
python modulo3/run_project.py --mode full --config modulo3/configs/final.json

# Solo generar HTML/PDF desde resultados existentes
python modulo3/run_project.py --mode report --config modulo3/configs/final.json

# Repetir el cierre experimental sin regenerar el pipeline base
python modulo3/run_project.py --mode experimental --config modulo3/configs/final.json
```

La demo escribe en `results/demo_run/` (`demo_top10.png`, `demo_summary.json` con la configuración efectiva y
`orchestrator_log.json`); esa carpeta está en `.gitignore` y **no** modifica los resultados finales versionados
(`results/metrics`, `results/figures`, ...). La demo no ejecuta las pruebas unitarias salvo con `--tests`.
El experimento de 30 semillas y la búsqueda no forman parte de la demo.

## Configuración y modificación en vivo

Toda la configuración está en `configs/final.json`. JSON no admite comentarios, por lo que cada parámetro está
documentado en la clave `_documentacion` (descripción, valores posibles, valor por defecto, ejemplo CLI) y cada
sección tiene una clave `_ayuda`; el código ignora las claves que empiezan por `_`. La misma tabla, legible, está en
`configs/LEEME_CONFIGURACION.md`.

Cualquier parámetro se cambia desde la línea de comandos con `--set clave.con.puntos=valor` (repetible), en
`run_project.py` y en cada script (`demo.py`, `run_pipeline.py`, `run_hyperparameter_search.py`,
`run_seed_experiment.py`, `generate_report.py`). `run_project.py` valida las claves y reenvía los `--set` a los
subprocesos. El valor se interpreta como JSON y, si falla, como texto; una clave inexistente produce un error con la
lista de claves válidas.

```bash
python modulo3/run_project.py --mode demo --set neural.embedding_dim=32
python modulo3/run_project.py --mode demo --set "k_values=[3,7]"
python modulo3/run_project.py --mode demo --set neural.learning_rate=0.01 --set neural.epochs=5
python modulo3/run_project.py --mode demo --set neural.negatives=10
python modulo3/run_project.py --mode demo --set neural.dropout=0.5
python modulo3/run_project.py --mode demo --set positive_rating_threshold=5
python modulo3/run_project.py --mode demo --set profile_recommendation.type_or_state_bonus=10
python modulo3/run_project.py --mode demo --set neural.activation=tanh --set neural.optimizer=adamw
```

Parámetros expuestos (todos con sus valores originales por defecto): semilla; `k_values` y `evaluation_k`;
proporciones de validación/test y reglas de la partición (`split.*`); umbral de calificación positiva;
umbral de "pocas interacciones"; Content-NCF (dimensión de embeddings, capas y unidades del MLP, activación,
dropout, tasa de aprendizaje, weight decay, optimizador, pérdida, épocas, batch, negativos por usuario,
paciencia, `min_delta`, dispositivo); búsqueda de hiperparámetros (espacio, épocas, semilla, número de
configuraciones); vecinos de Item-KNN; factores del SVD; pesos de popularidad; bonus y tamaño de grupo del
arranque en frío; tasas hipotéticas y destino de la campaña; semillas del experimento; perplejidad y semilla de
t-SNE; usuarios de ejemplo; parámetros de la demo; rutas.

Nota: el entorno necesita `seaborn` y `weasyprint` (ver `requirements.txt`) para `run_pipeline.py` y
`generate_report.py`; la demo no los usa.

La ejecución genera:

- `results/metrics/dataset_diagnosis.json`
- `results/metrics/data_split.csv`
- `results/metrics/model_comparison.csv`
- `results/metrics/model_comparison.json`
- `results/metrics/segments.json`
- `results/metrics/catalog_metrics.json`
- `results/metrics/cold_start_comparison.json`
- `results/metrics/marketing_scenario.json`
- `results/recommendations/five_user_profiles.json`
- figuras en `results/figures/`

También se conservan los resultados anteriores a las correcciones críticas en
`results/archive_before_corrections/`.

## Protocolos adicionales

```bash
# Búsqueda reducida de hiperparámetros; no usa test
python run_hyperparameter_search.py --epochs 2 --seed 42

# Verificación de variabilidad con una semilla reducida
python run_seed_experiment.py --seeds 1 --epochs 2 --start-seed 1000

# Mecanismo final requerido; 30 semillas
python run_seed_experiment.py --seeds 30 --epochs 30 --start-seed 1000

# Pruebas metodológicas
python -m unittest discover -s tests -v
```

El experimento de 30 semillas no se presenta como ejecutado salvo que el archivo
`results/metrics/neural_seed_experiment.json` registre 30 ejecuciones reales.

La documentación matemática y ética está en `docs/`.

## Método

Las interacciones se dividen por usuario: 15% para validación y 15% para prueba. Cuando un usuario tiene una sola interacción, ésta permanece en entrenamiento para garantizar que pueda ser evaluado sin borrar todo su historial. Los candidatos excluyen todas las interacciones vistas en entrenamiento y validación. Las evaluaciones usan el mismo catálogo, usuarios relevantes, partición y K.

Los modelos son:

1. Popularidad, basada en frecuencia de interacción y calificación media de entrenamiento.
2. Item-KNN, con similitud coseno entre vectores destino.
3. Factorización de matrices por SVD truncada sobre calificaciones centradas por usuario.
4. Content-NCF, con embeddings de usuario/destino y variables de contenido procesadas como características binarias; entropía cruzada binaria, negativos aleatorios y early stopping.

Las métricas son Precision@K, Recall@K, NDCG@K, cobertura del catálogo, participación de los destinos top-10 y coeficiente de Gini.
