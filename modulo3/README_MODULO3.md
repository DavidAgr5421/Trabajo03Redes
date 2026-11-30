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

```bash
# Modo completo: pipeline, 30 semillas, reporte HTML/PDF y pruebas
python run_project.py --mode full --config configs/final.json

# Modo de demostración: medido y esperado por debajo de dos minutos
python run_project.py --mode demo --config configs/final.json

# Solo generar HTML/PDF desde resultados existentes
python run_project.py --mode report --config configs/final.json

# Repetir el cierre experimental sin regenerar el pipeline base
python run_project.py --mode experimental --config configs/final.json
```

El modo experimental ejecuta 30 semillas de 30 épocas. El modo demo no ejecuta
esa búsqueda. El tiempo real del demo se registra en `results/orchestrator_log.json`.

La configuración central se encuentra en `configs/final.json`. Desde esa ubicación
pueden modificarse semillas, partición, K, arquitectura neuronal, learning rate,
dropout, weight decay, épocas, batch size, negativos, early stopping, modelos
base, rutas y experimentos de semillas. Los scripts aceptan `--config` para usar
otro archivo de configuración.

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
