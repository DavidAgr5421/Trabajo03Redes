# Configuración del Módulo 3

Todos los parámetros viven en `modulo3/configs/final.json`. **Cualquiera** se puede cambiar sin editar código:
desde la línea de comandos con `--set clave.con.puntos=valor` (repetible), o editando el JSON y usando `--config`.
La misma documentación está dentro del JSON (claves `_documentacion` y `_ayuda`, que el código ignora).

```bash
# desde la raíz del repositorio (también funciona desde modulo3/ sin el prefijo modulo3/)
python modulo3/run_project.py --mode demo --config modulo3/configs/final.json
python modulo3/run_project.py --mode demo --set neural.embedding_dim=16 --set neural.dropout=0.4 --set evaluation_k=5
python modulo3/run_project.py --mode demo --set "k_values=[5,10]" --set profile_recommendation.type_or_state_bonus=3.0
```

Reglas de `--set`:

- La clave usa puntos para bajar de sección (`neural.learning_rate`); los elementos de una lista se indican por índice (`hyperparameter_search.configurations.0.embedding_dim=32`).
- El valor se interpreta como JSON (`16`, `0.001`, `true`, `null`, `[5,10]`); si no es JSON válido se toma como texto (`neural.activation=tanh`). Las listas de textos pueden escribirse sin comillas internas: `"profile_recommendation.large_group_types=[nature,beach]"`.
- Los valores con corchetes o espacios van entre comillas del shell: `--set "k_values=[5,10]"`.
- Si la clave no existe se muestra un error con la lista de claves válidas; si el tipo o el rango es inválido, un error descriptivo (no se ejecuta nada).
- `run_project.py` reenvía los `--set` a todos los scripts que lanza (`demo.py`, `run_pipeline.py`, `run_hyperparameter_search.py`, `run_seed_experiment.py`, `generate_report.py`).
- Los scripts también aceptan sus atajos históricos (`--epochs`, `--seed`, `--seeds`, `--start-seed`).

## Parámetros globales (raíz)

Configuración central del Módulo 3. Todo parámetro se cambia con --set clave.con.puntos=valor (repetible) sin editar código; las claves que empiezan por '_' son documentación y se ignoran. Detalle de cada parámetro en _documentacion y en configs/LEEME_CONFIGURACION.md.

| Parámetro | Descripción | Valores posibles | Por defecto | Ejemplo CLI |
|---|---|---|---|---|
| `seed` | Semilla global: partición por usuario, muestreo de negativos e inicialización de Content-NCF (t-SNE tiene la suya: tsne.seed). | entero >= 0 | `42` | `--set seed=7` |
| `k_values` | Lista de K en los que se calculan Precision@K, Recall@K y NDCG@K. | lista de enteros > 0 | `[5, 10, 20]` | `--set "k_values=[5,10,20,50]"` |
| `evaluation_k` | K de las recomendaciones mostradas: métricas de catálogo (cobertura, Gini), listas Top-N, arranque en frío y demo. | entero > 0 | `10` | `--set evaluation_k=5` |
| `val_fraction` | Fracción de las interacciones de cada usuario que va a validación (usuarios con >= split.min_interactions_for_fractions interacciones). | número en (0,1); val+test < 1 | `0.15` | `--set val_fraction=0.2` |
| `test_fraction` | Fracción de las interacciones de cada usuario que va a test. | número en (0,1); val+test < 1 | `0.15` | `--set test_fraction=0.2` |
| `positive_rating_threshold` | Calificación mínima para considerar positiva una interacción: etiqueta 1 al entrenar, pérdida de validación y conjunto relevante en test/arranque en frío. | número > 0 (escala 1-5) | `4.0` | `--set positive_rating_threshold=5` |

## `split`

Reglas de la partición train/validación/test por usuario (aleatoria, reproducible con 'seed'). La proporción se define en val_fraction y test_fraction.

| Parámetro | Descripción | Valores posibles | Por defecto | Ejemplo CLI |
|---|---|---|---|---|
| `split.strategy` | Criterio de partición. Única estrategia implementada: aleatoria por usuario con semilla fija (no temporal). | random_per_user | `"random_per_user"` | `--set split.strategy=random_per_user` |
| `split.min_interactions_for_val` | Con al menos estas interacciones el usuario aporta 1 interacción a validación (con 1 interacción todo va a train; con 2 solo hay test). | entero >= 2 | `3` | `--set split.min_interactions_for_val=3` |
| `split.min_interactions_for_fractions` | Con al menos estas interacciones se usan val_fraction/test_fraction en lugar de 1 y 1. | entero >= 3 | `4` | `--set split.min_interactions_for_fractions=4` |

## `evaluation`

Parámetros de la evaluación de ranking (segmento de usuarios con pocas interacciones).

| Parámetro | Descripción | Valores posibles | Por defecto | Ejemplo CLI |
|---|---|---|---|---|
| `evaluation.few_interactions_threshold` | Umbral de 'pocas interacciones': usuarios con <= este número de interacciones de train forman el segmento 'cold' en segments.json y se cuentan en dataset_diagnosis.json. | entero >= 0 | `2` | `--set evaluation.few_interactions_threshold=3` |

## `neural`

Hiperparámetros de Content-NCF (red neuronal con embeddings y contenido). Se usan en run_pipeline, run_seed_experiment, demo y como base de la búsqueda de hiperparámetros.

| Parámetro | Descripción | Valores posibles | Por defecto | Ejemplo CLI |
|---|---|---|---|---|
| `neural.embedding_dim` | Dimensión d de los embeddings de usuario/destino y de la proyección de contenido (el MLP recibe 4d). | entero >= 1 | `8` | `--set neural.embedding_dim=16` |
| `neural.hidden_dim` | Unidades de la primera capa oculta del MLP; la segunda tiene hidden_dim//2. Se ignora si hidden_layers no es null. | entero >= 1 | `16` | `--set neural.hidden_dim=32` |
| `neural.hidden_layers` | Capas ocultas explícitas del MLP (lista de unidades). null usa [hidden_dim, hidden_dim//2]. | null o lista de enteros >= 1 | `null` | `--set "neural.hidden_layers=[32,16,8]"` |
| `neural.activation` | Función de activación del MLP y de las proyecciones de contenido. | relu \| leaky_relu \| tanh \| gelu | `"relu"` | `--set neural.activation=tanh` |
| `neural.learning_rate` | Tasa de aprendizaje del optimizador. | número > 0 | `0.001` | `--set neural.learning_rate=0.003` |
| `neural.weight_decay` | Regularización L2 (weight decay) del optimizador. | número >= 0 | `1e-05` | `--set neural.weight_decay=0.0001` |
| `neural.dropout` | Probabilidad de dropout tras la primera capa oculta. | número en [0,1) | `0.2` | `--set neural.dropout=0.4` |
| `neural.optimizer` | Optimizador. | adam \| adamw \| sgd (momentum 0.9) | `"adam"` | `--set neural.optimizer=adamw` |
| `neural.loss` | Función de pérdida (entrenamiento y validación). | bce_with_logits \| mse (sobre sigmoide) | `"bce_with_logits"` | `--set neural.loss=mse` |
| `neural.epochs` | Máximo de épocas de entrenamiento (early stopping puede cortar antes). | entero >= 1 | `30` | `--set neural.epochs=10` |
| `neural.batch_size` | Tamaño de lote. | entero >= 1 | `512` | `--set neural.batch_size=256` |
| `neural.negatives` | Número de negativos aleatorios muestreados POR USUARIO (destinos no observados, etiqueta 0). | entero >= 0 | `4` | `--set neural.negatives=8` |
| `neural.patience` | Épocas sin mejora de la pérdida de validación antes de detener el entrenamiento. | entero >= 1 | `4` | `--set neural.patience=6` |
| `neural.min_delta` | Mejora mínima de la pérdida de validación para considerar que hubo progreso. | número >= 0 | `1e-05` | `--set neural.min_delta=0.0001` |
| `neural.device` | Dispositivo de cómputo. | auto (GPU si hay) \| cpu \| cuda | `"auto"` | `--set neural.device=cpu` |

## `hyperparameter_search`

Búsqueda reducida por pérdida de validación (no usa test). Cada configuración de 'configurations' sobrescribe a 'neural'; lo no indicado se hereda.

| Parámetro | Descripción | Valores posibles | Por defecto | Ejemplo CLI |
|---|---|---|---|---|
| `hyperparameter_search.epochs` | Épocas por configuración en la búsqueda. null usa neural.epochs. | null o entero >= 1 | `null` | `--set hyperparameter_search.epochs=5` |
| `hyperparameter_search.seed` | Semilla de la búsqueda (modelo y partición). null usa seed. | null o entero >= 0 | `null` | `--set hyperparameter_search.seed=7` |
| `hyperparameter_search.max_configurations` | Evalúa solo las primeras N configuraciones de la lista. null evalúa todas. | null o entero >= 1 | `null` | `--set hyperparameter_search.max_configurations=2` |
| `hyperparameter_search.configurations` | Espacio de búsqueda: lista de configuraciones; cada una puede incluir cualquier clave de 'neural'. Se edita por índice o se reemplaza la lista completa. | lista de objetos con claves de 'neural' | `3 configuraciones (ver JSON)` | `--set hyperparameter_search.configurations.0.embedding_dim=32` |

## `item_knn`

Modelo base Item-KNN (similitud entre destinos).

| Parámetro | Descripción | Valores posibles | Por defecto | Ejemplo CLI |
|---|---|---|---|---|
| `item_knn.k` | Número de vecinos (destinos ya calificados por el usuario) usados para predecir cada destino. | entero >= 1 | `30` | `--set item_knn.k=50` |
| `item_knn.similarity` | Medida de similitud entre destinos. Solo coseno está implementado. | cosine | `"cosine"` | `--set item_knn.similarity=cosine` |

## `popularity`

Modelo base de popularidad: puntaje = count_weight*conteo + rating_weight*calificación media (train).

| Parámetro | Descripción | Valores posibles | Por defecto | Ejemplo CLI |
|---|---|---|---|---|
| `popularity.count_weight` | Peso del número de interacciones de train en el puntaje de popularidad. | número >= 0 | `0.7` | `--set popularity.count_weight=0.5` |
| `popularity.rating_weight` | Peso de la calificación media de train en el puntaje de popularidad. | número >= 0 | `0.3` | `--set popularity.rating_weight=0.5` |

## `matrix_factorization`

Modelo base de factorización matricial por SVD truncada.

| Parámetro | Descripción | Valores posibles | Por defecto | Ejemplo CLI |
|---|---|---|---|---|
| `matrix_factorization.factors` | Número de factores latentes del SVD truncado (se acota a min(usuarios, destinos)-1). | entero >= 1 | `20` | `--set matrix_factorization.factors=10` |

## `profile_recommendation`

Arranque en frío por perfil: popularidad + bonus por coincidencia de tipo/estado con las preferencias declaradas y bonus por grupo grande.

| Parámetro | Descripción | Valores posibles | Por defecto | Ejemplo CLI |
|---|---|---|---|---|
| `profile_recommendation.type_or_state_bonus` | Bonus sumado al puntaje de un destino cuyo tipo o estado aparece en las preferencias declaradas del usuario. | número >= 0 | `2.0` | `--set profile_recommendation.type_or_state_bonus=3.0` |
| `profile_recommendation.large_group_bonus` | Bonus para destinos de large_group_types cuando el grupo es grande. | número >= 0 | `0.5` | `--set profile_recommendation.large_group_bonus=1.0` |
| `profile_recommendation.large_group_min_size` | Tamaño de grupo (adultos + niños) desde el cual aplica el bonus de grupo grande. | entero >= 1 | `4` | `--set profile_recommendation.large_group_min_size=3` |
| `profile_recommendation.large_group_types` | Tipos de destino que reciben el bonus de grupo grande (comparación en minúsculas). | lista de textos | `["nature", "adventure"]` | `--set "profile_recommendation.large_group_types=[nature,beach]"` |

## `marketing`

Escenario hipotético de campaña (no es una predicción de conversión calibrada).

| Parámetro | Descripción | Valores posibles | Por defecto | Ejemplo CLI |
|---|---|---|---|---|
| `marketing.hypothetical_rates` | Tasas de conversión supuestas del escenario de campaña (hipotéticas, no medidas). | lista de números en (0,1] | `[0.01, 0.02, 0.05]` | `--set "marketing.hypothetical_rates=[0.01,0.03]"` |
| `marketing.campaign_destination_id` | Destino de la campaña. null elige el destino con mayor popularidad observada. | null o DestinationID existente | `null` | `--set marketing.campaign_destination_id=25` |

## `seed_experiment`

Experimento de variabilidad: entrena Content-NCF con 'count' semillas consecutivas desde 'start_seed'.

| Parámetro | Descripción | Valores posibles | Por defecto | Ejemplo CLI |
|---|---|---|---|---|
| `seed_experiment.start_seed` | Primera semilla del experimento de variabilidad (se usan start_seed, start_seed+1, ...). | entero >= 0 | `1000` | `--set seed_experiment.start_seed=2000` |
| `seed_experiment.count` | Número de semillas del experimento. | entero >= 1 | `30` | `--set seed_experiment.count=5` |
| `seed_experiment.epochs` | Épocas por semilla. null usa neural.epochs. | null o entero >= 1 | `null` | `--set seed_experiment.epochs=5` |

## `tsne`

Proyección t-SNE de las representaciones de destino (figura destination_tsne.png).

| Parámetro | Descripción | Valores posibles | Por defecto | Ejemplo CLI |
|---|---|---|---|---|
| `tsne.perplexity` | Perplejidad de t-SNE. null la calcula como min(max_perplexity, max(min_perplexity, n_destinos//10)). | null o número > 0 | `null` | `--set tsne.perplexity=20` |
| `tsne.min_perplexity` | Cota inferior de la perplejidad automática. | entero >= 1 | `5` | `--set tsne.min_perplexity=5` |
| `tsne.max_perplexity` | Cota superior de la perplejidad automática. | entero >= 1 | `30` | `--set tsne.max_perplexity=30` |
| `tsne.seed` | Semilla de t-SNE. | entero >= 0 | `42` | `--set tsne.seed=7` |

## `examples`

Cantidad de usuarios de ejemplo con historial y recomendaciones en five_user_profiles.json.

| Parámetro | Descripción | Valores posibles | Por defecto | Ejemplo CLI |
|---|---|---|---|---|
| `examples.num_users` | Usuarios de ejemplo (los primeros N) en five_user_profiles.json. | entero >= 1 | `5` | `--set examples.num_users=3` |

## `demo`

Parámetros de la demostración (python modulo3/run_project.py --mode demo).

| Parámetro | Descripción | Valores posibles | Por defecto | Ejemplo CLI |
|---|---|---|---|---|
| `demo.user_id` | Usuario cuya lista Top-N se muestra en la demo. null usa el primer usuario. | null o UserID existente | `null` | `--set demo.user_id=12` |
| `demo.top_n` | Longitud de la lista Top-N de la demo. null usa evaluation_k. | null o entero >= 1 | `null` | `--set demo.top_n=5` |
| `demo.models` | Modelos que entrena y evalúa la demo (quitar modelos la acelera). | subconjunto de popularity, item_knn, matrix_factorization, content_ncf | `["popularity", "item_knn", "matrix_factorization", "content_ncf"]` | `--set "demo.models=[popularity,content_ncf]"` |

## `paths`

Rutas relativas a la carpeta modulo3/ (o absolutas). La demo escribe en paths.demo, nunca en results/ final.

| Parámetro | Descripción | Valores posibles | Por defecto | Ejemplo CLI |
|---|---|---|---|---|
| `paths.data` | Carpeta con los CSV de entrada (relativa a modulo3/). | ruta | `"data"` | `--set paths.data=data` |
| `paths.results` | Carpeta de resultados finales de run_pipeline y experimentos (relativa a modulo3/). | ruta | `"results"` | `--set paths.results=results_prueba` |
| `paths.reports` | Carpeta del reporte HTML/PDF. | ruta | `"reports"` | `--set paths.reports=reports_prueba` |
| `paths.demo` | Carpeta de salidas de la demo (ignorada por git; no toca results/ final). | ruta | `"results/demo_run"` | `--set paths.demo=results/demo_run` |

## Valores que no son parámetros

- Los textos narrativos de `generate_report.py` describen la ejecución final (semilla 42, 30 épocas, 30 semillas) y no se regeneran con otros parámetros; las tablas y cifras sí salen de `results/`.
- La estructura de Content-NCF (concatenación de embeddings + contenido, MLP, un logit) y el uso de cosenos en Item-KNN son parte del diseño del método, no hiperparámetros.
