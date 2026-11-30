# Arquitectura y guía completa del proyecto

Este documento explica qué contiene el proyecto, qué hace cada componente y
cómo se conectan las partes para ejecutar una recomendación, comparar modelos,
generar resultados y producir el informe final.

## 1. Propósito del proyecto

El proyecto implementa un sistema de recomendación de destinos turísticos en
India. El objetivo académico es comparar:

1. Recomendación por popularidad.
2. Filtrado colaborativo Item-KNN.
3. Factorización matricial mediante SVD truncada.
4. Content-NCF, una red neuronal que combina interacciones y contenido.

No es una plataforma web completa. Es un proyecto experimental en Python que:

- carga datos locales;
- combina interacciones;
- divide datos para entrenamiento, validación y prueba;
- construye recomendaciones;
- calcula métricas;
- realiza búsquedas y experimentos neuronales;
- guarda modelos, tablas y figuras;
- genera informes HTML y PDF.

## 2. Tecnologías utilizadas

- Python 3.
- Pandas y NumPy para datos.
- SciPy y Scikit-learn para SVD y utilidades.
- PyTorch para Content-NCF.
- Matplotlib y Seaborn para figuras.
- WeasyPrint para convertir HTML a PDF.
- unittest para pruebas metodológicas.
- JSON, CSV y PyTorch `.pt` para resultados y persistencia.

## 3. Estructura general

```text
modulo3/
├── data/
├── configs/
├── src/
├── tests/
├── notebooks/
├── docs/
├── reports/
├── results/
├── ARQUITECTURA.md
├── requirements.txt
├── README.md
├── README2.md
├── run_pipeline.py
├── run_hyperparameter_search.py
├── run_seed_experiment.py
├── run_project.py
├── demo.py
├── generate_report.py
└── archivos de auditoría e informes
```

## 4. Carpeta `data`

Contiene los datos originales descargados localmente.

### `Expanded_Destinations.csv`

Catálogo de 1000 destinos. Contiene:

- `DestinationID`: identificador único del destino.
- `Name`: nombre del destino.
- `State`: estado indio.
- `Type`: tipo, como Historical, Beach, City, Nature o Adventure.
- `Popularity`: valor numérico de popularidad.
- `BestTimeToVisit`: temporada recomendada.

### `Final_Updated_Expanded_Users.csv`

Perfil de 999 usuarios. Contiene ID, nombre, correo, preferencias, género,
adultos y niños. Las preferencias se utilizan como contenido del usuario.

### `Final_Updated_Expanded_Reviews.csv`

Contiene 999 registros de reseñas con:

- `ReviewID`;
- `DestinationID`;
- `UserID`;
- `Rating`;
- `ReviewText`.

### `Final_Updated_Expanded_UserHistory.csv`

Contiene 999 registros de historial con:

- `HistoryID`;
- `UserID`;
- `DestinationID`;
- `VisitDate`;
- `ExperienceRating`.

Las fuentes originales no deben modificarse. Los archivos procesados se
generan en `results/metrics/`.

## 5. Carpeta `configs`

### `configs/final.json`

Centraliza los parámetros utilizados por el orquestador:

- semillas;
- valores de K;
- proporciones de validación y prueba;
- arquitectura neuronal seleccionada;
- learning rate;
- weight decay;
- batch size;
- negativos;
- early stopping;
- parámetros de Item-KNN y SVD;
- inicio y cantidad de semillas;
- rutas de datos y resultados.

También contiene pesos de Popularidad, parámetros de recomendación por perfil,
tasas hipotéticas de marketing, la lista de configuraciones de búsqueda
hiperparamétrica y el conteo de semillas.

La configuración evita tener que editar directamente varios scripts. El
orquestador lee este archivo cuando se ejecuta `run_project.py`.

`src/config.py` carga y valida `final.json`. `run_pipeline.py`,
`run_hyperparameter_search.py`, `run_seed_experiment.py` y `demo.py`
aceptan `--config`, permitiendo usar otro archivo sin modificar el código
fuente.

## 6. Carpeta `src`

Contiene la implementación modular reutilizable.

### `src/data_processing.py`

Responsable del procesamiento de datos.

Funciones principales:

- `load_data`: carga los cuatro CSV.
- `inspect_data`: cuenta usuarios, destinos, pares, faltantes y ratings.
- `combine_interactions`: une reviews e historial en una única tabla.
- `per_user_split`: divide train, validación y prueba por usuario.
- `verify_partition`: verifica intersecciones y usuarios vacíos.
- `build_mappings`: crea índices internos y matrices binarias de contenido.

La partición actual es aleatoria por usuario porque no existe una historia
temporal suficientemente regular para una partición temporal global.

Reglas implementadas:

- usuario con una interacción: la interacción permanece en entrenamiento;
- usuario con dos interacciones: una va a entrenamiento y otra a prueba;
- usuario con tres o más: se reserva entrenamiento, validación y prueba.

### `src/baseline_models.py`

Implementa los modelos clásicos:

- `PopularityModel`: combina frecuencia de entrenamiento y rating medio.
- `ItemKNNModel`: utiliza similitud coseno entre destinos.
- `MatrixFactorizationModel`: aplica SVD truncada centrada por usuario.

Todos reciben exclusivamente datos de entrenamiento al ajustar sus parámetros
internos.

### `src/neural_models.py`

Contiene la implementación de `Content-NCF`.

Clases y componentes:

- `ContentNCF`: arquitectura PyTorch.
- `ContentNCFModel`: entrenamiento, validación, early stopping y inferencia.
- `build_negative_examples`: construye ejemplos negativos.

El modelo usa:

- embeddings de usuario;
- embeddings de destino;
- representación binaria de preferencias de usuario;
- representación binaria de estado, tipo y temporada del destino;
- cuatro ramas fusionadas;
- MLP con ReLU;
- dropout;
- salida binaria;
- `BCEWithLogitsLoss`;
- Adam;
- weight decay;
- negativos aleatorios;
- early stopping por pérdida de validación.

También incluye:

- `count_trainable_parameters`;
- `save`;
- `load`;
- `destination_embedding_matrix`.

Dropout, batch size, número de negativos, peso de regularización, paciencia,
épocas, arquitectura y learning rate provienen de `configs/final.json`
cuando los scripts usan el cargador central.

### `src/evaluation.py`

Implementa el protocolo top-K.

Incluye:

- `rank_for_user`: ordena candidatos por puntuación;
- `precision_recall_ndcg`: calcula las métricas;
- `catalog_metrics`: calcula cobertura, top10 share y Gini;
- `_aggregate_segment`: separa usuarios cold/warm.

Un positivo se define como una interacción de prueba con rating mayor o igual
a 4. Los candidatos vistos en train o validación se excluyen.

### `src/visualization.py`

Genera las figuras del proyecto:

- distribuciones por usuario y destino;
- métricas frente a K;
- cobertura y concentración;
- t-SNE de representaciones de destino;
- relación popularidad-frecuencia;
- arquitectura neuronal;
- curvas y variabilidad.

Las figuras se guardan en `results/figures/`.

### `src/__init__.py`

Convierte `src` en paquete Python para permitir imports como
`from src.data_processing import ...`.

### `src/config.py`

Carga `configs/final.json`, valida las claves obligatorias y permite resolver
archivos de configuración relativos al directorio del proyecto.

## 7. Scripts principales

### `run_pipeline.py`

Es el pipeline experimental principal.

Su proceso es:

1. cargar los datos;
2. inspeccionar calidad;
3. combinar reviews e historial;
4. crear train, validation y test;
5. construir mappings y contenido;
6. entrenar Popularidad, Item-KNN, SVD y Content-NCF;
7. evaluar con el mismo protocolo;
8. generar métricas;
9. guardar el checkpoint neuronal;
10. cargar el checkpoint y comprobar equivalencia;
11. generar perfiles de usuarios;
12. ejecutar cold-start y campaña;
13. crear figuras.

Este script no selecciona una búsqueda extensa por sí mismo. Regenera el
pipeline base con la configuración neuronal existente.

Acepta:

```bash
python run_pipeline.py --config configs/final.json
```

### `run_hyperparameter_search.py`

Ejecuta una búsqueda razonable de configuraciones de Content-NCF.

Las configuraciones utilizan únicamente train y validación para calcular la
pérdida. El test no participa en la selección. Genera:

- `results/metrics/hyperparameter_search.json`;
- `results/figures/hyperparameter_search.png`.

La configuración final se selecciona por menor validation loss.

Las configuraciones probadas se leen desde
`hyperparameter_search.configurations` en `configs/final.json`. El script
permite sobrescribir épocas y semilla mediante CLI sin duplicar la
configuración central:

```bash
python run_hyperparameter_search.py --config configs/final.json \
  --epochs 30 --seed 42
```

### `run_seed_experiment.py`

Ejecuta el experimento de variabilidad neuronal.

Por defecto usa:

- 30 semillas;
- arquitectura seleccionada;
- 30 épocas;
- semillas desde 1000.

Los valores pueden venir de `final.json` o ser reemplazados temporalmente
mediante `--seeds`, `--epochs`, `--start-seed` y `--config`.

Para cada semilla registra:

- métricas;
- cobertura;
- mejor época;
- época de parada;
- tiempo;
- fallos.

Genera:

- `results/metrics/neural_seed_experiment.csv`;
- `results/metrics/neural_seed_experiment.json`;
- `results/figures/neural_seed_variability.png`;
- `results/figures/neural_seed_boxplot.png`.

Las ejecuciones fallidas se guardan explícitamente en la sección `failures`.
No se sustituyen por resultados ficticios.

### `run_project.py`

Es el orquestador principal. Permite ejecutar todo desde un único comando.

Modos:

- `demo`: recomendación rápida sin 30 semillas;
- `experimental`: pipeline, búsqueda, 30 semillas y pruebas;
- `report`: HTML/PDF y pruebas;
- `full`: experimento completo y reportes.

Lee `configs/final.json` y registra el tiempo y modo en:

`results/orchestrator_log.json`.

### `demo.py`

Ejecuta una demostración reducida basada en Popularidad.

Genera una recomendación real y una figura. Está diseñado para tardar menos de
dos minutos y no ejecuta experimentos costosos.

Produce:

- top-10 mostrado por consola;
- `results/demo/demo_top10.png`.

También acepta `--config` y usa la semilla, partición, pesos de Popularidad,
ruta de datos y K definidos en el archivo seleccionado.

### `generate_report.py`

Construye el informe técnico.

Lee resultados existentes de `results/metrics/`, datos de modelos y rutas de
figuras. Inserta tablas y figuras como contenido local y genera:

- `reports/final_report.html`;
- `reports/final_report.pdf`.

El HTML es responsivo y contiene CSS integrado. WeasyPrint genera el PDF.

## 8. Carpeta `tests`

### `tests/test_methodology.py`

Prueba los componentes críticos:

- partición de usuarios con una, dos y varias interacciones;
- ausencia de intersecciones entre train, validation y test;
- exclusión de positivos de test del muestreo negativo;
- cálculo básico de cobertura;
- guardado y carga del modelo neuronal;
- equivalencia de inferencias después de cargar el checkpoint.

Ejecuta todas las pruebas:

```bash
python -m unittest discover -s tests -v
```

Las pruebas no deben modificar los resultados experimentales existentes.

## 9. Carpeta `notebooks`

Los notebooks reutilizan módulos existentes y están destinados a presentación,
no a duplicar toda la implementación.

- `01_exploracion.ipynb`: caracterización de datos.
- `02_preprocesamiento.ipynb`: combinación y partición.
- `03_modelos_base.ipynb`: modelos clásicos.
- `04_content_ncf.ipynb`: carga e inspección del modelo neuronal.
- `05_evaluacion.ipynb`: lectura y análisis de métricas.
- `06_negocio.ipynb`: cold-start y marketing.

## 10. Carpeta `docs`

Contiene documentación académica y de metodología.

- `PLAN_CIERRE_MODULO_3.md`: estado y plan de cierre.
- `FUNDAMENTACION_MATEMATICA.md`: ecuaciones de modelos y métricas.
- `CASO_DE_USO_Y_ETICA.md`: caso de uso, privacidad, sesgos y limitaciones.
- `REVISION_INFORME_FINAL.md`: cambios editoriales y validación del informe.

## 11. Carpeta `reports`

Contiene los entregables editoriales principales.

- `final_report.html`: reporte principal.
- `final_report.pdf`: PDF derivado del mismo contenido.

El informe incluye introducción, datos, protocolo, fundamentos, modelos,
resultados, variabilidad, negocio, conclusiones y referencias.

## 12. Carpeta `results`

Contiene todos los artefactos experimentales generados.

### `results/metrics`

Incluye:

- diagnóstico del dataset;
- particiones;
- resultados de modelos;
- resultados por segmentos cold/warm;
- cobertura y concentración;
- historial neuronal;
- búsqueda de hiperparámetros;
- 30 semillas;
- información del checkpoint;
- cold-start;
- marketing;
- verificaciones de partición.

Archivos principales:

- `model_comparison.csv`: tabla comparativa.
- `model_comparison.json`: resultados estructurados.
- `neural_seed_experiment.csv`: una fila por semilla.
- `neural_seed_experiment.json`: ejecuciones y estadísticas agregadas.
- `partition_verification.json`: ausencia de fugas entre conjuntos.
- `neural_model_info.json`: arquitectura, checkpoint y parámetros.

### `results/figures`

Incluye las figuras finales:

- distribución de interacciones;
- métricas por K;
- cobertura;
- t-SNE;
- curva de entrenamiento;
- arquitectura;
- búsqueda;
- variabilidad;
- boxplots;
- popularidad frente a frecuencia.

### `results/models`

Contiene el checkpoint persistido:

- `content_ncf.pt`.

Incluye state dict, configuración, mappings, features y metadatos necesarios
para recrear inferencia.

### `results/recommendations`

Contiene `five_user_profiles.json`, con perfil, historial, ranking y scores.

### `results/demo`

Contiene la visualización real producida por el modo demo.

### `results/archive_before_corrections`

Preserva figuras, métricas y recomendaciones creadas antes de las correcciones
metodológicas. Sirve como trazabilidad y evita perder la evidencia previa.

## 13. Archivos de auditoría y cierre

### `AUDITORIA_MODULO_3.md`

Registro de los criterios auditados, evidencias, defectos y el estado final.

### `CHECKLIST_MODULO_3.md`

Checklist resumido con estados CUMPLIDO, PARCIAL, PENDIENTE o BLOQUEADO.

### `INFORME_MEJORAS_MODULO_3.md`

Describe las correcciones realizadas, experimentos ejecutados, pendientes y
riesgos restantes.

### `README.md`

Resumen operativo para instalar y ejecutar el proyecto.

### `README2.md`

Guía ampliada estilo README que explica el propósito y funcionamiento de cada componente.

### `ARQUITECTURA.md`

Este documento se centra en la estructura técnica, responsabilidades de módulos,
flujo de ejecución y relación entre configuración, datos, modelos y resultados.

## 14. Proceso completo del proyecto

### Fase A: caracterización

1. Leer los cuatro CSV.
2. Comprobar faltantes y duplicados.
3. Construir conteos de usuarios y destinos.
4. Calcular densidad y sparsity.
5. Analizar distribuciones.

### Fase B: partición

1. Combinar reviews e historial.
2. Eliminar pares duplicados entre ambas fuentes.
3. Dividir por usuario.
4. Reservar train, validation y test.
5. Verificar que no existan intersecciones de pares.

### Fase C: entrenamiento

1. Ajustar Popularidad solo con train.
2. Ajustar Item-KNN solo con train.
3. Ajustar SVD solo con train.
4. Construir negativos de train, excluyendo train, validation y test.
5. Entrenar Content-NCF.
6. Usar validation loss y early stopping.
7. Restaurar el mejor estado.

### Fase D: búsqueda

1. Ejecutar varias configuraciones de Content-NCF.
2. Mantener test aislado.
3. Seleccionar por menor validation loss.
4. Usar esa configuración en las 30 semillas.

### Fase E: evaluación

1. Construir candidatos no observados.
2. Ordenar destinos por puntuación.
3. Separar positivos reales de test.
4. Calcular Precision@K, Recall@K y NDCG@K.
5. Calcular cobertura y concentración.
6. Comparar los cuatro modelos.

### Fase Búsqueda neuronal:

1. Lee las configuraciones desde `configs/final.json`.
2. Entrena cada configuración con train y validation.
3. Selecciona embedding, hidden, LR y batch con menor validation loss según
   `hyperparameter_search.json`.
4. No usa test para elegir hiperparámetros.
5. Ejecuta las 30 semillas con esa configuración.
6. No cambia la configuración con cada semilla.

### Fase F: variabilidad

1. Ejecutar 30 semillas independientes.
2. Registrar cada métrica individual.
3. Calcular media, desviación, mínimo, máximo y mediana.
4. Generar dispersión y boxplots.
5. Registrar fallos sin reemplazarlos.

### Fase G: negocio

1. Comparar dos estrategias cold-start.
2. Medir concentración de recomendaciones.
3. Analizar popularidad frente a frecuencia.
4. Seleccionar un destino promocional.
5. Presentar solo escenarios hipotéticos de conversión.

### Fase H: entrega

1. Ejecutar el pipeline.
2. Ejecutar búsqueda y semillas.
3. Ejecutar pruebas.
4. Construir HTML/PDF.
5. Actualizar checklist e informe.

## 15. Dependencias

Las versiones principales están fijadas en `requirements.txt`.

Entre ellas se incluyen:

- pandas;
- numpy;
- scipy;
- scikit-learn;
- matplotlib;
- seaborn;
- torch;
- weasyprint.

Instalación recomendada:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 16. Comandos principales

### Pipeline completo base

```bash
python run_pipeline.py --config configs/final.json
```

### Demostración

```bash
python run_project.py --mode demo --config configs/final.json
```

### Búsqueda

```bash
python run_hyperparameter_search.py --epochs 30 --seed 42
python run_hyperparameter_search.py --config configs/final.json \
  --epochs 30 --seed 42
```

### 30 semillas

```bash
python run_seed_experiment.py --seeds 30 --epochs 30 --start-seed 1000
python run_seed_experiment.py --config configs/final.json \
  --seeds 30 --epochs 30 --start-seed 1000
```

### Pruebas

```bash
python -m unittest discover -s tests -v
```

### Generar reporte

```bash
python generate_report.py
```

### Ejecución experimental completa

```bash
python run_project.py --mode experimental --config configs/final.json
```

### Ejecución completa de entrega

```bash
python run_project.py --mode full --config configs/final.json
```

## 17. Flujo de datos simplificado

```text
CSV originales
    ↓
data_processing.py
    ↓
interacciones combinadas
    ↓
train / validation / test
    ↓
modelos
    ├── Popularidad
    ├── Item-KNN
    ├── SVD
    └── Content-NCF
          ↓
rankings y scores
          ↓
métricas, cobertura, cold-start y marketing
          ↓
JSON / CSV / checkpoint / figuras
          ↓
generate_report.py
          ↓
HTML + PDF
```

## 18. Limitaciones que debe conocer el usuario

- Los resultados no representan reservas reales.
- Los ratings no son conversiones.
- Las 30 semillas miden variabilidad aleatoria, no una campaña real.
- El modelo cold-start simula ausencia de historial; no necesariamente simula
  clientes desconocidos sin perfil.
- Los datos proceden del dataset de Aman Mehra publicado en Kaggle:
  https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset.
  El origen real/sintético no debe inferirse sin una declaración explícita de la fuente.
- Las recomendaciones pueden concentrarse en destinos populares.
- Las tasas hipotéticas de marketing no son predicciones observadas.
- El pipeline académico no incluye una interfaz desplegada.
- La configuración central permite cambiar parámetros, pero no garantiza que
  una arquitectura alternativa siga siendo compatible si modifica dimensiones
  o estructuras adicionales no contempladas por los scripts.

## 19. Cómo interpretar los principales resultados

- Una métrica baja puede deberse a que existen muy pocos positivos por usuario
  y 1000 posibles destinos.
- El Recall mejora cuando se encuentran más destinos relevantes dentro de K.
- El NDCG premia encontrar positivos en posiciones tempranas.
- La cobertura indica cuántos destinos distintos aparecen en los rankings.
- El top10 share indica cuánto se concentra la demanda de recomendaciones en
  los diez destinos más recomendados.
- Un score neuronal no es una probabilidad calibrada de compra.
- El t-SNE visualiza posiciones relativas; no demuestra preferencia causal.
