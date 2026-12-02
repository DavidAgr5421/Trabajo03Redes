# Módulo 1 — Parte B (Integrante 2): diseño y contratos de código

Este documento fija las interfaces entre los scripts del Módulo 1 para que la Parte A
(datos, referencias, flota) y la Parte B (redes neuronales, pérdida, evaluación, valor del
pronóstico) trabajen sobre **los mismos datos y las mismas particiones** (regla de comparación justa).

Los scripts marcados *(provisional, Parte A)* existen para que la Parte B pueda correr de punta a
punta; el Integrante 1 puede reemplazarlos siempre que respete el contrato.

## Estructura

```
modulo1_demanda/
  ejecutar_parteB.py    # orquestador (--demo | --completo) con un solo comando
  config/
    datos.yaml          # rutas del CSV crudo, n_rutas, umbrales de días incompletos
    operacion.yaml      # (provisional, Parte A) capacidad, ocupación, tiempos de ciclo, costos
    redes.yaml          # hiperparámetros por defecto de MLP/LSTM/GRU, pérdida, cuantil, búsqueda
    evaluacion.yaml     # orígenes de validación y prueba, horizonte, semillas
    mejor_mlp.yaml      # mejor configuración encontrada por busqueda.py para MLP
    mejor_rnn.yaml      # mejor configuración encontrada por busqueda.py para RNN
    busqueda.yaml       # n_trials, sampler y ESPACIO de búsqueda de Optuna (antes fijo en busqueda.py)
    descriptivo.yaml    # umbrales, STL y periodos de las hipótesis (descriptivo.py)
    figuras.yaml        # dpi, origen, banda, días de pasado, figuras por ruta
    demo.yaml           # recortes de la demo (semillas, épocas, trials, figuras, sufijo)
  data/processed/
    series_diarias.parquet   # contrato 1
    rutas.parquet            # contrato 2
  src/
    preparar_series.py  # (provisional, Parte A) CSV crudo -> contratos 1 y 2
    calendario.py       # variables exógenas de calendario conocidas con 30 días de antelación
    particiones.py      # orígenes rodantes, ventanas
    metricas.py         # MAE, RMSE, MASE, pinball, cobertura, error por horizonte
    referencias.py      # (provisional, Parte A) naive estacional + regresión Poisson con rezagos y calendario
    perdidas.py         # Poisson NLL, Binomial Negativa NLL, pinball
    modelos.py          # MLPRezagos, RNNSecuencial (LSTM/GRU)
    datos_red.py        # construcción de tensores (ventanas) a partir de contratos 1 y 3
    entrenar.py         # entrena una configuración (CLI), parada temprana, guarda curva
    busqueda.py         # búsqueda de hiperparámetros (Optuna TPE) con presupuesto registrado
    semillas.py         # 30 semillas de la configuración final
    configuracion.py    # carga de config/*.yaml y --set clave=valor (validado); lo importa comun_parteB
    comun_parteB.py     # lectura compartida de predicciones, series y rutas para evaluación/figuras
    comparar_redes.py   # ablación rápida de salida (relativa/absoluta) y pérdida (poisson/negbin)
    tabla_comparacion.py # tabla unificada de métricas en prueba (agregada y por ruta)
    valor_pronostico.py # Pregunta de negocio 3
    figuras_parteB.py   # figuras de la Parte B
  modelos/              # pesos .pt + config .json de las redes finales
  resultados/           # CSV/JSON de métricas, búsqueda, semillas, Q3
  figuras/              # PNG regenerables
```

## Contrato 1 — `series_diarias.parquet` (formato largo)

| columna | tipo | significado |
|---|---|---|
| `ruta_id` | str | `"{origen}-{destino}"` con códigos DIVIPOLA de 5 dígitos |
| `fecha` | datetime64[ns] (día) | calendario **completo** (todas las fechas del periodo para cada ruta) |
| `pasajeros` | float | suma de PASAJEROS del día; **NaN** si el día es no confiable (hueco de reporte) |
| `despachos` | float | número de filas (despachos) del día; NaN igual que arriba |
| `pasajeros_crudo` | float | suma sin enmascarar (0 si no hubo registros) |
| `dia_incompleto` | bool | día enmascarado por hueco/carga parcial de reporte del sistema |

Un día sin registros dentro de un periodo con reporte normal es demanda 0 real (no NaN).
Un día de hueco global del sistema (p. ej. 2025-11-30 a 2025-12-31, días parciales al cierre de
mes o de la base) es NaN: no se usa como objetivo y en las entradas se imputa con el mismo día de
la semana anterior disponible + bandera `faltante` como entrada adicional.

## Contrato 2 — `rutas.parquet`

`ruta_id, origen, destino, nombre_origen, nombre_destino, dist_km (haversine DIVIPOLA),
pasajeros_total, pasajeros_media_dia, pasajeros_por_despacho_media, tiene_regreso (bool),
ruta_regreso_id`.

## Contrato 3 — `calendario.py`

`calendario(fechas: pd.DatetimeIndex) -> pd.DataFrame` indexado por fecha con columnas numéricas
conocidas con antelación: `dow_sin, dow_cos, doy_sin, doy_cos, festivo, puente
(lunes festivo o viernes/sábado/domingo previos), semana_santa, dias_a_festivo,
vacaciones_escolares` (calendario A colombiano aproximado: mediados de jun–jul, dic–ene,
Semana Santa). Fuente de festivos: Ley 51 de 1983 (Ley Emiliani) vía paquete `holidays`.

## Particiones (evaluacion.yaml)

- Horizonte H = 30 días, pronóstico **directo multi-horizonte** (una salida por día h=1..30).
- Origen T: se usa la información hasta T (incluido) y se pronostica T+1..T+30.
- **Validación**: orígenes semanales cuyo horizonte cae en sep–nov 2025 (antes del hueco).
- **Prueba**: orígenes semanales desde 2026-02-08 tal que T+30 ≤ último día confiable
  (incluye Semana Santa 2026 y el festivo del 23-mar).
- Entrenamiento para cada origen: todas las ventanas cuyo **objetivo** termina ≤ T (expansivo).
  Para ahorrar cómputo en las redes: se reentrena una vez por bloque (validación: un modelo con
  datos hasta el primer origen de validación; prueba: un modelo con datos hasta el primer origen
  de prueba) y se aplica a todos los orígenes del bloque sin usar información posterior a cada
  origen en las entradas. Las referencias usan exactamente el mismo esquema.

## Modelo de red (Parte B)

- **Global** (todas las rutas, embedding de ruta) y escalado por la media de entrenamiento de cada
  ruta: con ~10 meses por ruta, un modelo por ruta tendría ~300 ejemplos; el global comparte
  patrones de calendario.
- Entradas: ventana de L días pasados (pasajeros escalados, log1p, bandera faltante, calendario
  pasado) + calendario de los 30 días futuros + embedding de ruta.
- Salidas por horizonte: `mu_h > 0` (softplus × escala de ruta) y `q_h ≥ mu_h` (mu + softplus).
- Pérdida: NLL Poisson o Binomial Negativa (dispersión aprendida por ruta) sobre `mu` +
  λ · pinball(τ=0.9) sobre `q`. Seleccionable en `redes.yaml`.
- Modelos: `mlp` (ventana aplanada) y `lstm`/`gru` (codificador secuencial + cabeza densa).

## Contrato de configuración (--set, --config, sufijos)

- Todo parámetro de modelado u operación está en `config/*.yaml` (cada archivo documenta sus parámetros en un
  encabezado). Los scripts no tienen valores de modelado fijos en código.
- Todo script principal (`preparar_series`, `referencias`, `busqueda`, `semillas`, `entrenar`, `valor_pronostico`,
  `descriptivo`, `dimensionamiento`, `figuras_parteB`, `tabla_comparacion`, `ejecutar_parteB`) acepta
  `--set clave=valor` (repetible, claves con puntos, valor con `yaml.safe_load`) y `--config RUTA` (yaml principal).
  La implementación única es `src/configuracion.py` (`aplicar_sets_multi`, `cargar_configs`, `repartir_sets`).
  El espacio de claves de cada script es `configuracion.ESPACIOS`; una clave inexistente es un error con la lista de
  claves válidas, y un valor de tipo distinto del actual también.
- `ejecutar_parteB.py` reenvía cada `--set` a todos los scripts de la ejecución que contienen la clave (p. ej. `tau` va
  a las referencias y a las redes). Las claves `demo.*` las usa el orquestador.
- `redes.yaml` + `mejor_<familia>.yaml` se combinan (el segundo encima); `busqueda.py` reescribe el segundo
  conservando su encabezado y comentarios.
- Contrato de sufijos: `--sufijo S` agrega S a los archivos de salida (`q3_resumen_demo.csv`,
  `pred_mlp_semillas_prueba_demo.parquet`, ...); `--pred-sufijo S` hace que valor_pronostico, dimensionamiento,
  tabla_comparacion y figuras_parteB lean las predicciones/modelos/historiales con ese sufijo (las referencias son
  siempre las finales). `--demo` usa `_demo`; con `--set` sin sufijo explícito la salida lleva `_mod`; `--completo`
  escribe los archivos finales. Las figuras de la demo van a `resultados/figuras_demo/` (`--figuras-dir`).
- Salvo las lecturas de `--pred-sufijo`, la forma de los archivos (columnas de las predicciones, `q3_*`, etc.) no cambió.
  `metricas.resumen_por_horizonte` etiqueta el bloque total como `h1-<H>` (H = horizonte; con el valor por defecto
  sigue siendo `h1-30`); `bloques_horizonte` y `mase_m` salen de `evaluacion.yaml` vía `particiones.fijar_config`.

