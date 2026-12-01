# Módulo 1, Parte B: redes neuronales, pérdida de conteo y cuantílica, y valor del pronóstico

*Integrante 2. La fundamentación matemática (arquitecturas, pérdidas y métricas) está en
[`fundamentacion_parteB.md`](fundamentacion_parteB.md). Todas las cifras se regeneran con
`python modulo1_demanda/ejecutar_parteB.py --completo`; la demostración (< 2 min) se lanza con `--demo`.*

> La numeración de figuras y tablas (B-x) es provisional y se ajustará al integrar el reporte.

## 1. Metodología

### 1.1 Datos y particiones (compartidos con la Parte A)

Se usan las mismas series diarias de pasajeros por ruta (`data/processed/series_diarias.parquet`)
y las mismas particiones para todos los modelos del módulo.

- **Días no confiables**: se tratan como dato faltante (NaN), no como demanda cero. Son de dos tipos.
  - **Huecos globales de reporte**: el periodo del 30-nov-2025 al 1-ene-2026 (33 días con
    60 a 14 000 registros, frente a unos 35 000 normales), cierres de mes parciales y el último día
    de la base. Suman 44 días.
  - **Cortes de reporte por ruta**: días en que una ruta reporta menos del 15 % de la mediana de
    sus 28 días previos. Ejemplo: Medellín→Rionegro reporta 0 pasajeros del 17 al 30-mar-2026.
    Suman 240 ruta-días en 41 rutas.

  Los NaN no se usan como objetivo. En las entradas se imputan con el mismo día de la semana
  anterior y se añade una bandera de faltante.
- **Rutas**: se evalúan las 10 rutas con más pasajeros que tienen pasajeros en al menos el 90 % de
  los días confiables. Se excluyó Cali→Puebloviejo, cuyo destino está mal codificado. Todos los
  modelos (redes y regresión de referencia) **entrenan con las 100 rutas principales**: con menos
  de un año de historia, un modelo por ruta tendría unos 300 ejemplos, y un modelo global con
  *embedding* de ruta comparte entre rutas los patrones de calendario.
- **Origen rodante**, horizonte H = 30 días con pronóstico directo:
  - **Validación**: 9 orígenes semanales, del 31-ago al 26-oct-2025.
  - **Prueba**: 4 orígenes, del 8-feb al 1-mar-2026. El horizonte del cuarto origen abarca
    nominalmente del 2 al 31-mar, con el 31-mar enmascarado como incompleto; los objetivos válidos
    llegan hasta el 30-mar y cubren el puente festivo de San José (21 al 23 de marzo) y el inicio
    de Semana Santa (Domingo de Ramos 29 y Lunes Santo 30 de marzo), que es la temporada alta del
    conjunto de prueba. El fin de año no puede evaluarse porque cae en el hueco de reporte de
    diciembre.

### 1.2 Arquitecturas y salida

- **MLP con ventana de rezagos** y **red recurrente** (la búsqueda elige entre LSTM y GRU),
  ambas con pronóstico directo de las 30 salidas (Figura B-3).
- **Salida relativa al ingenuo estacional**: $\mu_h = b_h\,e^{3\tanh(a_h/3)}$. Aquí $b_h$ es la
  media de las últimas 4 observaciones del mismo día de la semana (o la última, según el
  hiperparámetro `base`), y la red aprende una corrección multiplicativa.
- El cuantil 0,9 se obtiene como $q_h=\mu_h+b_h\,\mathrm{softplus}(c_h)$, lo que garantiza
  $q\ge\mu$ (sin cruce de cuantiles).

### 1.3 Pérdida

- **Para la media**: log-verosimilitud negativa Poisson o binomial negativa, más λ × pinball
  (τ = 0,9) para el cuantil. La búsqueda eligió la binomial negativa en ambas familias, coherente
  con la sobredispersión de los conteos.
- **Escalado de la NLL**: se divide por la escala de cada ruta para que el gradiente no dependa del
  tamaño de la ruta (ver hallazgo 2 en §6).

### 1.4 Búsqueda de hiperparámetros y presupuesto (regla de comparación justa)

- **Método**: Optuna con muestreador TPE (Akiba et al., 2019; Bergstra et al., 2011), semilla 0,
  optimizando con AdamW (Loshchilov & Hutter, 2019; o Adam, Kingma & Ba, 2015). El objetivo es el
  MAE medio en los orígenes de validación, y el conjunto de prueba no interviene.
- **Por qué TPE y no una malla**: el espacio tiene 13 dimensiones mixtas, y con un presupuesto fijo
  TPE explora mejor las dimensiones influyentes (Figura B-5).
- **Espacio de búsqueda**:
  - L ∈ {14, 21, 28, 42}; capas, unidades, dropout, *weight decay*, tasa de aprendizaje y lote.
  - Pérdida, tipo de salida, base, λ y dimensión del *embedding*.
  - Para la red recurrente, además la celda (LSTM o GRU).
- **Parada temprana**: en validación se usa una validación interna (los últimos 30 días antes del
  corte). En prueba se reentrena con todos los datos hasta el corte durante un número **fijo de
  pasos de gradiente**, igual al mejor encontrado en validación con la misma semilla. Así se evita
  usar como validación interna enero de 2026, recién salido del hueco de reporte.

El presupuesto de búsqueda y la complejidad de cada modelo se resumen en la Tabla B-1.

**Tabla B-1.** Presupuesto de búsqueda y complejidad. Fuente: `resultados/busqueda_*.csv`,
`resultados/semillas_*.csv`.

| Familia | Configuraciones probadas | Tiempo de búsqueda | Mejor configuración (validación) | Parámetros entrenables |
|---|---|---|---|---|
| Naive estacional | 0 (sin hiperparámetros) | 0 s | — | 0 |
| Regresión Poisson (rezagos + calendario) | 12 (α × n.º de rezagos) | 30 s | α = 0,3; 28 rezagos | 4 140 (30 × 138) |
| MLP | 40 | 568 s | L = 28; 3 × 32 unidades; dropout 0,18; NB; salida relativa (media de 4 semanas) | 23 776 |
| RNN (GRU elegida) | 40 | 396 s | GRU de 3 capas con 128 unidades + 2 capas densas de 256; L = 42; dropout 0,16; NB | 438 592 |

Cada configuración final se entrenó con **30 semillas** (0 a 29). Esto tomó 482 s para el MLP y
309 s para la GRU en una RTX 3060.

## 2. Resultados en prueba

Las Tablas B-2 y B-3 resumen el desempeño agregado y por bloque de horizonte en el conjunto de
prueba, mientras que la Tabla B-4 presenta el desglose por ruta (ilustrado en la Figura B-1).

**Tabla B-2.** Métricas en el bloque de prueba (4 orígenes × 30 días × 10 rutas, días válidos).
Para las redes: media ± desviación estándar [mín; máx] entre 30 semillas. Las referencias son
deterministas. Fuente: `resultados/tabla_comparacion_prueba.csv`.

| Modelo | MAE | RMSE | MASE | Pérdida cuantílica (τ = 0,9) | Cobertura del P90 |
|---|---|---|---|---|---|
| Naive estacional | **627,5** | 1009,8 | **0,758** | 237,1 | 0,962 |
| Regresión Poisson | 655,7 | 1002,0 | 0,770 | 249,8 | 0,937 |
| MLP | 692,3 ± 36,1 [664,5; 851,1] | **962,7 ± 42,0** [929,0; 1152,3] | 0,925 ± 0,053 [0,882; 1,128] | **162,0 ± 8,3** [153,0; 197,8] | **0,903 ± 0,043** [0,712; 0,971] |
| GRU | 691,5 ± 19,2 [653,3; 729,9] | 966,4 ± 32,1 [914,4; 1024,6] | 0,927 ± 0,034 [0,888; 1,025] | 166,3 ± 5,9 [156,7; 184,9] | 0,883 ± 0,058 [0,743; 0,952] |

**Tabla B-3.** MAE por bloque de horizonte en prueba. Fuente: la misma de la Tabla B-2.

| Modelo | Días 1–7 | Días 8–14 | Días 15–30 |
|---|---|---|---|
| Naive estacional | 470 | 545 | 736 |
| Regresión Poisson | 491 | 586 | 762 |
| MLP | 535 ± 45 | 592 ± 48 | 809 ± 37 |
| GRU | 543 ± 19 | 597 ± 26 | 802 ± 30 |

**Tabla B-4.** Métricas por ruta en el bloque de prueba (h = 1–30; para las redes: media ± desviación
estándar entre 30 semillas). Fuente: `resultados/tabla_comparacion_por_ruta_prueba.csv`.

| Ruta | Naive (MAE / RMSE / MASE) | Poisson (MAE / RMSE / MASE) | MLP (MAE / RMSE / MASE) | GRU (MAE / RMSE / MASE) |
|---|---|---|---|---|
| 05001-05615 Medellín → Rionegro | 170,9 / 333,9 / 0,589 | 181,5 / 348,0 / 0,625 | 449,1 ± 94,6 / 494,1 ± 78,6 / 1,548 ± 0,326 | 454,9 ± 117,6 / 511,4 ± 91,2 / 1,567 ± 0,405 |
| 11001-15759 Bogotá → Sogamoso | 386,8 / 652,2 / 0,456 | 592,0 / 773,2 / 0,697 | 564,6 ± 81,5 / 767,9 ± 72,8 / 0,665 ± 0,096 | 580,5 ± 100,1 / 787,1 ± 98,2 / 0,684 ± 0,118 |
| 11001-25307 Bogotá → Girardot | 630,2 / 927,7 / 0,613 | 694,4 / 955,0 / 0,675 | 613,8 ± 89,9 / 884,9 ± 70,3 / 0,597 ± 0,087 | 592,2 ± 68,0 / 885,7 ± 32,6 / 0,576 ± 0,066 |
| 11001-25740 Bogotá → Sibaté | 1811,4 / 2301,0 / 1,060 | 2009,8 / 2394,8 / 1,176 | 1649,5 ± 70,6 / 1943,8 ± 93,0 / 0,965 ± 0,041 | 1651,9 ± 73,9 / 1952,7 ± 97,3 / 0,966 ± 0,043 |
| 11001-76001 Bogotá → Cali | 575,4 / 757,9 / 0,839 | 612,6 / 740,2 / 0,893 | 553,1 ± 65,4 / 739,9 ± 63,4 / 0,807 ± 0,095 | 550,7 ± 31,7 / 745,1 ± 36,7 / 0,803 ± 0,046 |
| 15759-11001 Sogamoso → Bogotá | 372,4 / 534,7 / 0,575 | 387,3 / 526,5 / 0,598 | 734,7 ± 112,6 / 832,3 ± 99,5 / 1,134 ± 0,174 | 748,6 ± 145,2 / 851,7 ± 130,6 / 1,156 ± 0,224 |
| 25307-11001 Girardot → Bogotá | 676,8 / 964,9 / 0,871 | 643,5 / 783,8 / 0,828 | 714,8 ± 107,0 / 960,4 ± 106,5 / 0,920 ± 0,138 | 662,9 ± 142,5 / 898,1 ± 144,8 / 0,853 ± 0,183 |
| 52356-76001 Ipiales → Cali | 459,1 / 616,7 / 0,826 | 367,0 / 550,8 / 0,660 | 446,5 ± 43,2 / 614,9 ± 52,6 / 0,803 ± 0,078 | 458,3 ± 28,6 / 619,1 ± 49,5 / 0,824 ± 0,052 |
| 73001-11001 Ibagué → Bogotá | 653,6 / 902,6 / 1,031 | 466,3 / 670,1 / 0,735 | 620,6 ± 125,0 / 850,6 ± 136,1 / 0,979 ± 0,197 | 628,2 ± 135,2 / 852,8 ± 184,5 / 0,991 ± 0,213 |
| 76001-11001 Cali → Bogotá | 478,9 / 670,2 / 0,717 | 543,7 / 655,9 / 0,814 | 552,9 ± 53,0 / 701,4 ± 60,8 / 0,828 ± 0,079 | 564,8 ± 29,9 / 716,6 ± 39,3 / 0,845 ± 0,045 |

**Lectura.**

1. **Pronóstico puntual.** En el agregado (Tabla B-2), ninguna red supera a las referencias en MAE
   ni en MASE: ni siquiera la mejor semilla de la GRU (653,3) alcanza al naive estacional (627,5).
   En RMSE las redes sí son mejores (≈ 963 frente a 1010), porque cometen menos errores muy
   grandes en los picos de demanda. Por ruta (Tabla B-4 y Figura B-1), las redes mejoran al naive
   en Bogotá→Sibaté, Bogotá→Girardot, Bogotá→Cali, Girardot→Bogotá (GRU), Ipiales→Cali y
   Ibagué→Bogotá, pero pierden en Medellín→Rionegro y Sogamoso→Bogotá (rutas más estables o con
   cambios de tendencia cercanos al corte).
2. **Cuantil alto.** Aquí las redes son claramente superiores. La pérdida cuantílica baja un 32 %
   (162 frente a 237), y la cobertura del P90 queda cerca del 0,90 nominal. El P90 de las
   referencias se construye con un factor empírico que resulta demasiado ancho (cobertura 0,96):
   cubre de más a costa de muchas sillas vacías.
3. **Error por horizonte** (Tabla B-3 y Figura B-2). Crece con h para todos los modelos. El pico en
   h ≈ 20–23 y 27–30 corresponde al puente de San José y al inicio de Semana Santa (origen
   1-mar-2026), que ningún modelo anticipa del todo. La variable de festivo existe, pero en la
   historia de entrenamiento solo hay 10 meses y ningún Semana Santa completo, salvo el de 2025,
   que es el primer mes de la base y no tiene historia previa.
4. **Variabilidad entre semillas** (Figura B-6). La GRU es más estable en prueba que el MLP
   (desviación estándar del MAE de 19 frente a 36), aunque en validación una semilla de la GRU
   divergió (MAE de 1238). Esto confirma por qué no basta con reportar una sola corrida.
5. **Curvas de aprendizaje** (Figura B-4). La pérdida de validación se estanca en pocas épocas
   (5 a 20) mientras la de entrenamiento sigue bajando. El problema está limitado por los datos
   (unos 10 meses), no por la capacidad del modelo.

**Figuras.** Todas se generan en `figuras/`.

| Figura | Archivo | Contenido |
|---|---|---|
| B-1 | `pronostico_vs_real_panel.png`, `pronostico_vs_real_panel_ultimo.png` y una por ruta | Pronóstico frente a demanda real, con la banda μ–P90 de la red. La versión `_ultimo` contiene la temporada alta (San José y Semana Santa). |
| B-2 | `error_por_horizonte.png` | MAE y MASE para cada h = 1…30, con la banda mín–máx entre semillas. |
| B-3 | `arquitectura_mlp.png`, `arquitectura_rnn.png` | Diagrama de cada arquitectura. |
| B-4 | `curvas_aprendizaje_mlp.png`, `curvas_aprendizaje_rnn.png` | Curvas de aprendizaje con la época de parada temprana. |
| B-5 | `busqueda_mlp.png`, `busqueda_rnn.png` | MAE de validación de cada configuración probada. |
| B-6 | `comparacion_semillas.png` | Diagramas de caja de las 30 semillas frente a las referencias. |
| B-7 | `q3_costos.png`, `q3_barras.png` | Valor del pronóstico (Pregunta 3). |

## 3. Pregunta de negocio 3: valor del pronóstico

### 3.1 Supuestos y método

- **Parámetros**: vienen de `config/operacion.yaml`, versión provisional de la Parte A. Ocupación
  objetivo 0,85; capacidad según la clase de vehículo; tiempo de ciclo igual a ida y regreso a
  55 km/h más 0,5 h de alistamiento por extremo; 18 h de operación.
- **Dimensionamiento**: despachos = ⌈d / (capacidad · ocupación)⌉ y
  vehículos = ⌈despachos / vueltas por día⌉, con d igual al pronóstico puntual μ o al P90.
- **Sin atender y sobrantes**: pasajeros sin atender = max(0, y − sillas ofrecidas).
  Vehículos-día sobrantes = max(0, vehículos planeados − vehículos que la demanda real exigía).
- **Modelos comparados**: la mejor red en prueba (GRU, con sus 30 semillas) y la mejor referencia
  (naive estacional), sobre los 4 orígenes de prueba.

### 3.2 Resultados

La Tabla B-5 resume los pasajeros sin atender y los vehículos-día sobrantes en prueba.

**Tabla B-5.** Valor del pronóstico en el periodo de prueba (4 orígenes × 30 días × 10 rutas;
la demanda real exigía 95 245 vehículos-día). Fuente: `resultados/q3_resumen.csv`.

| Modelo | Dimensiona con | % pasajeros sin atender | Pasajeros sin atender | Vehículos-día sobrantes | Vehículos-día faltantes |
|---|---|---|---|---|---|
| Naive estacional | μ (puntual) | 2,95 % | 107 960 | 9 805 | 6 395 |
| Naive estacional | P90 | 0,36 % | 13 248 | 54 238 | 615 |
| GRU (30 semillas) | μ (puntual) | 4,19 ± 1,61 % | 153 397 ± 58 799 | 8 219 ± 2 747 | 10 084 ± 2 946 |
| GRU (30 semillas) | P90 | 0,68 ± 0,27 % | 24 767 ± 9 930 | 28 013 ± 6 367 | 1 756 ± 918 |

### 3.3 Decisión según el costo relativo (Figura B-7)

- **Costo total**: c_u por pasajero sin atender más c_v por vehículo-día sobrante. Se barre la
  razón r = c_v / c_u.
- **Conexión con el problema del vendedor de periódicos** (fundamentación, §5): el cuantil óptimo
  es τ* = c_u / (c_u + c_v / A), con A ≈ 64 sillas efectivas por vehículo-día. Dimensionar con el
  P90 es óptimo cuando un vehículo-día sobrante cuesta lo mismo que unos 7 pasajeros perdidos.
- **Qué opción gana según r**:
  - r ≤ 0,2 (perder un pasajero es muy caro): gana el P90 del naive, que casi no deja a nadie en
    tierra.
  - 0,5 ≤ r ≤ 3: gana el **P90 de la red**. Cubre casi lo mismo (0,7 % sin atender) con **la mitad
    de vehículos-día sobrantes** que el P90 del naive (28 000 frente a 54 000).
  - r ≥ 5: gana el **pronóstico puntual del naive**. La ocupación objetivo del 85 % ya funciona
    como colchón de capacidad: dimensionar μ / 0,85 equivale a un cuantil por encima de la media.
- **Recomendación**: dimensionar con un cuantil alto **de la red** si la empresa valora la pérdida
  de un pasajero (ingreso más daño reputacional) en al menos un tercio del costo de un
  vehículo-día ocioso. Si no, el naive puntual con ocupación del 85 % es suficiente.

### 3.4 ¿Justifica la red su complejidad?

- **Para el pronóstico puntual, no.** Es más compleja (23 776 a 438 592 parámetros frente a 0),
  más costosa (unos 15 min de búsqueda y unos 13 min para las 30 semillas frente a segundos) y no
  más precisa. Su diferencia de costo con el naive es indistinguible del ruido entre semillas.
- **Para el cuantil alto, sí.** Con r = 10, su P90 cuesta en promedio 250 000 unidades menos que el
  P90 del naive, más de 2 desviaciones estándar entre semillas, y gana en las 30 semillas. El valor
  de la red está en **cuantificar la incertidumbre**, no en mejorar la media.

## 4. Limitaciones específicas de la Parte B

- **Poca historia**: menos de un año de datos, sin un ciclo anual completo, y con el fin de año
  perdido en el hueco de reporte. La estacionalidad anual no se puede aprender, y por eso el
  calendario (festivos, Semana Santa) aporta poco.
- **Pocos orígenes de prueba**: solo 4, porque la base termina el 7-abr-2026 y el horizonte es de
  30 días. Las diferencias entre las referencias (628 frente a 656) son del orden de la
  variabilidad entre semillas de las redes.
- **Días festivos marcados como incompletos**: el umbral global también marca el Viernes Santo de
  2025 (18-abr, 16 000 registros) y del 31-mar al 5-abr-2026. Puede tratarse de caídas reales de
  despachos en días santos y no de fallas de reporte. Hay que revisarlo con la Parte A.
- **Demanda limitada por la oferta**: la demanda observada está censurada por la oferta. El P90
  aprende la variabilidad de lo observado, no de la demanda latente.
- **Parámetros operativos provisionales**: se sustituirán por los valores con su norma citada de
  la Parte A. El análisis de la Pregunta 3 se recalcula con un solo comando.

## 5. Discusión: aprendizajes

1. **Primero la calidad de los datos.** Dos tipos de huecos de reporte (global y por ruta) movían
   el MAE más que cualquier hiperparámetro. Por ejemplo, el corte de Medellín→Rionegro aparecía
   como un "error" de 3 000 pasajeros diarios. Tratar estos días como faltantes y no como ceros fue
   la decisión más importante del módulo.
2. **Un modelo global entrenado con 100 rutas** redujo el sobreajuste frente a entrenar solo con
   las 10 rutas evaluadas, tanto en las redes como en la regresión.
3. **La salida relativa al naive** convierte la red en un modelo de correcciones: arranca en la
   referencia y solo se aleja si los datos lo justifican. Aun así, con 10 meses de historia, la
   corrección aprendida no generaliza mejor que la referencia en la media.
4. **Las pérdidas de conteo necesitan normalización** cuando las rutas difieren en escala (de 80 a
   5 000 pasajeros por día).
5. **Con 30 semillas cambian las conclusiones.** Con una sola semilla habríamos podido reportar
   que la red "empata" con la referencia (mejor semilla: 653) o que pierde por mucho (peor: 851).

## 6. Cacería de la alucinación (Parte B)

Los tres hallazgos ocurrieron al usar agentes de IA (Claude) para escribir el código de este
módulo. Las verificaciones y el código corregido se documentan en el repositorio.

### Hallazgo B-1 (código): la detección de días incompletos dejaba sin marcar el hueco de diciembre

1. **Prompt (literal, extracto)**: «Detecta días incompletos de forma automática y documentada:
   total global de registros del día < `umbral_incompleto` (config, por defecto 0.6) × mediana
   móvil centrada de 28 días del total global […]».
2. **Respuesta de la IA**: implementó una mediana móvil iterada sobre los días no marcados y
   afirmó que «así un hueco más largo que la ventana también se detecta». Su reporte decía: «Los
   días del 4 al 13 de dic. no quedan marcados».
3. **Sospecha**: esos días tenían unos 130 registros, frente a unos 35 000 normales. Era imposible
   que fueran días completos.
4. **Evidencia**: dentro de un hueco de 33 días, más largo que la ventana de 28, la mediana centrada
   se calcula casi solo con días del propio hueco. La referencia queda baja y ningún día cae por
   debajo de 0,6 veces ella. Lo comprobamos con el conteo diario de registros por fecha (`awk`
   sobre el CSV crudo).
5. **Corrección**: arrancar marcando los días por debajo de 0,6 veces la mediana **global** y luego
   iterar. Quedan marcados los 33 días del hueco.
6. **Lección**: validar los marcadores contra un conteo independiente y mirar la serie antes de
   modelar. "Se itera hasta converger" no garantiza converger a lo correcto.

### Hallazgo B-2 (conceptos y código): «Poisson entrena mal con estos datos; usar binomial negativa»

1. **Prompt**: «`perdidas.py`: `nll_poisson(y, mu, mask)`, `nll_negbin(y, mu, alpha, mask)` […]
   Verifica […] que la pérdida baja».
2. **Respuesta de la IA**: «Con los datos reales (miles de pasajeros por día) Poisson entrenó mal:
   la pérdida de validación subió de 3236 a más de 24000 y quedó como mejor la época 0. Con
   negbin baja de forma estable». Cambió el valor por defecto a la binomial negativa.
3. **Sospecha**: la Poisson es una verosimilitud válida para conteos. Que diverja indica un problema
   numérico, no de especificación.
4. **Evidencia (derivación)**: con $\mu = s_r\,\mathrm{softplus}(a)$,
   $\partial\mathcal{L}_{\text{Pois}}/\partial a = s_r\,\sigma(a)\,(1-y/\mu)$. El gradiente es
   proporcional a la escala de la ruta ($s_r$ ≈ 3 000 a 5 000) y desborda el paso de Adam
   (Kingma & Ba, 2015) en las rutas grandes. La binomial negativa lo atenúa porque su dispersión
   aprendida reduce el peso de los errores.
5. **Corrección**: dividir la NLL de cada objetivo por $s_r$, que es una verosimilitud ponderada.
   Después, Poisson entrena de forma estable (la pérdida baja de forma monótona). La binomial
   negativa sigue siendo la elegida por la búsqueda, pero ahora por desempeño y no por un error
   numérico.
6. **Lección**: ante un "el modelo X no sirve", derivar el gradiente antes de aceptar la
   explicación. Una divergencia suele ser de escala.

### Hallazgo B-3 (código y datos): «las redes apenas superan a la media; es por la poca historia, no un error»

1. **Prompt**: «Verifica […] que las predicciones tienen sentido».
2. **Respuesta de la IA**: «Las redes apenas superan a la media por ruta […] La causa es la poca
   historia, con huecos de calendario; no es un error de código».
3. **Sospecha**: en la figura de pronóstico frente a real (origen 1-mar-2026), Medellín→Rionegro
   caía a 0 pasajeros durante 14 días seguidos, y el error se disparaba en h ≥ 20 para todos los
   modelos.
4. **Evidencia**: una ruta de unos 3 000 pasajeros diarios no pasa a 0 por demanda. El conteo crudo
   muestra 0 despachos del 17 al 30-mar en esa ruta, mientras el resto del sistema reportaba con
   normalidad. Es un corte de reporte que se estaba tratando como demanda real.
5. **Corrección**: detectar cortes por ruta (`umbral_corte_ruta`), con 240 ruta-días marcados, y
   re-ejecutar todo el pipeline. El MAE del naive en prueba pasó de 678 a 628, y la comparación
   entre modelos se mantuvo en la misma dirección.
6. **Lección**: "no es un error de código" es una afirmación que hay que demostrar. La comprobación
   que lo habría evitado es graficar pronóstico frente a real **por ruta** antes de agregar
   métricas.

## 7. Uso de IA (Parte B)

Trabajé con Claude como orquestador. Agentes subordinados escribieron el código a partir de
especificaciones con contratos de datos explícitos (`DISENO_PARTE_B.md`). Los prompts principales
fueron:

1. Construcción de las series, del calendario de festivos, de las particiones con origen rodante,
   de las métricas y de las referencias provisionales.
2. Pérdidas (Poisson, binomial negativa y pinball), modelos MLP y RNN, y entrenamiento con parada
   temprana.
3. Mejoras: modelo global con 100 rutas, NLL escalada y salida relativa al naive.
4. Búsqueda Optuna, protocolo de pasos fijos y 30 semillas.
5. Pregunta 3 y figuras.

Toda decisión de modelado y toda cifra reportada fueron revisadas contra los datos y las figuras.
Los tres hallazgos de §6 salieron de esa revisión. La IA aceleró sobre todo la escritura de código
repetitivo (CLI, figuras). Las decisiones que más cambiaron el resultado (huecos por ruta,
escalado de la pérdida, protocolo de pasos fijos) surgieron de inspeccionar los resultados, no de
la IA.

## Referencias adicionales (APA 7)

Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. En *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining* (pp. 2623–2631). ACM. https://doi.org/10.1145/3292500.3330701

Bergstra, J., Bardenet, R., Bengio, Y., & Kégl, B. (2011). Algorithms for hyper-parameter optimization. En *Advances in Neural Information Processing Systems 24* (pp. 2546–2554). Curran Associates.

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. En *3rd International Conference on Learning Representations (ICLR)*. https://doi.org/10.48550/arXiv.1412.6980

Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. En *7th International Conference on Learning Representations (ICLR)*. https://doi.org/10.48550/arXiv.1711.05101
