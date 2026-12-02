# Módulo 2: Datos, partición sin fuga, modelo de referencia y CNN desde cero

*La fundamentación matemática (convolución, *pooling*, normalización por lotes, *softmax* y entropía cruzada, regresión logística, intervalo *bootstrap* y verificación de fuga) está en [`fundamentacion_parteA.md`](fundamentacion_parteA.md). Las cifras de este documento se regeneran con `python modulo2_conduccion/ejecutar_parteA.py --completo` (usa `resultados/features_resnet18.npz`, sin GPU ni dataset); la demostración rápida se lanza con `--demo`.*

> La numeración de figuras y tablas es provisional y se ajustará al integrar el reporte final del equipo.

---

## 1. Caso de uso

**Quién recibe la alerta y cuándo.** El conductor recibe una alerta sonora o visual en cabina, mientras maneja, cuando el sistema detecta una conducta de riesgo (escribir en el teléfono, hablar por teléfono u otros comportamientos riesgosos). El supervisor de flota recibe después un registro del evento (hora, ruta y tipo de conducta), no un flujo de video.

**Qué acción desencadena.** La alerta busca que el conductor retome la atención. El registro alimenta medidas preventivas (capacitación y conversación con el conductor), no sanciones automáticas.

**Restricciones del vehículo.** Cámara de tipo celular o de cabina, cómputo limitado a bordo y baja latencia. Como supuesto del equipo, la decisión debe tomarse en menos de un segundo por imagen [PENDIENTE: justificar este supuesto]. El modelo de transferencia final tiene 11,2 millones de parámetros, manejable en un dispositivo de borde moderno; la CNN desde cero tiene 238 109.

---

## 2. Datos y análisis descriptivo

### 2.1 Fuente, conteo y construcción

Se usa el *Multi-Class Driver Behavior Image Dataset* (Afridi et al., 2025), descrito en *Data in Brief*. El artículo declara como repositorio Zenodo (DOI `10.5281/zenodo.14908802`, archivo de 2,6 GB); el enunciado del curso cita Mendeley (DOI `10.17632/mzb4b6dff3.1`, versión 1, noviembre de 2024). Como no podía asumirse que ambos contuvieran lo mismo, se descargó el archivo de Zenodo y se verificó el SHA-256 de las 7 276 imágenes de `particiones.csv`: **coinciden las 7 276** (`src/preparar_colab.py`). El año del enunciado (2024) tampoco corresponde al artículo, que es de 2025.

El artículo declara 7 286 imágenes; se pudieron leer 7 276 (10 archivos corruptos: 4 de `Turning` y 6 de `Other`).

**Tabla 1.** Imágenes por clase y partición. Fuente: `resultados/distribucion_clase_particion.csv`.

| Clase | Imágenes | % del total | Entrenamiento | Validación | Prueba |
|---|---|---|---|---|---|
| Safe Driving | 1 679 | 23,1 | 1 146 | 223 | 310 |
| Turning | 1 339 | 18,4 | 937 | 200 | 202 |
| Texting on Phone | 1 561 | 21,5 | 1 119 | 249 | 193 |
| Talking on the Phone | 1 513 | 20,8 | 1 068 | 241 | 204 |
| Other | 1 184 | 16,3 | 820 | 181 | 183 |
| **Total** | **7 276** | 100 | 5 090 | 1 094 | 1 092 |

**Resolución.** El artículo afirma que cada imagen mide 400×600 píxeles y, en otra sección, que todas se redimensionaron a 224×224. Los datos no concuerdan: el 91,1 % (6 629) mide 640×480; hay 183 imágenes de 683×384 en formato PNG con nombres de archivo que empiezan por una fecha de 2019 (el artículo dice que todo se recolectó en octubre de 2024 en formato JPEG), y fotografías de teléfono de hasta 4096×3072 (por ejemplo, 182 de 3072×4096 y 135 de 2460×3280). Esta inconsistencia entre la documentación y los datos debe quedar registrada.

**Construcción y aumento de datos.** Según el artículo, 178 conductores fueron fotografiados en Dhaka con dos teléfonos (iPhone 11 y Moto Edge 50 Fusion), con etiquetado manual en cinco clases. El artículo se contradice sobre el aumento: la sección 3.3 dice que se aplicó en línea durante el entrenamiento (rotación hasta 15°, volteo horizontal, brillo y recorte aleatorio), mientras que la sección 3.4 y la Tabla 2 muestran variantes guardadas en disco (rotación y zoom, volteo horizontal y vertical, brillo, cizalla, escala y desplazamiento) «en la misma carpeta de su clase original». Además, su diagrama de flujo (Fig. 1) coloca el aumento **antes** de la división en entrenamiento, validación y prueba, lo que, si se aplicó así, implica fuga. Su matriz de confusión (Fig. 2) suma exactamente 1 500 por clase, es decir 7 500 imágenes, más que el conjunto completo, y no describe el modelo ni el protocolo; por eso no se usa como referencia.

### 2.2 Procedencia probable de las imágenes

El 91,1 % de las imágenes es JPEG de 640×480 con nombres `img_N.jpg`, con `N` entre 0 y 102 129. Ese formato (resolución, patrón de nombres y un rango de numeración cercano a los 102 150 archivos de la competencia) **coincide con el de *State Farm Distracted Driver Detection*** (State Farm, 2016), que el propio artículo cita como referencia [7] y describe como un conjunto de entornos escenificados. Ese conjunto contiene 22 424 imágenes etiquetadas de solo 26 conductores, con cuadros consecutivos casi idénticos. Solo cerca del 6 % de las imágenes (`IMG_2024…`, fotos de teléfono de alta resolución) parece de producción propia de los autores.

Esto es una **hipótesis fuerte, no demostrada**: no se comparó imagen por imagen con el original. Si fuera cierta, tendría dos consecuencias:

1. La descripción del artículo (7 286 imágenes tomadas en Dhaka con 178 conductores) no corresponde a la mayor parte del conjunto, y deben revisarse las condiciones de uso de los datos originales.
2. Las particiones se hicieron agrupando copias casi idénticas, pero **no por conductor**. Con solo 26 conductores en la mayor parte de los datos, los mismos conductores aparecen en entrenamiento, validación y prueba, y las métricas de prueba miden en buena medida el reconocimiento de conductores y escenas ya vistos, no la generalización a conductores nuevos.

Una verificación posible: descargar `driver_imgs_list.csv` de la competencia, que asigna a cada `img_N.jpg` un identificador de conductor, recuperar ese identificador para las 6 629 imágenes y repetir la evaluación dejando conductores completos fuera de entrenamiento.

### 2.3 Análisis descriptivo

**Balance de clases.** Desbalance moderado: la razón entre la clase mayor (`Safe Driving`, 1 679) y la menor (`Other`, 1 184) es 1,42, por lo que se reporta el $F_1$ macro junto con la exactitud. La partición es 70,0 / 15,0 / 15,0 %, pero la prueba no es proporcional por clase: `Safe Driving` es el 28,4 % de la prueba y el 23,1 % del total, porque se particionó por clústeres. Un clasificador que siempre dijera `Safe Driving` tendría 28 % de exactitud en prueba.

**Tabla 2.** Iluminación (brillo medio, escala 0–255) y orientación por clase. Fuente: `resultados/resumen_iluminacion_por_clase.csv`, `resultados/iluminacion_resolucion.csv`.

| Clase | Media | Desv. est. | Percentil 5 | % verticales |
|---|---|---|---|---|
| Safe Driving | 93,6 | 13,0 | 79,2 | 5,8 |
| Turning | 95,1 | 13,6 | 80,3 | 5,3 |
| Texting on Phone | 91,8 | 11,5 | 76,8 | 2,1 |
| Talking on the Phone | 93,1 | 11,7 | 77,7 | 2,6 |
| Other | 98,9 | 16,3 | 79,1 | 9,2 |

Las clases se diferencian poco en brillo (7 puntos como máximo frente a una dispersión de 12 a 16 dentro de cada clase) y casi no hay imágenes oscuras (percentil 5 de 76,8 o más en todas), aunque el artículo menciona imágenes nocturnas. Es una medida cruda y debe comprobarse mirando las imágenes más oscuras [PENDIENTE]. `Other` es la clase más brillante, la más variable y la que tiene más imágenes verticales.

**Ángulo, tipo de vehículo y encuadre.** En `figuras/ejemplos_por_clase.png` (cuatro ejemplos aleatorios por clase) se observa que la gran mayoría de las imágenes son de 640×480 y muestran el interior de un automóvil con la cámara fija en el costado del copiloto o en el tablero, de perfil o de tres cuartos, con el conductor casi completo (torso, brazos, volante) y a veces el teléfono visible en la mano o junto a la oreja. Una minoría son fotografías de mayor resolución (por ejemplo 2395×2938, 3072×4096 y 4032×3024) tomadas dentro de un bus, con el conductor de frente o en tres cuartos sentado ante un volante grande y encuadre más cercano; hay además imágenes de 683×384 de una cámara distinta con marca de tiempo. El conductor suele verse completo o casi completo, aunque en algunas imágenes de `Turning` queda parcialmente tapado o girado. Estas variables no se miden automáticamente; la descripción es una inspección visual de 20 ejemplos y no es representativa del conjunto.

**Duplicados.** No hay duplicados exactos por SHA-256. El agrupamiento por *dHash* (Hamming ≤ 2) produjo 3 341 clústeres para 7 276 imágenes, con uno de hasta 126. Hay 79 clústeres con etiquetas mezcladas: imágenes casi idénticas con clases distintas, que pueden ser ruido de etiquetas o fusiones erróneas del hash por encadenamiento (véase la fundamentación, Sección 5.1).

**Hipótesis previas sobre las clases difíciles, y su resultado.**

- **H1: `Other` será la más difícil**, porque agrupa conductas heterogéneas (beber, conversar con pasajeros, somnolencia) y no tiene apariencia propia. **Confirmada**: su $F_1$ medio en 30 semillas es 0,476 en la CNN y 0,888 en el modelo de transferencia, la peor clase en ambos. En la matriz de confusión de la mejor semilla de la CNN (semilla 21), el 87 % de los errores involucra a `Other` (150 de 172): 39 de sus 183 imágenes se predicen como `Safe Driving` y 21 como `Talking`.
- **H2: `Safe Driving` y `Turning` se confundirán**, porque en ambas el conductor está atento con las manos en el volante. **Refutada en la CNN**: 0 errores entre ellas en esa matriz. (El modelo de transferencia sí las confunde en 9 de sus 48 errores.)
- **H3: `Texting` y `Talking` se confundirán**, porque ambas involucran un teléfono. **Refutada en gran parte**: en la CNN, ninguna imagen de `Texting` se predice como `Talking` y solo 3 en sentido contrario, probablemente porque la posición de la mano (oreja o regazo) es muy distinta.
- `Turning` y `Other` se confunden en un solo sentido (26 imágenes de `Turning` se predicen como `Other`), plausible porque girar la cabeza se parece a conversar con alguien atrás.

---

## 3. Partición sin fuga y su verificación

**Método.** Para cada imagen se calcularon el SHA-256 y un *dHash* de 64 bits; las imágenes con el mismo SHA-256 o con distancia de Hamming ≤ 2 se agruparon (Union-Find) y cada clúster completo se asignó a una sola partición (semilla 42), aproximando la proporción 70/15/15 en cada clase. La partición es la misma para todos los modelos del módulo.

**Por qué no basta.** El SHA-256 siempre pasa la verificación, porque los duplicados exactos ya están en el mismo clúster; no puede fallar. Y el *dHash* (9×8 píxeles) es frágil frente a volteos, rotaciones, recortes y cambios de brillo, que son justamente las transformaciones del aumento original del dataset.

**Verificación independiente.** Se extrajeron *embeddings* de una ResNet18 preentrenada en ImageNet y congelada (mismos pesos y preprocesamiento de las redes), **centrados con la media de entrenamiento** y normalizados. Para cada imagen de validación y prueba se calculó la similitud coseno con su vecino más cercano en entrenamiento, también con la imagen volteada horizontalmente (fundamentación, Sección 5.2). Como referencia se calculó la misma cantidad para las imágenes de entrenamiento frente a su vecino más cercano de **otro** clúster.

**Tabla 3.** Imágenes cuyo vecino más cercano en entrenamiento supera cada umbral de similitud coseno. Fuente: `resultados/fuga_resumen.csv`.

| Similitud ≥ | Validación | Prueba | Entrenamiento → otro clúster |
|---|---|---|---|
| 0,90 | 124 (11,3 %) | 136 (12,5 %) | 531 (10,4 %) |
| 0,95 | 8 (0,7 %) | 9 (0,8 %) | 50 (1,0 %) |
| 0,98 | 0 | 0 | 0 |

**Resultados.** Ninguna imagen de validación ni de prueba llega a 0,98, y solo 9 de 1 092 de prueba superan 0,95, una tasa igual a la de entrenamiento contra otros clústeres. El volteo horizontal no descubre pares nuevos. El 12,5 % de prueba con similitud ≥ 0,90, frente al 10,4 % de la referencia, sugiere redundancia propia del conjunto más que fuga de copias entre particiones. Al excluir esas 136 imágenes, el $F_1$ macro de la regresión logística pasa de 0,838 a 0,826 y la exactitud de 0,842 a 0,829 (`resultados/fuga_sensibilidad.csv`): el efecto es pequeño. La hipótesis de que los números de archivo consecutivos señalaran fotos de una misma sesión **no se confirmó**: 781 pares consecutivos tienen una similitud mediana de −0,011 en la misma partición y −0,005 en particiones distintas, frente a −0,022 en pares al azar, y ningún par cruzado llega a 0,90 (`resultados/fuga_adyacencia.csv`). Que esos números no indiquen cercanía es coherente con un conjunto original cuyos archivos fueron numerados al azar.

**Lo que esta verificación no cubre.**

1. Solo contempla el volteo horizontal; los *embeddings* no son invariantes a rotaciones ni a otras transformaciones del aumento original.
2. La sensibilidad se calculó solo con la regresión logística, que usa los mismos *embeddings* con los que se detectan las imágenes parecidas, así que es en parte circular [PENDIENTE: repetirla con las predicciones de la CNN y del transfer].
3. **No descarta fuga por conductor** (Sección 2.2): descarta copias casi idénticas entre particiones, no que un mismo conductor aparezca en entrenamiento y prueba. El conjunto no trae identificador de conductor ni de sesión.

---

## 4. Modelo de referencia y CNN desde cero

### 4.1 Modelo de referencia

Regresión logística multinomial con regularización $L_2$ sobre los 512 descriptores de la ResNet18 congelada, estandarizados con la media y desviación de entrenamiento. Se probaron 7 valores de $C_{\text{reg}}$ (de $10^{-4}$ a $10^{2}$) en 20,4 s y se eligió $C_{\text{reg}} = 0{,}1$ por $F_1$ macro en validación (0,773). Tiene $512\cdot 5 + 5 = 2\,565$ parámetros entrenables. Al ser determinista, 30 semillas darían el mismo resultado; la incertidumbre se reporta como un intervalo *bootstrap* del 95 % remuestreando las imágenes de prueba (no es comparable con la desviación entre semillas de las redes). La extracción de características tardó 1 078 s, casi todo por leer fotos de hasta 12 megapíxeles, y se hace una sola vez.

### 4.2 CNN desde cero

Cuatro bloques `Conv3×3 → BatchNorm → ReLU → MaxPool 2×2` con 24, 48, 96 y 192 canales, *pooling* promedio global, `Dropout(0,28)`, `Linear 192→96`, `ReLU`, `Dropout(0,14)` y `Linear 96→5` (`figuras/arquitectura_cnn_detallada.png`). Tiene 238 109 parámetros entrenables; el cálculo capa por capa (696 + 10 464 + 41 664 + 166 272 + 18 528 + 485) coincide con el conteo reportado (fundamentación, Sección 1.4). Optimizador AdamW (`lr = 1,98e-3`, `weight decay = 1,25e-3`), lote de 64, aumento de intensidad media y sin suavizado de etiquetas.

**Presupuesto de búsqueda.** Optuna con muestreador TPE, 8 configuraciones por familia de 8 épocas cada una, objetivo $F_1$ macro en validación. La búsqueda de la CNN tomó 472,4 s y la del transfer, 655,2 s. El entrenamiento final usó hasta 15 épocas con parada temprana (paciencia 4) y semillas 0 a 29. Las redes se entrenaron en una NVIDIA GeForce RTX 4050 Laptop GPU (6 GB).

---

## 5. Resultados en prueba

**Tabla 4.** Comparación en el conjunto de prueba ($N = 1\,092$). Media ± desviación estándar entre 30 semillas y rango `[mín; máx]`. Fuente: `resultados/comparacion_prueba.csv`, `resultados/referencia_logreg.csv`, `resultados/semillas_*.csv`.

| Modelo | Parámetros entrenables | $F_1$ macro | Exactitud | Tiempo (30 semillas) |
|---|---|---|---|---|
| Regresión logística (referencia) | 2 565 | 0,838 (IC95 bootstrap 0,816 a 0,860) | 0,842 | determinista; búsqueda 20 s |
| CNN desde cero | 238 109 | 0,751 ± 0,137 `[0,328; 0,837]` (mediana 0,803) | 0,771 ± 0,114 `[0,434; 0,843]` | 2 932 s (~48,9 min) |
| Transfer Learning (`ResNet18`) | 10 559 749 | **0,944 ± 0,010** `[0,912; 0,955]` | **0,946 ± 0,009** `[0,916; 0,956]` | 2 112 s (~35,2 min) |

El diagrama de cajas con las 30 semillas y la referencia está en `figuras/comparacion_semillas_3modelos.png`. Las métricas por clase de las dos redes están en la Tabla B-3 de `resultados_parteB.md`. [PENDIENTE: agregar las métricas por clase de la regresión logística, de `resultados/metricas_por_clase_logreg.csv`.]

**Lectura de resultados**

1. **La CNN desde cero no superó a la regresión logística.** Ninguna de sus 30 semillas alcanza el $F_1$ de la referencia (la mejor, 0,837, queda al nivel de 0,838), con 93 veces más parámetros. Su media es 8,7 puntos inferior y su variabilidad es enorme: 3 semillas colapsaron ($F_1 < 0{,}5$: semillas 15, 4 y 10) y una cuarta cayó a 0,540 (semilla 9), mientras que 17 de 30 superaron 0,80.
2. **Los colapsos coinciden con paradas tempranas prematuras.** Las semillas 4 y 10 pararon en la época 6 con su mejor época en la 2, la 15 paró en la 8 con su mejor época en la 4, y la 9 (la cuarta, con $F_1$ de 0,540) paró en la 9 con su mejor época en la 5. Con paciencia 4 y una validación muy ruidosa al comienzo (en la semilla 0, el $F_1$ de validación cae de 0,25 a 0,10 en la época 3 y se recupera después), la parada temprana corta corridas que aún no han despegado. Además, 14 de las 30 corridas lograron su mejor época en la última (la 15): el techo de épocas también limita.
3. **La búsqueda fue poco informativa para la CNN**: el $F_1$ de validación a 8 épocas estuvo entre 0,33 y 0,60, mientras que el modelo final llegó a 0,71 de media. **Estas conclusiones valen para este presupuesto (8 configuraciones, 8 y 15 épocas) y no para las CNN en general.**
4. **El transfer sí aportó**: +10,6 puntos de $F_1$ macro sobre la referencia, las 30 semillas quedan por encima de ella y su desviación es 14 veces menor que la de la CNN (0,010 frente a 0,137). Cuesta 4 117 veces más parámetros entrenables, pero una corrida tarda 70 s en GPU.
5. **Asimetría de la comparación**: la referencia usa características preentrenadas en ImageNet (Deng et al., 2009) y la CNN no, así que la comparación mide el valor del preentrenamiento tanto como el de la arquitectura.
6. **Sesgo al elegir la «mejor semilla».** El código elige la mejor semilla por el $F_1$ de **prueba**, lo que infla la métrica reportada: por validación, la mejor semilla de la CNN sería la 3 ($F_1$ de prueba 0,812, frente a 0,837 de la semilla 21) y la del transfer sería la 24 (0,945, frente a 0,955 de la semilla 8). Conviene reportar solo la media y la desviación, o elegir por validación; la matriz de confusión, el Grad-CAM y la política de alertas dependen de esa elección.
7. **Importante**: todos estos números (incluido el 0,944 del transfer) se obtuvieron con particiones que no separan conductores (Sección 2.2). Pueden sobrestimar el desempeño ante conductores nuevos.

---

## 6. Pregunta de negocio 2: generalización a una flota colombiana

**Hipótesis sobre cómo cambiaría el desempeño.** No se estima una cifra, porque ningún dato del equipo permite hacerlo; se formulan hipótesis comprobables.

1. **Conductores y escenas ya vistos.** Si la mayor parte de los datos proviene de pocos conductores (Sección 2.2), el desempeño con conductores nuevos podría ser menor que el medido, y esta es la hipótesis más importante. La cabina de un bus intermunicipal colombiano, el uniforme y los pasajeros no aparecen en el entrenamiento.
2. **Geometría de la cabina.** Las fotos de Bangladesh (volante a la derecha, 6 % a 9 % de los datos) quedan invertidas respecto a Colombia, que conduce por la derecha con volante a la izquierda; el resto de los datos, si proviene de EE. UU., tiene volante a la izquierda, como Colombia. El modelo de transferencia no usa volteo horizontal salvo en la intensidad fuerte (probabilidad 0,3). Esta hipótesis se puede probar volteando las imágenes de prueba y comparando el $F_1$.
3. **Iluminación.** El conjunto casi no tiene imágenes oscuras (percentil 5 de brillo de 77 o más), y las rutas intermunicipales colombianas incluyen trayectos nocturnos, túneles y montaña con cambios fuertes de luz. Se espera peor desempeño de noche y con contraluz.
4. **Cámara y encuadre.** Las fotos del conjunto se tomaron en parte con teléfono de mano, a veces en vertical; una cámara instalada en el vehículo tendrá posición, ángulo y distancia fijos y distintos.
5. **Prevalencia.** La proporción de conductas de riesgo en Colombia puede diferir de la del conjunto. La precisión de la alerta (la fracción de alertas que son reales) cambia aunque no cambie la sensibilidad, y el umbral debe recalibrarse con datos locales.
6. **Clase `Other`.** Su heterogeneidad la hace la menos transferible: pueden faltar subconductas o aparecer otras (por ejemplo, tomar un tinto o hablar con el ayudante).

**Cómo validarlo antes de implementar.**

1. **Reunir un conjunto local etiquetado**, con consentimiento informado y cumpliendo la normativa colombiana de protección de datos personales (Congreso de Colombia, 2012), que cubra rutas, horarios (día, noche, lluvia), tipos de bus y conductores distintos. Con unos 200 ejemplos por clase, el intervalo del 95 % de una exactitud cercana a 0,9 mide ±4 puntos, un tamaño razonable para comparar.
2. **Particionar por conductor y por vehículo**, no por imagen, para medir la generalización real y no el reconocimiento de escenas.
3. **Evaluar por estrato** (día y noche, tipo de vehículo, cámara) y reportar $F_1$ por clase y falsas alarmas y distracciones no detectadas por cada 1 000 imágenes.
4. **Probar el volteo horizontal** y, si ayuda, incluirlo en el entrenamiento; ajustar con datos locales y recalibrar el umbral con la prevalencia local.
5. **Modo sombra**: operar semanas sin alertar al conductor, comparando con revisión humana, antes de activar las alertas.
6. **Monitoreo continuo** de la distribución de probabilidades y de las tasas de alerta, para detectar deriva.

---

## 7. Discusión: qué aportó la red frente a la referencia

- **Métricas.** La regresión logística (0,838) supera en media a la CNN desde cero (0,751) y queda 10,6 puntos por debajo del transfer (0,944).
- **Variabilidad entre semillas.** La CNN es muy inestable (desviación 0,137; 3 colapsos y una cuarta semilla en 0,540) y el transfer es estable (0,010).
- **Costo de cómputo.** La referencia entrena en segundos sobre características ya extraídas; la CNN es la más lenta por parámetro útil (97 s por corrida en promedio); el transfer necesita más memoria, pero entrena más rápido (70 s por corrida).
- **Interpretabilidad.** La regresión logística es lineal sobre descriptores fijos, pero no ofrece mapas espaciales; el transfer admite Grad-CAM (véase `resultados_parteB.md`, Sección 4).
- **Consecuencias para el negocio.** Para una alerta en cabina, el transfer justifica su complejidad por desempeño y estabilidad, pero la CNN pequeña no justifica la suya con este presupuesto de entrenamiento: un modelo lineal sobre características preentrenadas es mejor y casi gratuito de entrenar.

**Aprendizajes**

1. Un modelo lineal sobre características preentrenadas es una referencia fuerte y debe incluirse siempre.
2. Una partición por clústeres de *hash* no demuestra por sí sola la ausencia de fuga: hace falta una verificación independiente y calibrada, y agrupar por conductor cuando el conjunto lo permita.
3. La similitud coseno sobre características positivas (tras ReLU) no discrimina si no se centra: hay que mirar la distribución de pares al azar y de copias conocidas antes de fijar un umbral.
4. La parada temprana con paciencia corta y validación ruidosa puede arruinar corridas; las semillas deben inspeccionarse una a una.
5. La mejor semilla se elige con validación, nunca con prueba.
6. La documentación de un conjunto de datos puede contradecirse con sus propios archivos (resolución, fechas, aumento, procedencia); hay que contrastarla con los datos.

---

## 8. Limitaciones

1. **Procedencia y conductores**: la mayor parte de los datos parece provenir de un conjunto de 26 conductores, y la partición no separa conductores (Secciones 2.2 y 3).
2. **Verificación de fuga acotada**: solo volteo horizontal y *embeddings* de una red preentrenada; sensibilidad calculada solo con la referencia.
3. **Fotogramas aislados**: sin contexto temporal, varias poses de `Turning` y `Other` son ambiguas.
4. **Presupuesto de búsqueda reducido**: 8 configuraciones de 8 épocas por familia; la CNN no converge dentro de 15 épocas en 14 de 30 corridas.
5. **Documentación inconsistente** del conjunto (resolución, fechas, aumento y matriz de confusión de los autores).

---

## 9. Cacería de la alucinación

### Hallazgo 1 (código y métricas): «Similitud coseno ≥ 0,95 entre *embeddings* marca las casi copias»

1. **Prompt utilizado (literal)**: [PENDIENTE: copiar textualmente del historial el mensaje en que se pegó el código de `src/`, tras el cual el asistente escribió `verificar_fuga.py`. No debe reconstruirse de memoria.]
2. **Respuesta de la IA**: la función de similitud normalizaba los *embeddings* sin restarles la media (`X / ‖X‖`) y marcaba como sospechosa toda imagen de validación o prueba con similitud coseno ≥ 0,95 con su vecino de entrenamiento.
3. **Sospecha**: en la primera corrida real el umbral marcó 998 de 1 092 imágenes de prueba (91 %) como casi copias, y la mediana de similitud con el vecino más cercano era 0,97 incluso entre imágenes de entrenamiento de clústeres distintos. La mediana de las copias conocidas del mismo clúster (0,986) apenas superaba la de imágenes sin relación. La tabla de sensibilidad dejaba solo 94 imágenes y la exactitud caía de 0,84 a 0,56.
4. **Evidencia**: un experimento. Se centraron los *embeddings* con la media de entrenamiento y se recalculó: la similitud mediana de pares al azar pasó a −0,022, la mediana del vecino más cercano de prueba bajó de 0,97 a 0,81 y el número de imágenes de prueba con similitud ≥ 0,95 bajó de 998 (91 %) a 9 (0,8 %). El motivo es que las características de una ResNet tras ReLU son no negativas: cualquier par de vectores tiene coseno alto, y el coseno sin centrar no mide parecido.
5. **Corrección**: centrar con la media de entrenamiento antes de normalizar, calibrar el umbral contra las distribuciones de referencia (pares al azar y copias conocidas) y emitir una advertencia si más de la mitad de prueba supera el umbral.
6. **Lección**: antes de usar un umbral de similitud hay que mirar su distribución en pares sin relación y en copias conocidas. La prueba con datos sintéticos gaussianos centrados no detectó el defecto; la verificación debió hacerse con características reales o de la misma naturaleza (no negativas), con un chequeo del porcentaje marcado.

**Candidatos adicionales** (hipótesis de la IA refutadas por los datos): que las imágenes con *dHash* a distancia 3 o 4 (624 en validación y 659 en prueba) fueran copias ocultas, y que los números de archivo consecutivos señalaran fotos de una misma sesión. Si se desean usar, documentarlos con los mismos seis pasos y su evidencia (Sección 3).

---

## 10. Uso de IA

Se utilizó un asistente de IA (Claude) como apoyo en la implementación, la depuración, el análisis y la redacción de esta parte del módulo: scripts de extracción de características, regresión logística, verificación de fuga y figuras (`caracteristicas.py`, `referencia_logreg.py`, `verificar_fuga.py`, `figuras/figuras_comparacion.py`, `src/figuras.py`), análisis de los resultados y borradores de texto. [PENDIENTE: listar los principales prompts literales y discutir su impacto, incluyendo los errores que el asistente cometió y cómo se detectaron (Sección 9).]

Las cifras de este documento provienen de los archivos generados en `resultados/` por los scripts del repositorio. La hipótesis de la Sección 2.2 se formuló a partir del formato de los archivos y de la descripción pública de la competencia, y está marcada como no demostrada.

---

## Referencias (APA 7)

Afridi, A. S., Kafy, A., Moon, N. N., & Shakil, M. S. (2025). A multi-class driver behavior dataset for real-time detection and road safety enhancement. *Data in Brief, 60*, Article 111529. https://doi.org/10.1016/j.dib.2025.111529

Afridi, A. S., Kafy, A., Moon, N. N., & Shakil, M. S. (2025). *Multi-class driver behavior image dataset* (Version 3) [Conjunto de datos]. Zenodo. https://doi.org/10.5281/zenodo.14908802

Afridi, A. S., Kafy, A., Moon, N. N., & Shakil, M. S. (2024). *Multi-Class Driver Behavior Image Dataset* (Version 1) [Conjunto de datos]. Mendeley Data. https://doi.org/10.17632/mzb4b6dff3.1

Congreso de Colombia. (2012, 17 de octubre). *Ley Estatutaria 1581 de 2012, por la cual se dictan disposiciones generales para la protección de datos personales*. https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=49981

Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. En *2009 IEEE Conference on Computer Vision and Pattern Recognition* (pp. 248–255). IEEE. https://doi.org/10.1109/CVPR.2009.5206848

State Farm. (2016). *State Farm distracted driver detection* [Competencia]. Kaggle. https://www.kaggle.com/c/state-farm-distracted-driver-detection
