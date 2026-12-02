# Módulo 2, Parte B: Transfer Learning, evaluación, interpretabilidad (Grad-CAM) y política de alertas

*Integrante 4. La fundamentación matemática (ajuste fino con tasas diferenciales, suavizado de etiquetas, aumentos de datos, métricas multiclase, política de alertas y Grad-CAM) está en [`fundamentacion_parteB.md`](fundamentacion_parteB.md). Todas las cifras se regeneran con `python modulo2_conduccion/ejecutar_parteB.py --completo`; la demostración rápida se lanza con `--demo`.*

> La numeración de figuras y tablas (B-x) es provisional y se ajustará al integrar el reporte final del equipo.

---

## 1. Metodología

### 1.1 Datos y particiones (infraestructura compartida con la Parte A)

Se utiliza el *Multi-Class Driver Behavior Image Dataset* (Afridi et al., 2024; Mendeley Data, DOI: `10.17632/mzb4b6dff3.1`), compuesto originalmente por 7 286 imágenes distribuidas en cinco clases de comportamiento al volante: `Safe Driving`, `Turning`, `Texting on Phone`, `Talking on the Phone` y `Other`.

- **Control de integridad**: al validar la decodificación de cada archivo se detectaron **10 imágenes corruptas** (6 en `other_activities` y 4 en `turning`), las cuales fueron omitidas, dejando **7 276 imágenes válidas**.
- **Heterogeneidad de fuentes y resoluciones**: el conjunto combina tres subgrupos visuales dentro del mismo repositorio (fuente: `data/processed/resumen_datos.json`):
  - **6 629 imágenes (`640×480`, 91,1 %)**: cámara lateral fija en cabina de automóvil particular (estilo *State Farm*).
  - **183 imágenes (`683×384`, 2,5 %)**: capturas frontales desde el tablero en vehículos con volante a la derecha.
  - **464 imágenes de alta resolución (~6,4 %, hasta `4096×3072` y `3072×4096`)**: fotografías de teléfono móvil capturadas en cabinas de autobuses y automóviles en Bangladés.
- **Control de fuga de datos (*data leakage*)**: aunque no hubo duplicados exactos por SHA-256 (`0` duplicados), el conjunto contiene ráfagas de cuadros casi idénticos de un mismo conductor. Se agruparon imágenes perceptualmente cercanas mediante *difference hash* (`dHash` de 64 bits) y componentes conexas (*Union-Find*) con distancia máxima de Hamming igual a `2`, obteniendo **3 341 clústeres**. Todos los cuadros de un mismo clúster se asignaron al mismo subconjunto mediante un algoritmo voraz balanceado por clase (semilla `42`), garantizando **0 imágenes compartidas** entre particiones:
  - **Entrenamiento**: `5 090` imágenes (70,0 %).
  - **Validación**: `1 094` imágenes (15,0 %).
  - **Prueba**: `1 092` imágenes (15,0 %): `Safe Driving` (310), `Turning` (202), `Texting on Phone` (193), `Talking on the Phone` (204) y `Other` (183).
- **Preprocesamiento**: todas las imágenes se reescalan a `224×224` píxeles y se normalizan por canal con media `(0,485; 0,456; 0,406)` y desviación estándar `(0,229; 0,224; 0,225)` de ImageNet. En entrenamiento se aplican aumentos de datos en GPU (*RandomResizedCrop*, *RandomRotation*, *ColorJitter* y volteo horizontal únicamente en régimen `strong`, donde $p = 0{,}3$).

### 1.2 Familias de modelos comparadas

1. **CNN desde cero (`CNNCero`, referencia provisional de Parte A)**: bloques convolucionales secuenciales `Conv2d(3×3) → BatchNorm2d → ReLU → MaxPool2d(2×2)` con duplicación de canales por bloque (tope en 256 canales), seguidos de `AdaptiveAvgPool2d(1)`, `Dropout` y capa lineal a 5 salidas.
2. **Transfer Learning (`TransferModel`, Parte B)**: *backbone* preentrenado en ImageNet-1K (la búsqueda selecciona entre `ResNet18`, `MobileNetV3-Small` y `EfficientNet-B0`) con descongelamiento parcial de los últimos $k \in \{1, 2, \text{todos}\}$ bloques, cabeza clasificadora `Dropout → Linear(d, 5)` y tasas de aprendizaje diferenciales ($\eta_{\text{bb}} \ll \eta_{\text{head}}$).

### 1.3 Función de pérdida, búsqueda y protocolo de entrenamiento (regla de comparación justa)

- **Pérdida**: entropía cruzada categórica con suavizado de etiquetas opcional $\varepsilon \in \{0{,}0;\; 0{,}05;\; 0{,}10\}$ (Szegedy et al., 2016).
- **Búsqueda de hiperparámetros**: Optuna con muestreador TPE (Akiba et al., 2019; Bergstra et al., 2011), semilla `0`. Ambas familias recibieron **exactamente el mismo presupuesto**: `8` ensayos de `8` épocas cada uno, optimizando el **$F_1$ macro en validación**. El conjunto de prueba no intervino en ninguna decisión de diseño ni de selección.
- **Entrenamiento final y 30 semillas**: la mejor configuración de cada familia se entrenó con **30 semillas independientes** (`0` a `29`) durante un máximo de `15` épocas con optimizador **AdamW** (Loshchilov & Hutter, 2019), decaimiento coseno de tasa de aprendizaje, precisión mixta automática (AMP) y parada temprana con paciencia `4` sobre el $F_1$ macro en validación. Los experimentos corrieron en una NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM).

**Tabla B-1.** Presupuesto de búsqueda y complejidad de las familias evaluadas. Fuente: `resultados/busqueda_cnn.csv`, `resultados/busqueda_transfer.csv`, `config/mejor_*.yaml`.

| Familia | Ensayos Optuna | Tiempo búsqueda | Mejor configuración (validación) | $F_1$ macro val (búsqueda) | Parámetros entrenables (totales) | Tiempo 30 semillas |
|---|---|---|---|---|---|---|
| CNN desde cero | 8 | 472,4 s | 4 bloques (`canales_base = 24`, hasta 192); `dropout = 0,28`; `lr = 1,98e-3`; `batch = 64`; `aug = medium`; $\varepsilon = 0{,}0$ | 0,6000 | 238 109 (238 109) | 2 932 s (~48,9 min) |
| Transfer Learning | 8 | 655,2 s | `ResNet18`, 2 bloques descongelados; `dropout = 0,22`; `lr_head = 2,76e-4`, `lr_bb = 4,73e-5`; `batch = 64`; `aug = light`; $\varepsilon = 0{,}10$ | **0,9039** | 10 559 749 (11 242 821) | 2 112 s (~35,2 min) |

> **Nota sobre eficiencia en borde**: en la búsqueda de *Transfer Learning*, el ensayo #0 (`MobileNetV3-Small` completamente descongelado) alcanzó un $F_1$ macro en validación de `0,9029` —prácticamente empatado con `ResNet18` (`0,9039`)— usando apenas **1,00 millón** de parámetros frente a 10,56 millones. En despliegues reales sobre hardware embebido en buses (p. ej., Jetson Nano o Raspberry Pi con acelerador), `MobileNetV3-Small` es una alternativa muy competitiva.

---

## 2. Resultados en prueba

**Tabla B-2.** Desempeño global en el conjunto de prueba ($N = 1\,092$ imágenes). Media ± desviación estándar entre 30 semillas y rango `[mín; máx]`. Fuente: `resultados/comparacion_prueba.csv`, `resultados/semillas_*.csv`.

| Modelo | Exactitud (*Accuracy*) | $F_1$ macro | Mejor semilla ($F_1$ macro / Acc) |
|---|---|---|---|
| CNN desde cero | 0,7705 ± 0,1138 `[0,4341; 0,8425]` | 0,7506 ± 0,1365 `[0,3279; 0,8373]` | Semilla 21 (0,8373 / 0,8425) |
| Transfer Learning (`ResNet18`) | **0,9458 ± 0,0095** `[0,9158; 0,9560]` | **0,9442 ± 0,0098** `[0,9120; 0,9553]` | Semilla 8 (**0,9553** / **0,9560**) |

**Tabla B-3.** Métricas por clase en prueba (media ± desviación estándar sobre 30 semillas). Fuente: `resultados/metricas_por_clase_prueba.csv`.

| Clase ($n_{\text{test}}$) | CNN: Precisión | CNN: Sensibilidad | CNN: $F_1$ | Transfer: Precisión | Transfer: Sensibilidad | Transfer: $F_1$ |
|---|---|---|---|---|---|---|
| Safe Driving (310) | 0,797 ± 0,116 | 0,883 ± 0,028 | 0,833 ± 0,078 | **0,941 ± 0,022** | **0,963 ± 0,016** | **0,952 ± 0,011** |
| Turning (202) | 0,896 ± 0,079 | 0,833 ± 0,113 | 0,858 ± 0,095 | **0,943 ± 0,019** | **0,952 ± 0,012** | **0,947 ± 0,010** |
| Texting on Phone (193) | 0,838 ± 0,222 | 0,775 ± 0,238 | 0,797 ± 0,242 | **0,970 ± 0,013** | **0,951 ± 0,005** | **0,961 ± 0,007** |
| Talking on the Phone (204) | 0,802 ± 0,144 | 0,801 ± 0,228 | 0,789 ± 0,198 | **0,982 ± 0,008** | **0,966 ± 0,008** | **0,974 ± 0,005** |
| Other (183) | 0,489 ± 0,084 | 0,471 ± 0,119 | 0,476 ± 0,103 | **0,895 ± 0,037** | **0,882 ± 0,039** | **0,888 ± 0,027** |

**Tabla B-4.** Matriz de confusión en prueba de la mejor semilla de Transfer Learning (semilla 8; 1 044 aciertos y 48 errores sobre 1 092 imágenes). Filas: clase real; columnas: clase predicha. Fuente: `resultados/matriz_confusion_transfer.csv`.

| Real \ Predicha | Safe Driving | Turning | Texting on Phone | Talking on the Phone | Other | Total real | Sensibilidad |
|---|---|---|---|---|---|---|---|
| **Safe Driving** | **296** | 6 | 2 | 1 | 5 | 310 | 95,5 % |
| **Turning** | 3 | **195** | 1 | 0 | 3 | 202 | 96,5 % |
| **Texting on Phone** | 1 | 2 | **184** | 0 | 6 | 193 | 95,3 % |
| **Talking on the Phone** | 1 | 0 | 1 | **200** | 2 | 204 | 98,0 % |
| **Other** | 7 | 5 | 0 | 2 | **169** | 183 | 92,3 % |

### Lectura de resultados

1. **Ventaja contundente del *Transfer Learning***: `ResNet18` preentrenada supera a la CNN desde cero en **+19,4 puntos porcentuales de $F_1$ macro** (`0,9442` frente a `0,7506`) y **+17,5 puntos de exactitud** (`0,9458` frente a `0,7705`). Incluso la **peor** semilla de Transfer Learning (`F1 = 0,9120`, semilla 21) supera por `+7,5` puntos a la **mejor** semilla de la CNN desde cero (`0,8373`).
2. **Estabilidad entre semillas** (Figura B-6): la desviación estándar del $F_1$ macro es **14 veces menor** en Transfer Learning (`0,0098`) que en la CNN desde cero (`0,1365`). En la CNN, 4 de las 30 semillas (semillas 4, 9, 10 y 15) dispararon parada temprana prematura (mejor época entre la 2 y la 5) tras oscilaciones en la pérdida de validación, cayendo a $F_1$ entre `0,328` y `0,540`; tres de ellas (4, 10 y 15) colapsaron por debajo de 0,5 y la cuarta (9) quedó en 0,540. Con 5 090 imágenes de entrenamiento, aprender filtros visuales desde inicialización aleatoria es frágil, mientras que partir de representaciones de ImageNet estabiliza la optimización.
3. **Curvas de aprendizaje** (Figura B-4): el modelo de *Transfer Learning* ya alcanza ~85 % de exactitud en validación en la **época 1** y ~90 % en la época 3. Su pérdida de entrenamiento se estabiliza alrededor de `0,41` (en lugar de `0,0`) por el suavizado de etiquetas $\varepsilon = 0{,}10$, cuyo mínimo teórico para $C = 5$ clases es $-(0{,}92\ln 0{,}92 + 4\cdot 0{,}02\ln 0{,}02) = 0{,}390$. La CNN desde cero, en contraste, muestra picos bruscos en validación (hasta pérdida `2,7` en época 8) y converge mucho más lento.
4. **Comportamiento por clase**: las distracciones con celular presentan el mejor desempeño en Transfer Learning (`Talking on the Phone` $F_1 = 0{,}974$, `Texting on Phone` $F_1 = 0{,}961$), porque el teléfono y la postura de brazos/manos constituyen pistas visuales específicas. La clase más difícil es **`Other`** ($F_1 = 0{,}888$ en Transfer; apenas `0,476` en la CNN), por ser una categoría cajón de sastre que agrupa conductas heterogéneas (beber, frotarse la cara, alcanzar objetos, hablar con pasajeros, somnolencia).
5. **Desglose operativo de los 48 errores de la mejor semilla**:
   - **9 errores (18,8 %)** son confusiones entre `Safe Driving` y `Turning` (sin impacto en la alerta binaria, ambas sin alerta).
   - **11 errores (22,9 %)** son confusiones internas entre clases de distracción (p. ej. 6 `Texting → Other`, 2 `Talking → Other`, 2 `Other → Talking`, 1 `Talking → Texting`): la alerta igualmente se dispara.
   - **12 errores (25,0 %)** son falsas alarmas (`Safe Driving` o `Turning` clasificados como distracción).
   - **16 errores (33,3 %)** son distracciones no detectadas, de las cuales **12 (75 %)** corresponden a la clase `Other`, solo 3 a `Texting` y apenas 1 a `Talking`.

**Figuras generadas** (todas en `modulo2_conduccion/figuras/`):

| Figura | Archivo | Contenido |
|---|---|---|
| B-1 | `matriz_confusion_prueba.png` | Matriz de confusión en prueba (mejor semilla Transfer Learning, semilla 8). |
| B-2 | `ejemplos_aciertos_10.png`, `ejemplos_errores_10.png` | Paneles con 10 aciertos y 10 errores de alta confianza en prueba. |
| B-3 | `gradcam_aciertos.png`, `gradcam_errores.png` | Mapas Grad-CAM superpuestos sobre los 10 aciertos y los 10 errores. |
| B-4 | `curvas_aprendizaje_cnn.png`, `curvas_aprendizaje_transfer.png` | Curvas de pérdida, exactitud y $F_1$ macro con época de parada temprana. |
| B-5 | `busqueda_cnn.png`, `busqueda_transfer.png` | $F_1$ macro en validación por ensayo de Optuna (8 ensayos por familia). |
| B-6 | `comparacion_semillas.png` | Diagramas de caja de las 30 semillas (exactitud y $F_1$ macro en prueba). |
| B-7 | `politica_alertas_umbrales.png` | Falsas alarmas vs. distracciones no detectadas por 1 000 imágenes y curvas de costo esperado. |
| B-8 | `arquitectura_cnn.png`, `arquitectura_transfer.png` | Diagramas de arquitectura de ambas familias. |

---

## 3. Análisis de 10 aciertos y 10 errores en prueba

Se seleccionaron dos aciertos y dos errores de mayor confianza por cada una de las cinco clases sobre el conjunto de prueba de la mejor semilla (`ResNet18`, semilla 8; Figuras B-2 y B-3; fuente: `resultados/ejemplos_aciertos_10.csv` y `resultados/ejemplos_errores_10.csv`).

### 3.1 Diez imágenes bien clasificadas

| # | Archivo (resolución) | Real = Predicha (conf.) | Evidencia visual y lectura Grad-CAM |
|---|---|---|---|
| 1 | `img_75384.jpg` (`640×480`) | Safe Driving (0,96) | Perfil izquierdo, postura erguida, ambas manos en el volante y mirada al frente. Grad-CAM ilumina el triángulo brazos–volante–pecho. |
| 2 | `img_46689.jpg` (`640×480`) | Safe Driving (0,96) | Conductor con gafas, ambas manos firmes en el volante, cabeza orientada a la vía. Grad-CAM activa los antebrazos extendidos y la parte superior del volante. |
| 3 | `2019-04-2416-03-03.png` (`683×384`) | Turning (0,97) | Cámara frontal (volante a la derecha); cabeza girada hacia su costado y mano cruzando la parte superior del volante. Grad-CAM se concentra sobre el rostro girado y el cuello. |
| 4 | `img_69688.jpg` (`640×480`) | Turning (0,96) | Torso y cabeza rotados hacia atrás/costado durante maniobra de giro/reversa. Grad-CAM ilumina con máxima intensidad el rostro vuelto hacia la cámara y el hombro rotado. |
| 5 | `img_17320.jpg` (`640×480`) | Texting on Phone (0,96) | Celular rojo en mano derecha, vista dirigida a la pantalla, mano izquierda en volante. Grad-CAM señala con precisión la mano que sostiene el teléfono y el antebrazo. |
| 6 | `img_45976.jpg` (`640×480`) | Texting on Phone (0,96) | Cuadro similar del mismo conductor escribiendo en el celular; Grad-CAM vuelve a localizar el dispositivo y la mano derecha con exactitud. |
| 7 | `img_30234.jpg` (`640×480`) | Talking on the Phone (0,98) | Teléfono pegado a la oreja derecha mientras la mano izquierda guía el volante. Grad-CAM genera un foco compacto exactamente sobre el antebrazo, la mano y la oreja. |
| 8 | `img_21755.jpg` (`640×480`) | Talking on the Phone (0,98) | Segunda toma del mismo clúster (`cluster_id = 235`, ambos en prueba); la activación Grad-CAM es consistente sobre la zona mano–oreja. |
| 9 | `img_17827.jpg` (`640×480`) | Other (0,98) | Conductor llevándose la mano derecha hacia la frente/rostro mientras conduce con la izquierda. Grad-CAM resalta el brazo derecho elevado y el torso inclinado. |
| 10 | `img_23655.jpg` (`640×480`) | Other (0,98) | Mano derecha levantada hacia la boca (comiendo/bebiendo/ajustándose). Grad-CAM enfoca directamente la mano junto al rostro y el espacio entre cara y volante. |

### 3.2 Diez imágenes mal clasificadas

| # | Archivo (resolución) | Real → Predicha (conf.) | Impacto alerta | Diagnóstico visual y lectura Grad-CAM |
|---|---|---|---|---|
| 1 | `IMG_20241028_142503412_HDR_AE.jpg` (`3072×4096`) | Safe Driving → Turning (0,70) | Ninguno ($\mathcal{A}^c \to \mathcal{A}^c$) | Cabina de autobús con volante grande casi horizontal y cámara lateral oblicua. Aunque mira al frente con ambas manos en el volante, el cambio de dominio respecto a automóviles particulares hace que Grad-CAM atienda al volante horizontal y el perfil de la cabina, confundiéndolo con `Turning`. |
| 2 | `IMG_20240930_144113851_HDR_AE.jpg` (`3072×4096`) | Safe Driving → Turning (0,68) | Ninguno ($\mathcal{A}^c \to \mathcal{A}^c$) | Otro conductor de bus con ambas manos en el volante y ligera inclinación de cabeza. Grad-CAM se dispersa sobre el pecho y la ventana del bus; subrepresentación de cabinas de autobús en entrenamiento. |
| 3 | `IMG_20240930_141202267_HDR.jpg` (`4096×3072`) | Turning → Other (0,80) | **Falsa alarma** | Conductor de bus con una mano en el volante mirando hacia el costado/cámara. En un fotograma aislado sin contexto temporal, la pose es ambigua entre giro y distracción; Grad-CAM se fija en el torso y la parte baja del volante. |
| 4 | `IMG_20240930_132530096_HDR_AE.jpg` (`2460×3280`) | Turning → Safe Driving (0,79) | Ninguno ($\mathcal{A}^c \to \mathcal{A}^c$) | Automóvil con volante a la derecha y perspectiva frontal-lateral; las manos permanecen sobre el volante mientras la cabeza gira ligeramente. Grad-CAM atiende al parabrisas y brazo izquierdo, asimilándolo a conducción normal. |
| 5 | `IMG_20240930_140733217_HDR.jpg` (`4096×3072`) | Texting on Phone → Other (0,93) | Ninguno ($\mathcal{A} \to \mathcal{A}$) | Conductor de bus sosteniendo un celular negro en su mano derecha sobre el volante horizontal. El teléfono oscuro se camufla contra el fondo de la ventana; Grad-CAM ignora la mano con el celular y se centra en el torso y la mano izquierda apoyada, disparando `Other`. |
| 6 | `2019-04-2417-31-36.png` (`683×384`) | Texting on Phone → Turning (0,90) | **No detectada** | Cámara frontal: el celular queda parcialmente recortado en el borde inferior de la imagen mientras la mano derecha sujeta el volante. Grad-CAM mira el rostro y el volante superior, ignorando el teléfono en la esquina inferior. |
| 7 | `img_41743.jpg` (`640×480`) | Talking on the Phone → Texting on Phone (0,80) | Ninguno ($\mathcal{A} \to \mathcal{A}$) | Único error del subconjunto estándar `640×480`. El conductor tiene la mano frente al pecho y la cabeza agachada (llamada en altavoz/manos bajas), postura visualmente casi idéntica a escribir mensajes. Grad-CAM apunta correctamente a la mano frente al pecho. |
| 8 | `2019-04-2416-38-34.png` (`683×384`) | Talking on the Phone → Other (0,68) | Ninguno ($\mathcal{A} \to \mathcal{A}$) | Cámara frontal con volante a la derecha: aunque el celular está en la oreja derecha, el brazo izquierdo con reloj cruza el primer plano sobre el volante y acapara la activación de Grad-CAM, induciendo la clase `Other`. |
| 9 | `2019-04-2417-26-43.png` (`683×384`) | Other → Turning (0,91) | **No detectada** | Cámara frontal: el conductor lleva la mano a la boca/nariz mientras sujeta el volante con la otra. Grad-CAM se fija en la ventana lateral y el volante, confundiendo el encuadre frontal con un giro. |
| 10 | `IMG_20240930_140725155_HDR.jpg` (`4096×3072`) | Other → Safe Driving (0,88) | **No detectada** | Cabina de bus; el conductor mantiene manos cerca del volante horizontal sin sostener ningún objeto visible y con un desvío sutil de mirada. Grad-CAM se enfoca en el abdomen y el volante; en un solo fotograma la señal es casi indistinguible de conducción segura. |

### Hallazgo central del análisis de errores

El patrón dominante no es aleatorio, sino un **desplazamiento de dominio por tipo de cámara y vehículo**: aunque el 91,1 % del conjunto de datos corresponde a la cámara lateral fija de automóvil (`640×480`), **9 de los 10 errores de mayor confianza** provienen de las dos fuentes minoritarias: **6** de las fotografías de alta resolución en cabinas de bus/auto (`IMG_2024...`, apenas ~6 % de los datos) y **3** de la cámara frontal de tablero (`683×384`, 2,5 % de los datos). El único error del subconjunto mayoritario (`#7`) es una confusión menor entre dos clases de teléfono que mantiene activa la alerta.

---

## 4. Interpretabilidad mediante Grad-CAM

La inspección sistemática de `figuras/gradcam_aciertos.png` y `figuras/gradcam_errores.png` (última capa convolucional `layer4[-1]` de `ResNet18`) permite verificar **si el modelo aprende señales causales o atajos espurios**:

- **Señales causales aprendidas (aciertos)**: en `Texting on Phone` y `Talking on the Phone`, los mapas de calor se concentran de forma consistente y localizada sobre el teléfono, la mano que lo sujeta y la zona de la oreja o pantalla, sin depender del fondo exterior de la ventanilla. En `Turning`, el foco recae sobre la rotación de la cabeza, el cuello y el brazo cruzando el volante. En `Other`, se activan gestos de mano hacia el rostro/boca. Esto descarta que el modelo esté explotando artefactos triviales de iluminación o identidad del vehículo en el subconjunto principal.
- **Mecanismos de fallo revelados (errores)**:
  1. **Recorte y oclusión en cámara frontal** (errores #6 y #8): cuando el dispositivo queda en el borde inferior del encuadre o tapado por el brazo en primer plano, Grad-CAM se desplaza hacia el volante o el rostro y pierde la señal de distracción.
  2. **Bajo contraste del objeto en cabina de bus** (error #5): un teléfono negro contra la ventana oscura del autobús pasa desapercibido en el mapa de activación.
  3. **Geometría distinta del puesto de conducción en bus** (errores #1, #2, #3 y #10): el volante grande casi horizontal y el asiento elevado del autobús no coinciden con las proporciones de los sedanes que dominan el entrenamiento, haciendo que las activaciones se dispersen sobre el torso o las ventanas.

---

## 5. Pregunta de negocio 1: Política de alertas

### 5.1 Agrupación de clases y justificación operativa

Para convertir la salida probabilística de 5 clases en una decisión binaria de alerta en cabina, se define el conjunto de **clases con alerta** como:

$$\mathcal{A} = \{\text{Texting on Phone},\; \text{Talking on the Phone},\; \text{Other}\}, \qquad \mathcal{A}^c = \{\text{Safe Driving},\; \text{Turning}\}.$$

- **`Safe Driving` y `Turning` no disparan alerta**: girar el volante y mirar a los costados o espejos en cruces y curvas son maniobras inherentes a la conducción normal. Alertar cada vez que el conductor gira generaría fatiga de alarmas en pocos minutos y llevaría a desactivar el sistema.
- **`Texting`, `Talking` y `Other` sí disparan alerta**: las dos primeras implican distracción visual, manual y cognitiva directa por uso del celular; `Other` agrupa conductas de riesgo (comer/beber, manipular objetos, soltar el volante, somnolencia) que también requieren intervención preventiva.
- Se emite alerta cuando $P(\text{alerta} \mid \mathbf{x}) = \sum_{c \in \mathcal{A}} P(y = c \mid \mathbf{x}) \ge \theta$.

### 5.2 Compromiso entre falsas alarmas y distracciones no detectadas

En el conjunto de prueba ($N = 1\,092$: 580 imágenes de alerta y 512 sin alerta), se evaluó un barrido de 12 umbrales $\theta \in [0{,}10;\; 0{,}90]$ promediado sobre las **30 semillas** del modelo Transfer Learning (Figura B-7).

**Tabla B-5.** Falsas alarmas ($\mathrm{FA}_{1000}$) y distracciones no detectadas ($\mathrm{ND}_{1000}$) por cada 1 000 imágenes según umbral $\theta$ (media ± d.e. sobre 30 semillas). Fuente: `resultados/politica_alertas_umbrales.csv`.

| Umbral $\theta$ | Falsas alarmas / 1 000 | No detectadas / 1 000 | Sensibilidad alerta | Especificidad | Costo / 1 000 ($r = 1$) | Costo / 1 000 ($r = 3$) | Costo / 1 000 ($r = 5$) | Costo / 1 000 ($r = 10$) |
|---|---|---|---|---|---|---|---|---|
| 0,10 | 153,2 ± 35,1 | 3,6 ± 2,0 | 99,3 % | 67,3 % | 156,8 | 163,9 | 171,1 | 188,9 |
| 0,20 | 53,1 ± 17,2 | 6,4 ± 2,1 | 98,8 % | 88,7 % | 59,5 | 72,3 | 85,1 | **117,2** |
| **0,30** | **30,4 ± 11,2** | **9,3 ± 3,2** | **98,3 %** | **93,5 %** | 39,7 | 58,3 | **76,8** | 123,2 |
| 0,35 | 24,5 ± 8,9 | 11,0 ± 3,6 | 97,9 % | 94,8 % | 35,4 | **57,4** | 79,3 | 134,1 |
| 0,40 | 19,9 ± 7,6 | 13,2 ± 5,3 | 97,5 % | 95,8 % | 33,1 | 59,6 | 86,1 | 152,4 |
| 0,45 | 16,1 ± 6,7 | 16,0 ± 6,2 | 97,0 % | 96,6 % | **32,1** | 64,1 | 96,1 | 176,1 |
| 0,50 | 13,5 ± 6,0 | 19,0 ± 7,3 | 96,4 % | 97,1 % | 32,5 | 70,5 | 108,4 | 203,4 |
| 0,60 | 8,1 ± 4,1 | 26,2 ± 9,5 | 95,1 % | 98,3 % | 34,3 | 86,7 | 139,1 | 270,0 |
| 0,70 | 4,3 ± 3,2 | 37,2 ± 10,6 | 93,0 % | 99,1 % | 41,5 | 115,8 | 190,2 | 376,1 |
| 0,80 | 1,6 ± 1,9 | 54,5 ± 11,2 | 89,7 % | 99,7 % | 56,1 | 165,2 | 274,3 | 547,1 |
| 0,90 | 0,3 ± 0,6 | 92,0 ± 15,5 | 82,7 % | 99,9 % | 92,3 | 276,4 | 460,5 | 920,6 |

**Tabla B-6.** Umbral óptimo $\theta^\ast$ según la razón de costos $r = c_{\mathrm{FN}} / c_{\mathrm{FP}}$. Fuente: `resultados/politica_alertas_optimos.csv`.

| Razón de costos $r = c_{\mathrm{FN}} / c_{\mathrm{FP}}$ | Umbral óptimo $\theta^\ast$ | Falsas alarmas / 1 000 | No detectadas / 1 000 | Sensibilidad | Costo mínimo / 1 000 |
|---|---|---|---|---|---|
| 1 (simétrico) | 0,45 | 16,1 | 16,0 | 97,0 % | 32,1 |
| 2 | 0,40 | 19,9 | 13,2 | 97,5 % | 46,4 |
| 3 | 0,35 | 24,5 | 11,0 | 97,9 % | 57,4 |
| **5 (recomendado)** | **0,30** | **30,4** | **9,3** | **98,3 %** | **76,8** |
| 8 | 0,20 | 53,1 | 6,4 | 98,8 % | 104,4 |
| 10 | 0,20 | 53,1 | 6,4 | 98,8 % | 117,2 |

### 5.3 Recomendación operativa

En transporte intermunicipal de pasajeros, el costo de omitir una distracción real (riesgo de siniestro vial con decenas de pasajeros, responsabilidad civil y daño reputacional) es sustancialmente mayor que el costo de una falsa alarma sonora en cabina.

- **Umbral recomendado: $\theta = 0{,}30$** (óptimo para $r = 5$): logra una **sensibilidad del 98,3 %** (solo **9,3 distracciones no detectadas** por cada 1 000 imágenes, la mayoría de la clase ambigua `Other`), manteniendo una especificidad del **93,5 %** (**30,4 falsas alarmas** por cada 1 000 imágenes).
- **Reducción de fatiga de alarmas en operación real**: un umbral de `0,30` evaluado fotograma a fotograma todavía emitiría ~30 alertas falsas cada 1 000 cuadros (a 1 cuadro por segundo, casi dos por minuto). Por ello, la política en producción debe combinarse con una **ventana temporal de persistencia** (p. ej., emitir la alerta sonora solo si $P(\text{alerta} \mid \mathbf{x}_t) \ge 0{,}30$ en al menos 3 de 5 fotogramas consecutivos, ~2–3 segundos). Si los errores falsos son transitorios e independientes, la tasa efectiva de falsas alarmas cae por debajo de 1 por cada 1 000 segundos sin perder distracciones sostenidas como escribir mensajes o hablar por teléfono.

---

## 6. Pregunta de negocio 3: Medidas preventivas basadas en el modelo y sus errores

A partir de las clases de mayor riesgo, las métricas por clase y el diagnóstico de errores y Grad-CAM, se proponen cuatro medidas preventivas concretas para una empresa de transporte intermunicipal:

1. **Protocolo de tolerancia cero y bloqueo físico/tecnológico del celular en cabina** (ataca `Texting` y `Talking`, las distracciones mejor detectadas: $F_1 = 0{,}961$ y $0{,}974$):
   - Dado que el modelo detecta el uso del celular con muy alta confiabilidad (apenas 4 de 397 casos pasaron como sin alerta en la mejor semilla), las alertas confirmadas por uso de celular son aptas para **auditoría de seguridad vial, retroalimentación individual al conductor e incentivos por viajes sin incidentes**, complementados con cajas/soportes bloqueados para el teléfono durante el recorrido y radio de despacho manos libres.
2. **Estandarización de la cámara de cabina en buses y *fine-tuning* con datos propios** (ataca la principal causa de error observada en §3.2 y §4):
   - El 60 % de los peores errores ocurrieron en cabinas de bus (`IMG_2024...`) y el 30 % en encuadres frontales donde el celular se recortaba en el borde inferior. Antes de desplegar en una flota intermunicipal, la empresa debe fijar una **posición estándar de cámara lateral-superior** que abarque rostro, volante y regazo completo, y recolectar entre 1 500 y 3 000 fotogramas anotados en sus propios buses para realizar un ajuste fino local (*domain adaptation*).
3. **Subdivisión de la clase `Other` e integración con sensores de fatiga y telemetría** (ataca el 75 % de las distracciones no detectadas):
   - `Other` concentra 12 de las 16 distracciones no detectadas y el $F_1$ más bajo (`0,888`). En lugar de depender solo de una cámara RGB estática para esta categoría heterogénea, se recomienda complementar el clasificador con indicadores específicos de **somnolencia** (frecuencia de parpadeo / cierre ocular PERCLOS, cámara infrarroja para conducción nocturna) y **telemetría del vehículo** (frenadas bruscas, desvío de carril).
4. **Política de alertas escalonada con confirmación temporal** (ataca la confusión `Safe Driving ↔ Turning` y la fatiga de alarmas):
   - Usar una regla de doble nivel: (i) aviso suave/visual en tablero cuando la distracción persiste 2–3 segundos con $\theta = 0{,}30$; (ii) alerta sonora + registro en centro de control si supera 5 segundos o si corresponde específicamente a `Texting`/`Talking` (alta precisión, 97–98 %). Además, integrar la señal de las luces direccionales o el ángulo de dirección del bus permite suprimir automáticamente alertas durante maniobras legítimas de giro (`Turning`).

---

## 7. Limitaciones específicas de la Parte B

1. **Diferencia geográfica y de flota**: el conjunto de datos proviene de Bangladés y de grabaciones controladas en automóviles particulares (estilo *State Farm*), no de buses intermunicipales colombianos. Cabinas, uniformes, posición del volante (izquierda vs. derecha) y condiciones viales difieren del entorno operativo objetivo.
2. **Ausencia de contexto temporal**: el modelo clasifica fotogramas individuales. Como muestran los errores #3, #4 y #10, varias poses de `Turning` y `Other` son intrínsecamente ambiguas sin una secuencia de video de 1 a 3 segundos.
3. **Condiciones de iluminación y conducción nocturna**: la mayoría de las imágenes son diurnas con buena visibilidad. En rutas intermunicipales nocturnas el desempeño de una cámara RGB convencional se degradaría severamente sin iluminación infrarroja cercana (NIR).
4. **Heterogeneidad de la clase `Other`**: agrupa comportamientos muy distintos bajo una sola etiqueta, lo que impide diferenciar entre una acción breve de bajo riesgo (acomodarse el espejo) y una crítica (quedarse dormido).
5. **Presupuesto de búsqueda acotado y referencia provisional**: la búsqueda Optuna utilizó 8 ensayos de 8 épocas por familia debido al costo computacional en una GPU portátil (104 min totales para todo el pipeline). La CNN desde cero y las particiones corresponden a la implementación provisional de Parte A; si el Integrante 3 ajusta la CNN o las particiones, el pipeline de Parte B se reejecuta íntegramente con un solo comando.

---

## 8. Cacería de la alucinación (Parte B)

Los tres hallazgos documentados a continuación ocurrieron durante la construcción y verificación del pipeline del Módulo 2 con asistencia de agentes de IA.

### Hallazgo B-1 (datos y particiones): «`dHash` con distancia 6 y `StratifiedShuffleSplit` garantizan particiones balanceadas sin fuga»

1. **Prompt (extracto)**: «Agrupa duplicados cercanos por dHash antes de partir en 70/15/15 estratificado por clase para evitar fuga entre entrenamiento, validación y prueba».
2. **Respuesta de la IA**: configuró `max_hamming_dist = 6` con *Union-Find* y particionó los clústeres usando `StratifiedShuffleSplit`, reportando que el proceso había terminado sin fugas (`fuga_sha256_verificada = 0`).
3. **Sospecha**: al revisar el conteo de imágenes por clase en `data/processed/resumen_datos.json`, el conjunto de prueba tenía apenas 10 imágenes de `Talking on the Phone` y 11 de `Texting on Phone`, frente a 80 de `Turning` y 76 de `Other`.
4. **Evidencia**: con distancia de Hamming igual a 6 sobre un hash de 64 bits, el encadenamiento transitivo de *Union-Find* colapsó miles de imágenes distintas en solo 599 clústeres, incluyendo un **megaclúster de 1 934 imágenes**. Al asignar un megaclúster entero a entrenamiento, las clases quedaban vacías o severamente desbalanceadas en validación y prueba.
5. **Corrección**: reducir `max_hamming_dist` a `2` (3 341 clústeres limpios, tamaño máximo 126) y sustituir `StratifiedShuffleSplit` por una asignación voraz ordenada por tamaño de clúster que equilibra el déficit exacto de cada clase en cada partición. Las clases en prueba quedaron balanceadas entre 183 y 310 imágenes manteniendo `0` fugas SHA-256.
6. **Lección**: la verificación de «cero fugas» no garantiza particiones válidas; siempre se debe auditar la distribución de tamaños de clúster y el conteo final por clase × partición antes de entrenar.

### Hallazgo B-2 (rendimiento y arquitectura): «La CNN es demasiado pesada para esta GPU; habría que reducir el experimento»

1. **Prompt (extracto)**: «Ejecuta la búsqueda de hiperparámetros para la CNN y Transfer Learning en la GPU local».
2. **Respuesta de la IA**: la primera corrida quedó bloqueada con 0 % de utilización de GPU y luego, al reducir `num_workers`, cada ensayo de la CNN tomaba ~362 segundos (~6 minutos), sugiriendo simplificar el presupuesto o el número de semillas.
3. **Sospecha**: una CNN de 238 109 parámetros con imágenes de `224×224` en una RTX 4050 debería procesar 5 090 imágenes en pocos segundos por época, no en 45 segundos.
4. **Evidencia**: al inspeccionar `resumen_datos.json` y el monitor de GPU (`nvidia-smi`), se comprobó que cientos de imágenes crudas tenían resoluciones de hasta `4096×3072` (3–4 MB por JPEG). En Windows, `DataLoader(num_workers=4, persistent_workers=True)` generaba bloqueos entre procesos, y con `num_workers=0` la CPU pasaba >90 % del tiempo decodificando y redimensionando imágenes de 12 MP en disco cada época mientras la GPU esperaba inactiva.
5. **Corrección**: generar una caché determinista pre-redimensionada a `256×256` (`data/processed/images_256/`), precargar los tensores `uint8` en RAM (~1 GB) y trasladar el aumento de datos a la GPU mediante `torchvision.transforms.v2`. El tiempo por ensayo bajó de ~360 s a ~50–60 s (~6–7× más rápido), permitiendo completar los 16 ensayos de Optuna y las 60 corridas de semillas (30 × 2 familias) en 104 minutos.
6. **Lección**: antes de recortar rigor experimental (semillas o ensayos) por lentitud, hay que perfilar si el cuello de botella está en cómputo de GPU o en E/S de CPU/disco.

### Hallazgo B-3 (fuente de datos): «Usar la versión más reciente (v2) del dataset en Mendeley Data»

1. **Prompt (extracto)**: «Descarga el Multi-Class Driver Behavior Image Dataset de Mendeley Data y prepara el índice de clases».
2. **Respuesta de la IA**: al buscar el repositorio de Afridi et al., encontró la versión 2 (`6y3g6vs2k4`) como la más reciente del autor.
3. **Sospecha**: al consultar el inventario de archivos de la versión 2 antes de descargarla, solo aparecían 464 archivos individuales sueltos sin carpetas de clases, lejos de las ~7 286 imágenes reportadas en la descripción del dataset.
4. **Evidencia**: la versión 1 (`10.17632/mzb4b6dff3.1`, citada en el enunciado del curso) contiene el archivo comprimido completo de 2,55 GB con las 5 subcarpetas etiquetadas (`safe_driving`, `turning`, `texting_phone`, `talking_phone`, `other_activities`) y 7 286 imágenes; la versión 2 solo publicó el subconjunto adicional de fotografías de alta resolución sin la estructura completa.
5. **Corrección**: descargar y verificar explícitamente el DOI de la versión 1 (`mzb4b6dff3.1`) y registrar el conteo real por clase en `data/processed/resumen_datos.json`.
6. **Lección**: verificar siempre el tamaño, la estructura de carpetas y el conteo de muestras de un repositorio externo contra el artículo o ficha original antes de construir el cargador de datos.

---

## 9. Uso de IA (Parte B)

Se utilizó un agente de IA como asistente de implementación, depuración y documentación para el Módulo 2 (Parte B), bajo supervisión humana continua de las decisiones experimentales y de negocio. Los principales bloques de trabajo con prompts fueron:

1. Revisión de la estructura del repositorio (Módulo 1 como referencia) y diseño modular del paquete `modulo2_conduccion/` (`config/*.yaml`, `src/*.py`, `ejecutar_parteB.py`).
2. Descarga, auditoría de integridad, deduplicación por `dHash` y particionamiento balanceado por clúster (`preparar_datos.py`).
3. Implementación de la CNN desde cero y `TransferModel` (`ResNet18`, `MobileNetV3-Small`, `EfficientNet-B0`) con descongelamiento parcial, tasas diferenciales y aumentos en GPU (`modelos.py`, `datos_imagen.py`, `entrenar.py`).
4. Optimización del cuello de botella de E/S en Windows, ejecución de búsqueda Optuna TPE y protocolo de 30 semillas por familia (`busqueda.py`, `semillas.py`).
5. Evaluación multiclase, Grad-CAM, análisis de política de alertas (Pregunta 1), generación de figuras y redacción técnica (`evaluar.py`, `interpretabilidad.py`, `politica_alertas.py`, `figuras.py`).

Todas las tablas, cifras y diagnósticos visuales de este documento fueron verificados directamente contra los archivos generados en `resultados/` y la inspección visual de los paneles en `figuras/`. Las correcciones críticas (§8) surgieron de auditar dichos archivos y no de aceptar sin revisión las salidas iniciales del agente.

---

## Referencias (APA 7)

> *Nota: verificar el acceso activo a cada DOI antes de la entrega final del reporte integrado.*

Afridi, M. A. S., et al. (2024). *Multi-Class Driver Behavior Image Dataset* [Conjunto de datos]. Mendeley Data, V1. https://doi.org/10.17632/mzb4b6dff3.1

Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. En *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining* (pp. 2623–2631). ACM. https://doi.org/10.1145/3292500.3330701

Bergstra, J., Bardenet, R., Bengio, Y., & Kégl, B. (2011). Algorithms for hyper-parameter optimization. En *Advances in Neural Information Processing Systems 24* (pp. 2546–2554). Curran Associates.

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. En *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 770–778). IEEE. https://doi.org/10.1109/CVPR.2016.90

Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., Wang, W., Zhu, Y., Pang, R., Vasudevan, V., Le, Q. V., & Adam, H. (2019). Searching for MobileNetV3. En *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)* (pp. 1314–1324). IEEE. https://doi.org/10.1109/ICCV.2019.00140

Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. En *7th International Conference on Learning Representations (ICLR)*. https://doi.org/10.48550/arXiv.1711.05101

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. En *Proceedings of the IEEE International Conference on Computer Vision (ICCV)* (pp. 618–626). IEEE. https://doi.org/10.1109/ICCV.2017.74

Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., & Wojna, Z. (2016). Rethinking the inception architecture for computer vision. En *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 2818–2826). IEEE. https://doi.org/10.1109/CVPR.2016.308

Tan, M., & Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. En *Proceedings of the 36th International Conference on Machine Learning (ICML)* (pp. 6105–6114). PMLR.
