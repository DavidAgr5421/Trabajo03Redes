# Redes neuronales para series de tiempo, imágenes y recomendación: pronóstico de demanda, detección de conducción distractiva y recomendación de destinos

*Trabajo 3 · Redes neuronales y algoritmos bioinspirados · Universidad Nacional de Colombia, Facultad de Minas · 2026-02 · Profesor: Juan David Ospina Arango*

**Autores:** Santiago Álvarez Martínez (Módulo 1, Parte A) · David Agudelo Arboleda (Módulo 1, Parte B) · Sara Osorio Piñerez (Módulo 2, Parte A) · Daniel Felipe López Zapata (Módulo 2, Parte B) · Alejandro Agudelo Anaya (Módulo 3)

**Fecha:** 1 de diciembre de 2026

**Enlaces**

- Repositorio: <https://github.com/DavidAgr5421/Trabajo03Redes>
- Aplicación web: <https://trabajo03redes.streamlit.app/>
- Video promocional: <https://www.youtube.com/watch?v=qy8Bsc3cl_0>
- Videos de contribución individual:
    - Santiago Álvarez Martínez (Módulo 1, Parte A): <https://youtu.be/Wx5M-04pLWg>
    - David Agudelo Arboleda (Módulo 1, Parte B): <https://youtu.be/FGGqWwkjJbM>
    - Sara Osorio Piñerez (Módulo 2, Parte A): <https://youtu.be/5AFVI1kEhQE>
    - Daniel Felipe López Zapata (Módulo 2, Parte B): <https://youtu.be/nlbVFjg-VMI>
    - Alejandro Agudelo Anaya (Módulo 3): <https://youtu.be/cQcQLPCz5M4>
- Datos: los CSV originales están versionados en `datos_crudos/` (el de transporte comprimido con zstd: 733 MB → 33 MB).

---

## 1. Introducción y propósito

Una empresa de transporte intermunicipal de pasajeros nos planteó tres retos. Cada uno se resuelve con una familia distinta de redes neuronales y se evalúa contra una referencia no neuronal bajo las mismas reglas.

1. **Módulo 1: pronóstico de demanda (series de tiempo).** Estimar cuántos pasajeros tendrá cada ruta en los próximos 30 días, para programar sillas, vehículos y conductores con antelación.
2. **Módulo 2: conducción distractiva (imágenes).** Clasificar fotogramas de cabina en cinco conductas (conducción segura, giro, escribir en el teléfono, hablar por teléfono, otras) para emitir alertas al conductor y orientar medidas preventivas.
3. **Módulo 3: recomendación (sistemas de recomendación).** Recomendar destinos turísticos a los usuarios de una plataforma de viajes de la empresa, con un top-10 por usuario.

**Objetivo general.** Determinar, para cada reto, si una red neuronal aporta valor frente a una referencia más simple, y bajo qué condiciones, midiendo ese aporte con métricas, variabilidad entre semillas, costo de cómputo, interpretabilidad e impacto en el negocio.

**Objetivos específicos.**

1. Construir, para cada módulo, una referencia no neuronal y al menos una red neuronal final (el Módulo 1 incluye un perceptrón multicapa y una red recurrente; el Módulo 2, una CNN desde cero y un modelo de transferencia; el Módulo 3, Content-NCF), comparadas en las mismas particiones y con el mismo protocolo de evaluación.
2. Aplicar la regla de comparación justa: presupuesto de búsqueda de hiperparámetros igual dentro de cada módulo, 30 semillas independientes para cada red final y reporte de media, desviación estándar y rango.
3. Responder las preguntas de negocio de cada módulo con las cifras de esos experimentos.
4. Documentar los límites de los datos, los riesgos éticos y el uso de herramientas de IA, incluyendo los casos en que esa ayuda produjo resultados incorrectos y cómo los detectamos.

### 1.1 Resumen ejecutivo de hallazgos

Tabla 1 resume una o dos cifras por módulo. Todas se detallan en las secciones 3 a 5.

**Tabla 1.** Resumen de hallazgos por módulo. Fuente: elaboración propia con datos de `modulo1_demanda/resultados/`, `modulo2_conduccion/resultados/` y `modulo3/results/metrics/`.

| Módulo | Hallazgo principal | Cifras |
|---|---|---|
| 1. Demanda | Las redes no mejoran el pronóstico puntual frente al ingenuo estacional, pero sí el cuantil alto (P90), que es el que sirve para dimensionar flota. | MAE en prueba: ingenuo estacional 627,5; MLP 692,3 ± 36,1; GRU 691,5 ± 19,2. Pérdida cuantílica (τ = 0,9): 237,1 frente a 162,0 (MLP) y 166,3 (GRU); cobertura del P90 de 0,96 (ingenuo) frente a 0,90 (MLP). |
| 2. Conducción | El modelo de transferencia supera con claridad a la referencia lineal; la CNN desde cero no la supera y es inestable entre semillas. | $F_1$ macro en prueba: regresión logística 0,838; CNN desde cero 0,751 ± 0,137; transferencia (ResNet18) 0,944 ± 0,010. |
| 3. Recomendación | Ningún modelo se distingue de un ranking al azar con estos datos (999 usuarios, 1 000 destinos, 1 998 pares). | P@10 de Content-NCF en 30 semillas: 0,0011 ± 0,0006; referencia aleatoria teórica ≈ 0,001. Densidad de la matriz: 0,2 %. |

Tres ideas atraviesan el reporte. Primera, **la referencia simple es difícil de superar** cuando los datos son escasos: el ingenuo estacional gana en MAE (Módulo 1), la regresión logística sobre características preentrenadas gana a la CNN desde cero (Módulo 2) y la popularidad empata con la red (Módulo 3). Segunda, **una sola semilla engaña**: en el Módulo 2 la CNN va de $F_1$ = 0,328 a 0,837 según la semilla. Tercera, **el valor de una red puede estar en otra parte que la media**: en el Módulo 1 está en la incertidumbre (cuantil), y en el Módulo 2, en usar representaciones preentrenadas.

---

## 2. Fundamentación matemática común

Esta sección reúne las piezas que usan los tres módulos. Las fundamentaciones específicas (pérdidas de conteo y cuantílica, convolución, entropía cruzada, factorización) se resumen en las secciones 3 a 5 y se derivan por completo en los documentos del repositorio (`docs/fundamentacion_*.md` de cada módulo). Para el marco general seguimos a Goodfellow et al. (2016). Todo el código está escrito en PyTorch (Paszke et al., 2019). Tabla 5, Tabla 3 y Tabla 4 indican dónde se usa cada elemento en este proyecto.

### 2.1 La neurona artificial

Una neurona recibe un vector $\mathbf{x}\in\mathbb{R}^{n}$, lo combina linealmente con pesos $\mathbf{w}\in\mathbb{R}^{n}$ y un sesgo $b$, y aplica una función de activación no lineal $\phi$:

$$z=\mathbf{w}^{\top}\mathbf{x}+b,\qquad a=\phi(z).$$

Es una abstracción del modelo de neurona de McCulloch y Pitts (1943) y del perceptrón de Rosenblatt (1958). Una **capa densa** con $m$ neuronas agrupa los pesos en una matriz $\mathbf{W}\in\mathbb{R}^{m\times n}$: $\mathbf{a}=\phi(\mathbf{W}\mathbf{x}+\mathbf{b})$. Un **perceptrón multicapa** compone $K$ capas:

$$\mathbf{h}^{(0)}=\mathbf{x},\qquad \mathbf{h}^{(\ell)}=\phi_\ell\!\big(\mathbf{W}^{(\ell)}\mathbf{h}^{(\ell-1)}+\mathbf{b}^{(\ell)}\big),\quad \ell=1,\dots,K.$$

Sin no linealidad, la composición de capas colapsaría en una sola transformación afín. Con una no linealidad adecuada y suficientes neuronas, una red de una capa oculta puede aproximar cualquier función continua sobre un compacto (Cybenko, 1989; Hornik et al., 1989). Ese teorema garantiza que existe una red, no que el entrenamiento la encuentre ni que generalice con pocos datos; esta diferencia se ve en los tres módulos.

### 2.2 Funciones de activación usadas

Revisamos el código de los tres módulos (`modelos.py` de los módulos 1 y 2; `neural_models.py` del módulo 3). Las funciones que aparecen son las de Tabla 2.

**Tabla 2.** Funciones de activación y de salida usadas en el proyecto. Fuente: elaboración propia a partir del código de `modulo1_demanda/src/modelos.py`, `modulo2_conduccion/src/modelos.py` y `modulo3/src/neural_models.py`.

| Función | Definición | Derivada | Dónde se usa |
|---|---|---|---|
| ReLU | $\max(0,z)$ | $\mathbb{1}\{z>0\}$ | Capas ocultas del MLP y de la cabeza de la red recurrente (M1); bloques Conv–BN–ReLU y clasificador (M2); ramas de contenido y MLP de Content-NCF (M3). |
| Sigmoide | $\sigma(z)=\dfrac{1}{1+e^{-z}}$ | $\sigma(z)\,(1-\sigma(z))$ | Compuertas de LSTM y GRU (M1); salida de Content-NCF (M3). |
| Tangente hiperbólica | $\tanh(z)$ | $1-\tanh^2(z)$ | Candidato de celda de LSTM y GRU (M1); acotado del factor multiplicativo de la salida relativa (M1). |
| Softplus | $\log(1+e^{z})$ | $\sigma(z)$ | Positividad de la media, del cuantil y de la escala en las salidas absolutas del pronóstico (M1). |
| Exponencial | $e^{z}$ | $e^{z}$ | Factor $\exp(3\tanh(a/3))$ y dispersión $\alpha_r=\exp(\log\alpha_r)$ (M1). |
| Softmax | $p_k=\dfrac{e^{z_k}}{\sum_j e^{z_j}}$ | $\dfrac{\partial p_k}{\partial z_j}=p_k(\delta_{kj}-p_j)$ | Probabilidades de clase de la CNN y del modelo de transferencia (M2), implícita en la entropía cruzada. |

Comentarios sobre cada una:

- **ReLU** (Glorot et al., 2011) evita la saturación de la sigmoide y la tangente para $z>0$: su derivada es 1 en esa región, así que el gradiente no se atenúa al pasar por muchas capas. Su costo es que una neurona con $z\le 0$ para todas las entradas deja de aprender (neurona muerta).
- **Sigmoide y tanh** satisfacen $\sigma(z)\in(0,1)$ y $\tanh(z)\in(-1,1)$ y son las funciones naturales de las compuertas, que deben comportarse como interruptores suaves. Su derivada máxima es 0,25 y 1 respectivamente, y se anula en las colas: es la fuente del desvanecimiento del gradiente que motivó las celdas con compuertas.
- **Softplus** es una versión suave de ReLU: $\log(1+e^{z})>0$ para todo $z$. La usamos para forzar que la media de un conteo y la distancia del cuantil a la media sean positivas.
- **Softmax** convierte $C$ puntajes (*logits*) en una distribución de probabilidad. Combinada con la entropía cruzada tiene un gradiente simple, $\partial\ell/\partial z_k=p_k-y_k$ (se deduce en 4.2).

### 2.3 Entrenamiento: pérdida, gradiente y retropropagación

Los parámetros $\boldsymbol{\theta}$ se eligen minimizando el riesgo empírico regularizado

$$J(\boldsymbol{\theta})=\frac{1}{N}\sum_{i=1}^{N}\ell\big(f(\mathbf{x}_i;\boldsymbol{\theta}),y_i\big)+\Omega(\boldsymbol{\theta}),$$

con $\ell$ la pérdida de cada problema (log-verosimilitud negativa de conteo y pinball en el M1, entropía cruzada en el M2, entropía cruzada binaria en el M3) y $\Omega$ el término de regularización (sección 2.5).

**Retropropagación** (Rumelhart et al., 1986). Para el MLP de la sección 2.1, sea $\mathbf{z}^{(\ell)}=\mathbf{W}^{(\ell)}\mathbf{h}^{(\ell-1)}+\mathbf{b}^{(\ell)}$ y $\boldsymbol{\delta}^{(\ell)}=\partial J/\partial\mathbf{z}^{(\ell)}$. Por la regla de la cadena,

$$\boldsymbol{\delta}^{(K)}=\frac{\partial \ell}{\partial \mathbf{h}^{(K)}}\odot\phi_K'\!\big(\mathbf{z}^{(K)}\big),\qquad
\boldsymbol{\delta}^{(\ell)}=\Big(\mathbf{W}^{(\ell+1)\top}\boldsymbol{\delta}^{(\ell+1)}\Big)\odot\phi_\ell'\!\big(\mathbf{z}^{(\ell)}\big),$$

$$\frac{\partial J}{\partial \mathbf{W}^{(\ell)}}=\boldsymbol{\delta}^{(\ell)}\,\mathbf{h}^{(\ell-1)\top},\qquad
\frac{\partial J}{\partial \mathbf{b}^{(\ell)}}=\boldsymbol{\delta}^{(\ell)}.$$

Un pase hacia adelante guarda las activaciones y uno hacia atrás reutiliza los $\boldsymbol{\delta}^{(\ell+1)}$ para calcular los $\boldsymbol{\delta}^{(\ell)}$, de modo que el costo del gradiente completo es del mismo orden que el de la evaluación de la red. Ejemplo que usamos en el M2: con salida softmax y entropía cruzada, $\boldsymbol{\delta}^{(K)}=\mathbf{p}-\mathbf{y}$ (los factores $\phi'_K$ se cancelan).

**Redes recurrentes (BPTT).** En una LSTM (Hochreiter y Schmidhuber, 1997) o una GRU (Cho et al., 2014; ecuaciones en la sección 3.4) el estado $\mathbf{h}_t$ depende de $\mathbf{h}_{t-1}$ con los mismos parámetros en cada paso. Al desenrollar la red en la ventana de $L$ pasos, el gradiente respecto a $\boldsymbol{\theta}$ suma las contribuciones de todos los pasos (Werbos, 1990):

$$\frac{\partial J}{\partial\boldsymbol{\theta}}=\sum_{t=1}^{L}\frac{\partial J}{\partial \mathbf{h}_t}\,\frac{\partial \mathbf{h}_t}{\partial\boldsymbol{\theta}}\bigg|_{\text{directo}},\qquad
\frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_{s}}=\prod_{k=s+1}^{t}\frac{\partial \mathbf{h}_k}{\partial \mathbf{h}_{k-1}}.$$

El producto de jacobianos puede crecer o decrecer exponencialmente con $t-s$ (gradiente explosivo o desvanecido). La LSTM mitiga el desvanecimiento porque el estado de celda se actualiza de forma aditiva, $\mathbf{c}_t=\mathbf{f}_t\odot\mathbf{c}_{t-1}+\mathbf{i}_t\odot\tilde{\mathbf{c}}_t$ (Hochreiter y Schmidhuber, 1997), y el recorte de la norma del gradiente controla el explosivo (Pascanu et al., 2013). En el M1 recortamos la norma global a 5,0.

**Descenso por mini-lotes.** Cada actualización usa un lote de $B$ ejemplos, de modo que el gradiente es una estimación ruidosa del gradiente completo. Ese ruido es parte de la variabilidad entre semillas que medimos.

### 2.4 Optimizadores

Tabla 3 resume qué optimizador y qué tasa de decaimiento usó cada módulo. Sea $\mathbf{g}_t=\nabla_{\boldsymbol{\theta}}J_t(\boldsymbol{\theta}_{t-1})$ el gradiente del lote en el paso $t$ y $\eta$ la tasa de aprendizaje.

**SGD con momento.** $\mathbf{v}_t=\mu\,\mathbf{v}_{t-1}+\mathbf{g}_t$, $\ \boldsymbol{\theta}_t=\boldsymbol{\theta}_{t-1}-\eta\,\mathbf{v}_t$, con $\mu=0{,}9$ en el código del M2 (la búsqueda lo contempla, pero ninguna configuración final lo usa).

**Adam** (Kingma y Ba, 2015). Mantiene promedios móviles del gradiente y de su cuadrado,

$$\mathbf{m}_t=\beta_1\mathbf{m}_{t-1}+(1-\beta_1)\mathbf{g}_t,\qquad \mathbf{v}_t=\beta_2\mathbf{v}_{t-1}+(1-\beta_2)\,\mathbf{g}_t^{\odot 2},$$

corrige el sesgo de inicialización, $\hat{\mathbf{m}}_t=\mathbf{m}_t/(1-\beta_1^t)$ y $\hat{\mathbf{v}}_t=\mathbf{v}_t/(1-\beta_2^t)$, y actualiza

$$\boldsymbol{\theta}_t=\boldsymbol{\theta}_{t-1}-\eta\,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}.$$

Los valores por defecto son $\beta_1=0{,}9$, $\beta_2=0{,}999$, $\epsilon=10^{-8}$. El paso por coordenada queda normalizado por la escala del gradiente, lo que hace al método poco sensible al escalado de los parámetros. Esta propiedad es la que hace relevante el Hallazgo B-2 del Módulo 1 (sección 9): un gradiente proporcional a la escala de la ruta desbordaba el paso de Adam.

**AdamW** (Loshchilov y Hutter, 2019). Desacopla el decaimiento de pesos del gradiente:

$$\boldsymbol{\theta}_t=\boldsymbol{\theta}_{t-1}-\eta\left(\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}+\lambda\,\boldsymbol{\theta}_{t-1}\right).$$

Se diferencia de "Adam con $L_2$" (sección 2.5), donde $\lambda\boldsymbol{\theta}$ se suma al gradiente antes de entrar en $\mathbf{m}_t$ y $\mathbf{v}_t$.

**Programación de la tasa de aprendizaje.** En el M2 la tasa decae con coseno (Loshchilov y Hutter, 2017): $\eta_t=\tfrac12\eta_0\big(1+\cos(\pi t/T_{\max})\big)$. Con **tasas diferenciales** (modelo de transferencia), $\eta_{\text{bb}}\ll\eta_{\text{head}}$ para la base preentrenada y la cabeza nueva. La precisión mixta automática (Micikevicius et al., 2018) acelera el entrenamiento en GPU sin cambiar el algoritmo.

**Búsqueda de hiperparámetros.** Los tres módulos eligen los hiperparámetros con el estimador de Parzen estructurado en árbol (TPE; Bergstra et al., 2011) implementado en Optuna (Akiba et al., 2019), salvo el M3, que prueba tres configuraciones definidas a mano.

**Tabla 3.** Optimizador y programación de la tasa de aprendizaje por módulo. Fuente: elaboración propia a partir de `modulo1_demanda/config/mejor_*.yaml`, `modulo2_conduccion/config/mejor_*.yaml`, `modulo3/configs/final.json` y el código de entrenamiento de cada módulo.

| Módulo y modelo | Optimizador | Tasa de aprendizaje | Decaimiento de pesos $\lambda$ | Otros |
|---|---|---|---|---|
| M1, MLP | AdamW | $5{,}9\times10^{-4}$ | $7{,}4\times10^{-4}$ | Lote 128; recorte de gradiente 5,0 |
| M1, GRU | AdamW | $1{,}7\times10^{-4}$ | $1{,}4\times10^{-5}$ | Lote 256; recorte de gradiente 5,0 |
| M2, CNN desde cero | AdamW | $1{,}98\times10^{-3}$ | $1{,}25\times10^{-3}$ | Lote 64; coseno; AMP |
| M2, transferencia (ResNet18) | AdamW | cabeza $2{,}76\times10^{-4}$; base $4{,}73\times10^{-5}$ | $1{,}75\times10^{-4}$ | Lote 64; coseno; AMP |
| M3, Content-NCF | Adam con $L_2$ acoplado (`torch.optim.Adam` con `weight_decay`) | $10^{-3}$ | $10^{-5}$ | Lote 512 |

### 2.5 Regularización

La regularización reduce el sobreajuste, es decir, la brecha entre el error de entrenamiento y el de datos nuevos (Goodfellow et al., 2016, cap. 7). Tabla 4 indica qué técnicas usó cada módulo.

**Decaimiento de pesos ($L_2$).** Se añade a la pérdida $\Omega(\boldsymbol{\theta})=\tfrac{\lambda}{2}\|\boldsymbol{\theta}\|_2^2$, cuyo gradiente es $\lambda\boldsymbol{\theta}$. Con SGD sin momento, penalizar con $L_2$ y decaer los pesos son lo mismo: $\boldsymbol{\theta}\leftarrow(1-\eta\lambda)\boldsymbol{\theta}-\eta\,\mathbf{g}$. Con Adam deja de serlo: el término $\lambda\boldsymbol{\theta}$ entra en $\mathbf{m}_t$ y $\mathbf{v}_t$ y se divide por $\sqrt{\hat{\mathbf{v}}_t}$, de modo que los pesos con gradientes históricamente grandes se regularizan menos que los demás. AdamW (sección 2.4) aplica el decaimiento fuera de la normalización adaptativa y restituye el comportamiento esperado (Loshchilov y Hutter, 2019). Por eso M1 y M2 usan AdamW, y el M3 usa Adam con $L_2$ acoplado, con un $\lambda=10^{-5}$ tan pequeño que la diferencia es secundaria. La regresión logística del M2 usa $L_2$ explícito sobre $\mathbf{W}$ (Pedregosa et al., 2011).

**Dropout.** Durante el entrenamiento, cada unidad se anula con probabilidad $p$ y las demás se escalan por $1/(1-p)$ (versión invertida):

$$\tilde{\mathbf{h}}=\frac{\mathbf{m}\odot\mathbf{h}}{1-p},\qquad m_j\sim\mathrm{Bernoulli}(1-p).$$

En evaluación no se aplica. Evita que las unidades dependan de la presencia de otras específicas (Srivastava et al., 2014). Se usa en M1 (0,18 y 0,16 en las redes finales), M2 (0,28 y 0,14 en la CNN; 0,22 en la cabeza de transferencia) y M3 (0,2).

**Parada temprana.** Se detiene el entrenamiento cuando la métrica de validación deja de mejorar durante $P$ épocas (paciencia) y se restauran los mejores pesos (Prechelt, 1998). M2 usa $P=4$ sobre el $F_1$ macro de validación; M3 usa $P=4$ sobre la pérdida de validación. En el M1, la búsqueda usa una validación interna y la prueba reentrena un número fijo de pasos de gradiente igual al mejor de la validación, para no consumir como validación interna un periodo afectado por el hueco de reporte (sección 3.3).

**Normalización por lotes.** Para los valores $x_1,\dots,x_m$ de un canal en un lote, $\hat{x}_i=(x_i-\mu_{\mathcal{B}})/\sqrt{\sigma^2_{\mathcal{B}}+\epsilon}$ y $y_i=\gamma\hat{x}_i+\beta$, con $\gamma,\beta$ aprendidos (Ioffe y Szegedy, 2015). Estabiliza la escala de las activaciones y tiene un efecto regularizador, porque las estadísticas del lote añaden ruido. Se usa en cada bloque de la CNN del M2 (la derivación y el conteo de parámetros están en la sección 4.2).

**Suavizado de etiquetas.** Sustituye la etiqueta *one-hot* por $y_c^{\text{LS}}=(1-\varepsilon)\mathbb{1}\{c=y\}+\varepsilon/C$ (Szegedy et al., 2016), de modo que el modelo no puede llevar la pérdida a cero. El M2 lo usa en el modelo de transferencia con $\varepsilon=0{,}10$ (en la CNN, $\varepsilon=0$).

**Aumento de datos.** Aplica transformaciones aleatorias que conservan la etiqueta (recorte con reescalado, rotación de hasta 8° a 15°, perturbación de brillo y contraste, volteo horizontal con probabilidad 0,3 en el régimen fuerte) para ampliar efectivamente el conjunto de entrenamiento (M2).

**Muestreo de negativos.** En Content-NCF (M3) solo se observan interacciones positivas, así que se muestrean 4 destinos no observados por usuario y se etiquetan como 0. Es una forma de regularización implícita y de definición de la tarea: cambia lo que la red aprende a distinguir.

**Embeddings con parámetros compartidos.** En el M1 un solo modelo global se entrena con las 100 rutas principales y un *embedding* de ruta de dimensión 8 comparte patrones de calendario entre rutas. En nuestros experimentos redujo el sobreajuste frente a entrenar solo con las 10 rutas evaluadas.

**Tabla 4.** Técnicas de regularización por módulo. Fuente: elaboración propia a partir de los archivos de configuración y el código de cada módulo.

| Técnica | M1 (demanda) | M2 (conducción) | M3 (recomendación) |
|---|---|---|---|
| Decaimiento de pesos | AdamW | AdamW; $L_2$ en la regresión logística | $L_2$ acoplado en Adam |
| Dropout | Sí (0,16 a 0,18) | Sí | Sí (0,2) |
| Parada temprana | Protocolo de pasos fijos (validación interna) | Paciencia 4 sobre $F_1$ de validación | Paciencia 4 sobre pérdida de validación |
| Normalización por lotes | No | Sí (CNN) | No |
| Suavizado de etiquetas | No | Sí (transferencia, 0,10) | No |
| Aumento de datos | No | Sí | No |
| Muestreo de negativos | No | No | Sí (4 por usuario) |
| Recorte de gradiente | Sí (5,0) | No | No |

Tabla 5 completa esta sección con un mapa de las fundamentaciones propias de cada módulo.

**Tabla 5.** Dónde se desarrolla cada elemento matemático específico. Fuente: elaboración propia.

| Elemento | Módulo | Sección de este reporte | Derivación completa |
|---|---|---|---|
| Poisson, binomial negativa, pinball, MASE, cobertura | M1 | 3.3 | `modulo1_demanda/docs/fundamentacion_parteB.md` |
| Convolución, *pooling*, normalización por lotes, softmax, regresión logística, *bootstrap*, verificación de fuga | M2 | 4.2 | `modulo2_conduccion/docs/fundamentacion_parteA.md` |
| Ajuste fino, aumentos, métricas multiclase, política de alertas, Grad-CAM | M2 | 4.2 | `modulo2_conduccion/docs/fundamentacion_parteB.md` |
| Popularidad, Item-KNN, SVD, Content-NCF, entropía cruzada binaria, métricas de ranking | M3 | 5.2 | `modulo3/docs/FUNDAMENTACION_MATEMATICA.md` |

---

## 3. Módulo 1: pronóstico de demanda de pasajeros por ruta

### 3.1 Datos

**Fuente.** Usamos el conjunto *Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera*, publicado por la Superintendencia de Transporte de Colombia en datos.gov.co (Superintendencia de Transporte, s. f.), junto con la codificación geográfica DIVIPOLA del DANE (Departamento Administrativo Nacional de Estadística [DANE], s. f.). Cada fila es un despacho de un vehículo con cinco variables, descritas en Tabla 6.

**Tabla 6.** Diccionario de variables de la base de transporte. Fuente: elaboración propia con datos de la Superintendencia de Transporte y del documento de Parte A (`Modulo 1A/Documentación Módulo 1A.pdf`).

| Variable | Descripción |
|---|---|
| `TERMINAL` | Terminal terrestre habilitada donde se origina el despacho. |
| `MUNICIPIO_ORIGEN_RUTA` | Código DIVIPOLA de 5 dígitos del municipio de origen de la ruta. |
| `MUNICIPIO_DESTINO_RUTA` | Código DIVIPOLA de 5 dígitos del municipio de destino de la ruta. |
| `FECHA_DESPACHO` | Fecha calendario de salida del vehículo. |
| `PASAJEROS` | Número de viajeros movilizados en el despacho. |

**Descripción correcta del archivo.** El archivo `Base_de_Datos_de_Transporte_doce_meses.csv` tiene **11 614 572 registros** y cubre del **2 de abril de 2025 al 7 de abril de 2026** (371 días calendario), con 51 terminales, 287 municipios de origen, 786 de destino y 2 516 rutas dirigidas (pares origen-destino), de las cuales 1 226 cumplen el criterio de elegibilidad de la sección 3.2 (fuentes: `modulo1_demanda/data/processed/resumen_datos.json` y conteos del equipo sobre el CSV completo). El archivo está ordenado por fecha descendente. Su nombre dice "doce meses" y el periodo real es de poco más de doce meses (12 meses y 5 días).

> **Corrección de una descripción previa.** El documento inicial de la Parte A afirmaba que la base tenía 5 009 042 registros y 183 días (7 de octubre de 2025 a 7 de abril de 2026), y que la última fila estaba "truncada". Verificamos que ese análisis cargó solo 5 009 041 de las 11 614 572 filas: como el archivo está ordenado por fecha descendente, la lectura parcial dejó únicamente los registros más recientes y el corte apareció como una "fila truncada". Todas las cifras de este reporte provienen de la base completa. Las cifras del documento inicial que dependían del subconjunto (cobertura de 183 días, rutas más grandes, modelos de referencia de la Parte A, hipótesis H1 a H5 y sus resultados) se recalcularon o se descartaron.

**Calidad de los datos.**

- **Cruce con DIVIPOLA.** De los 795 códigos municipales distintos que aparecen como origen o destino, 789 cruzan con la tabla oficial del DANE (1 122 municipios) y **6 no**: 77101 a 77106, todos destinos de despachos desde la terminal de Cúcuta (16 857 registros, 0,15 % de la base). El documento inicial de la Parte A afirmaba un cruce del 100 %, cierto solo para el subconjunto que analizó. Esos registros no entran a las 10 rutas de evaluación.
- **Despachos con cero pasajeros.** Hay 845 994 registros con `PASAJEROS = 0` (7,3 % de los 11 614 572; el documento inicial reportaba 4,9 % sobre el subconjunto). La Parte A los eliminaba antes de agregar. En el pipeline final (el que produce todos los resultados de este reporte) se cuentan como despacho y suman cero pasajeros: no se eliminan (`resumen_datos.json`, campo `nota_ceros`).
- **Valores atípicos.** El máximo observado es 640 pasajeros en un solo despacho, superior a la capacidad física de un bus intermunicipal; 8 272 registros (0,07 %) superan 60 pasajeros y 1 651 superan 100. Se reportan y no se recortan; la Parte A inicial los eliminaba con el umbral de 60. No hay valores nulos ni negativos.
- **Días no confiables.** Hay dos tipos de huecos de reporte. Los **huecos globales** (del 30 de noviembre de 2025 al 1 de enero de 2026, con entre 60 y unos 14 000 registros diarios frente a unos 35 000 normales; más cierres de mes parciales y el último día de la base) suman 44 días. Los **cortes por ruta** (una ruta reporta menos del 15 % de la mediana de sus 28 días previos) suman 240 ruta-días en 41 rutas. Por ejemplo, Medellín→Rionegro reporta 0 pasajeros del 17 al 30 de marzo de 2026. Estos días se tratan como datos faltantes y no como demanda cero (Figura 1).
- **Consecuencia para la hipótesis de fin de año.** Como el hueco global cubre casi todo diciembre, la hipótesis de un aumento de demanda en fin de año (+34,7 % en el documento inicial) no se sostiene: con los datos completos, ese periodo es **no evaluable**.

Figura 1 muestra las series de las 10 rutas de evaluación con los días no confiables sombreados.

![Series diarias de pasajeros de las 10 rutas de evaluación](../modulo1_demanda/figuras/series_demanda.png)

**Figura 1.** Demanda diaria de las 10 rutas de evaluación, abril de 2025 a abril de 2026. Las franjas grises son días no confiables (hueco de reporte, carga parcial o corte de ruta). Fuente: elaboración propia con datos de la Superintendencia de Transporte (`modulo1_demanda/figuras/series_demanda.png`).

**Limitaciones de la fuente.** (1) Los registros capturan solo a los pasajeros que abordan en terminales habilitadas, no en paraderos intermedios, así que las series representan la demanda formal en terminal. (2) Cada sentido de una ruta es una serie independiente, aunque en la operación ambos sentidos comparten vehículos. (3) `PASAJEROS` mide ventas realizadas, no demanda potencial: en días de saturación, la demanda observada está censurada por la oferta.

### 3.2 Caso de uso y causalidad temporal

**Usuario y decisión.** El usuario directo es el área de planeación de operaciones y programación de despachos de la empresa. La decisión es la oferta de sillas, vehículos y conductores por corredor para los **próximos 30 días**. El pronóstico se emite al cierre operativo del día $T$ para los 30 días siguientes ($h=1,\dots,30$).

**Restricción de causalidad.** Ninguna variable puede depender de información desconocida en $T$. Los modelos usan observaciones de pasajeros hasta $T$ y variables de calendario que se conocen con antelación: día de la semana, festivos (Ley Emiliani), puentes festivos, Semana Santa y vacaciones escolares.

**Selección de rutas.** Se evalúan las 10 rutas con más pasajeros que tienen pasajeros en al menos el 90 % de los días confiables, excluyendo Cali→Puebloviejo (destino mal codificado: 878 km y sin ruta de regreso en los datos). Todos los modelos entrenan con las 100 rutas principales, porque con menos de un año de historia un modelo por ruta tendría unos 300 ejemplos.

### 3.3 Metodología

**Particiones por origen rodante** (horizonte $H=30$, pronóstico directo):

- **Validación:** 9 orígenes semanales, del 31 de agosto al 26 de octubre de 2025.
- **Prueba:** 4 orígenes, del 8 de febrero al 1 de marzo de 2026. El horizonte del cuarto origen llega hasta el 30 de marzo (el 31 está enmascarado como incompleto) y cubre el puente de San José (21 al 23 de marzo) y el inicio de Semana Santa (29 y 30 de marzo).

**Referencias (comparación justa).** (a) *Naive estacional* ($s=7$): el valor del mismo día de la semana más reciente. (b) *Regresión Poisson* con rezagos y calendario, con 12 configuraciones (6 valores de regularización × 2 números de rezagos) y 4 140 parámetros (30 salidas × 138 variables). Ambas entrenan con las 100 rutas, igual que las redes.

**Redes.** Un MLP con ventana de rezagos y una red recurrente (la búsqueda elige entre LSTM y GRU; ganó la GRU), ambas con pronóstico directo de las 30 salidas (Figura 2 y Figura 3).

![Arquitectura del MLP](../modulo1_demanda/figuras/arquitectura_mlp.png)

**Figura 2.** Arquitectura del MLP con ventana de rezagos (3 capas ocultas de 32 unidades; 23 776 parámetros). Fuente: elaboración propia con `modulo1_demanda/figuras/arquitectura_mlp.png`.

![Arquitectura de la red recurrente](../modulo1_demanda/figuras/arquitectura_rnn.png)

**Figura 3.** Arquitectura de la red recurrente final (GRU de 3 capas con 128 unidades y 2 capas densas de 256; 438 592 parámetros). Fuente: elaboración propia con `modulo1_demanda/figuras/arquitectura_rnn.png`.

**Presupuesto de búsqueda.** Optuna con TPE, semilla 0, 40 configuraciones por familia, optimizando el MAE medio en los orígenes de validación. El conjunto de prueba no interviene. El espacio de búsqueda tiene 13 dimensiones mixtas: ventana $L\in\{14,21,28,42\}$, capas, unidades, dropout, decaimiento de pesos, tasa de aprendizaje, lote, tipo de pérdida, tipo de salida, base del ingenuo, peso $\lambda$ del cuantil, dimensión del *embedding* y, para la recurrente, la celda. Tabla 7 resume presupuesto y complejidad.

**Tabla 7.** Presupuesto de búsqueda y complejidad (Módulo 1). Fuente: elaboración propia con datos de `modulo1_demanda/resultados/busqueda_*.csv` y `semillas_*.csv`.

| Familia | Configuraciones probadas | Tiempo de búsqueda | Mejor configuración (validación) | Parámetros entrenables |
|---|---|---|---|---|
| Naive estacional | 0 | 0 s | n. a. | 0 |
| Regresión Poisson (rezagos + calendario) | 12 | 30 s | $\alpha=0{,}3$; 28 rezagos | 4 140 |
| MLP | 40 | 568 s | $L=28$; 3 × 32 unidades; dropout 0,18; binomial negativa; salida relativa (media de 4 semanas) | 23 776 |
| RNN (GRU elegida) | 40 | 396 s | GRU de 3 capas × 128 + 2 densas de 256; $L=42$; dropout 0,16; binomial negativa | 438 592 |

Cada configuración final se entrenó con **30 semillas** (0 a 29): 482 s para el MLP y 309 s para la GRU en una RTX 3060. En la prueba se reentrena con todos los datos hasta el corte durante un número fijo de pasos de gradiente, igual al mejor de la validación con la misma semilla.

### 3.4 Fundamentación específica

Sea $y_{r,t}$ el número de pasajeros de la ruta $r$ el día $t$ y $s_r$ la media de entrenamiento de la ruta. Las entradas se transforman con $\tilde y_t=\log(1+y_t/s_r)$ y se añade una bandera de dato faltante imputado.

**Arquitecturas secuenciales.** Para cada paso $t$ de la ventana, con entrada $\mathbf{x}_t=[\tilde y_t,m_t,\mathbf{c}_t]$ (valor transformado, bandera de faltante y calendario), la **LSTM** (Hochreiter y Schmidhuber, 1997) calcula

$$
\begin{aligned}
\mathbf{f}_t&=\sigma(\mathbf{W}_f\mathbf{x}_t+\mathbf{U}_f\mathbf{h}_{t-1}+\mathbf{b}_f), &
\mathbf{i}_t&=\sigma(\mathbf{W}_i\mathbf{x}_t+\mathbf{U}_i\mathbf{h}_{t-1}+\mathbf{b}_i), &
\mathbf{o}_t&=\sigma(\mathbf{W}_o\mathbf{x}_t+\mathbf{U}_o\mathbf{h}_{t-1}+\mathbf{b}_o),\\
\tilde{\mathbf{c}}_t&=\tanh(\mathbf{W}_c\mathbf{x}_t+\mathbf{U}_c\mathbf{h}_{t-1}+\mathbf{b}_c), &
\mathbf{c}_t&=\mathbf{f}_t\odot\mathbf{c}_{t-1}+\mathbf{i}_t\odot\tilde{\mathbf{c}}_t, &
\mathbf{h}_t&=\mathbf{o}_t\odot\tanh(\mathbf{c}_t),
\end{aligned}
$$

y la **GRU** (Cho et al., 2014), que fue la celda elegida por la búsqueda, usa

$$
\begin{aligned}
\mathbf{z}_t&=\sigma(\mathbf{W}_z\mathbf{x}_t+\mathbf{U}_z\mathbf{h}_{t-1}+\mathbf{b}_z), &
\mathbf{r}_t&=\sigma(\mathbf{W}_r\mathbf{x}_t+\mathbf{U}_r\mathbf{h}_{t-1}+\mathbf{b}_r),\\
\tilde{\mathbf{h}}_t&=\tanh\!\big(\mathbf{W}_h\mathbf{x}_t+\mathbf{U}_h(\mathbf{r}_t\odot\mathbf{h}_{t-1})+\mathbf{b}_h\big), &
\mathbf{h}_t&=(1-\mathbf{z}_t)\odot\mathbf{h}_{t-1}+\mathbf{z}_t\odot\tilde{\mathbf{h}}_t
\end{aligned}
$$

(la convención de PyTorch; en Cho et al. los papeles de $\mathbf{z}_t$ y $1-\mathbf{z}_t$ están intercambiados, lo que es equivalente). El último estado oculto $\mathbf{h}_T$ se concatena con el calendario futuro $\mathbf{c}_{T+1:T+H}$ y el *embedding* de ruta $\mathbf{e}_r$, y un MLP entrega las $2H$ salidas. El MLP con ventana de rezagos aplica directamente $\mathbf{h}^{(\ell)}=\mathrm{Dropout}(\mathrm{ReLU}(\mathbf{W}^{(\ell)}\mathbf{h}^{(\ell-1)}+\mathbf{b}^{(\ell)}))$ sobre el vector aplanado de rezagos, banderas, calendario y *embedding*. El pronóstico es **directo**: las 30 salidas se producen a la vez, sin realimentar predicciones, lo que evita la acumulación de error de la estrategia recursiva.

**Salida relativa al ingenuo estacional.** La red entrega $[\mathbf{a},\mathbf{c}]\in\mathbb{R}^{2H}$ y la media y el cuantil 0,9 son

$$\mu_{r,T+h}=b_{r,T+h}\,\exp\!\big(3\tanh(a_h/3)\big)+10^{-3},\qquad q^{(0{,}9)}_{r,T+h}=\mu_{r,T+h}+b_{r,T+h}\,\mathrm{softplus}(c_h),$$

con $b_{r,T+h}$ la base estacional (media de las últimas 4 observaciones del mismo día de la semana). La red parte de la referencia cuando $a_h\approx0$ y su corrección multiplicativa está acotada a $[e^{-3},e^{3}]$. Garantiza $\mu>0$ y $q^{(0{,}9)}\ge\mu$ (sin cruce de cuantiles).

**Pérdida de conteo.** El error cuadrático supone varianza constante; los conteos de pasajeros tienen varianza creciente con el nivel y la media predicha podría ser negativa. Con la verosimilitud Poisson, $\mathcal{L}_{\text{Pois}}=\frac1N\sum_i(\mu_i-y_i\log\mu_i)$ (sin la constante $\log y_i!$), cuyo gradiente respecto a $\mu_i$ es $1-y_i/\mu_i$. Como los conteos están sobredispersos, usamos la **binomial negativa**, que surge de una mezcla Poisson–Gamma (Salinas et al., 2020):

$$\mathrm{Var}(y)=\mu+\alpha\mu^2,\qquad \mathcal{L}_{\text{NB}}=-\frac1N\sum_i\Big[\log\Gamma(y_i+\tfrac1\alpha)-\log\Gamma(\tfrac1\alpha)-\log\Gamma(y_i+1)-\tfrac1\alpha\log(1+\alpha\mu_i)+y_i\log\tfrac{\alpha\mu_i}{1+\alpha\mu_i}\Big],$$

con $\alpha_r$ aprendido por ruta. Cuando $\alpha\to0$ se recupera la Poisson.

**Pérdida cuantílica (pinball).** Para $\tau\in(0,1)$,

$$\rho_\tau(y-q)=\max\{\tau(y-q),(\tau-1)(y-q)\}.$$

Su riesgo esperado $R(q)$ tiene derivada $R'(q)=F(q)-\tau$, que se anula en $q^\ast=F^{-1}(\tau)$ (Koenker y Bassett, 1978). Equivale a la verosimilitud de la distribución de Laplace asimétrica (Yu y Moyeed, 2001).

**Pérdida total.** Para mantener gradientes de orden 1 cuando las rutas difieren en escala (de 80 a 5 000 pasajeros por día), ambos términos se dividen por la escala de la ruta:

$$\mathcal{L}=\frac{1}{N}\sum_{i=1}^{N}\frac{\ell_{\text{conteo}}(y_i,\mu_i)}{s_{r(i)}}+\lambda\,\frac{1}{N}\sum_{i=1}^{N}\frac{\rho_{0{,}9}(y_i-q_i)}{s_{r(i)}},$$

con una máscara que excluye las posiciones sin dato confiable. La elección de la binomial negativa y el valor de $\lambda\approx2{,}2$ salieron de la búsqueda.

**Métricas.** MAE y RMSE; **MASE** $=\mathrm{MAE}_r/\big[\tfrac{1}{n-7}\sum_{t=8}^{n}|y_{r,t}-y_{r,t-7}|\big]$, que compara con el ingenuo estacional dentro de muestra (Hyndman y Koehler, 2006); pérdida cuantílica media $\mathrm{QL}_{0{,}9}$; y **cobertura** $\mathrm{Cob}_{0{,}9}=\frac1n\sum\mathbb{1}\{y\le q^{(0{,}9)}\}$, que para un cuantil calibrado debe estar cerca de 0,9.

**Del cuantil a la decisión.** Si dimensionar con $d$ cuesta $c_u$ por pasajero no atendido y $c_o$ por capacidad sobrante, el costo esperado $c_u\mathbb{E}(Y-d)^+ + c_o\mathbb{E}(d-Y)^+$ se minimiza en el cuantil $F^{-1}\!\big(c_u/(c_u+c_o)\big)$ (problema del vendedor de periódicos). Dimensionar con el P90 es óptimo cuando quedarse corto cuesta 9 veces más que sobrar.

### 3.5 Análisis descriptivo e hipótesis (Parte A)

**Hipótesis recalculadas con la serie completa** (371 días), que **corrigen el análisis del documento inicial de la Parte A**, basado en un subconjunto de 183 días. Las hipótesis se contrastan para las 10 rutas de evaluación, solo con días confiables, comparando cada periodo con los días ordinarios del mismo día de la semana (sin festivo, puente, Semana Santa ni vacaciones escolares). Se usan las pruebas de Kruskal–Wallis (H1) y Mann–Whitney (H2 a H5) y una regresión con verificación de Kendall (H6); no se corrige por pruebas múltiples, por lo que la fila agregada de las 10 rutas es la lectura más robusta (`modulo1_demanda/resultados/hipotesis_demanda.csv`). Tabla 8 resume los resultados.

**Tabla 8.** Contraste de hipótesis de demanda con los datos completos. Entre paréntesis, rutas individuales (de 10) con veredicto confirmado. Fuente: elaboración propia con datos de `modulo1_demanda/resultados/hipotesis_demanda.csv`.

| Hipótesis | Resultado agregado (10 rutas) | Rutas confirmadas |
|---|---|---|
| H1. La demanda varía según el día de la semana | Confirmada: amplitud (máx − mín)/media de 22,1 %; mayor demanda el viernes (+10 %) y menor el miércoles (−12 %); $p<10^{-70}$ | 10 de 10 |
| H2a. Festivos modifican la demanda | Confirmada: +20,4 % ($p=6{,}2\times10^{-9}$) | 9 de 10 (Bogotá→Sogamoso no confirmada) |
| H2b. Puentes festivos (vie–dom previos a lunes festivo) modifican la demanda | Confirmada: +22,1 % ($p=2{,}8\times10^{-28}$) | 7 de 10 (2 no confirmadas, 1 parcial) |
| H3. Aumento en fin de año | **No evaluable** (el hueco de reporte cubre el periodo) | n. a. |
| H4a. Semana Santa de 2025 (13 a 20 de abril) | Confirmada: +27,9 % ($p=7{,}2\times10^{-9}$) | 4 de 10 (5 no confirmadas, 1 parcial) |
| H4b. Semana Santa de 2026 (29 de marzo a 5 de abril) | **No evaluable** (sin datos confiables suficientes) | n. a. |
| H5. Vacaciones de mitad de año (15 de junio a 15 de julio de 2025) | Confirmada: +15,8 % ($p=7{,}0\times10^{-31}$) | 9 de 10 |
| H6. Tendencia creciente a lo largo del periodo | Confirmada en el agregado: +6,2 % anual ($p=1{,}4\times10^{-5}$) | 5 de 10 (hay pendientes negativas, como −58 % en Bogotá→Sibaté) |

Dos ejemplos de heterogeneidad entre rutas: en festivos, Bogotá→Girardot sube 25,0 % pero Bogotá→Sibaté baja 28,4 %; el retorno Girardot→Bogotá sube 102,9 %. Las rutas de movilidad cotidiana y las de turismo de fin de semana se comportan de forma opuesta.

La descomposición STL de la ruta de mayor volumen aparece en Figura 4.

![Descomposición STL de Bogotá-Sibaté](../modulo1_demanda/figuras/descomposicion_11001-25740.png)

**Figura 4.** Descomposición STL (periodo 7) de la ruta Bogotá→Sibaté (11001-25740) y perfil mensual. Fuente: elaboración propia con datos de la Superintendencia de Transporte (`modulo1_demanda/figuras/descomposicion_11001-25740.png`).

### 3.6 Resultados en prueba

Tabla 9 y Tabla 10 resumen el desempeño agregado y por bloque de horizonte. Tabla 11 desglosa por ruta.

**Tabla 9.** Métricas en el bloque de prueba (4 orígenes × 30 días × 10 rutas, días válidos). Redes: media ± desviación estándar [mín; máx] de 30 semillas; referencias deterministas. Fuente: elaboración propia con datos de `modulo1_demanda/resultados/tabla_comparacion_prueba.csv`.

| Modelo | MAE | RMSE | MASE | Pérdida cuantílica (τ = 0,9) | Cobertura del P90 |
|---|---|---|---|---|---|
| Naive estacional | **627,5** | 1009,8 | **0,758** | 237,1 | 0,962 |
| Regresión Poisson | 655,7 | 1002,0 | 0,770 | 249,8 | 0,937 |
| MLP | 692,3 ± 36,1 [664,5; 851,1] | **962,7 ± 42,0** [929,0; 1152,3] | 0,925 ± 0,053 [0,882; 1,128] | **162,0 ± 8,3** [153,0; 197,8] | **0,903 ± 0,043** [0,712; 0,971] |
| GRU | 691,5 ± 19,2 [653,3; 729,9] | 966,4 ± 32,1 [914,4; 1024,6] | 0,927 ± 0,034 [0,888; 1,025] | 166,3 ± 5,9 [156,7; 184,9] | 0,883 ± 0,058 [0,743; 0,952] |

**Tabla 10.** MAE por bloque de horizonte en prueba. Fuente: elaboración propia con datos de `modulo1_demanda/resultados/tabla_comparacion_prueba.csv`.

| Modelo | Días 1–7 | Días 8–14 | Días 15–30 |
|---|---|---|---|
| Naive estacional | 470 | 545 | 736 |
| Regresión Poisson | 491 | 586 | 762 |
| MLP | 535 ± 45 | 592 ± 48 | 809 ± 37 |
| GRU | 543 ± 19 | 597 ± 26 | 802 ± 30 |

**Tabla 11.** Métricas por ruta en prueba (h = 1–30; redes: media ± desviación estándar de 30 semillas). Fuente: elaboración propia con datos de `modulo1_demanda/resultados/tabla_comparacion_por_ruta_prueba.csv`.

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

1. **Pronóstico puntual.** Ninguna red supera a las referencias en MAE ni en MASE; ni siquiera la mejor semilla de la GRU (653,3) alcanza al ingenuo estacional (627,5). En RMSE las redes son mejores (963 a 966 frente a 1010) porque cometen menos errores muy grandes en los picos. Por ruta (Tabla 11), las redes mejoran al ingenuo en Bogotá→Sibaté, Bogotá→Girardot, Bogotá→Cali, Girardot→Bogotá (solo la GRU), Ipiales→Cali y Ibagué→Bogotá, y pierden en Medellín→Rionegro y Sogamoso→Bogotá, rutas más estables.
2. **Cuantil alto.** La pérdida cuantílica baja 32 % (162 frente a 237) y la cobertura del P90 queda cerca de 0,90. El P90 de las referencias se construye con un factor empírico que resulta demasiado ancho (cobertura 0,96): cubre de más a costa de capacidad ociosa.
3. **Error por horizonte** (Figura 5). Crece con $h$ para todos los modelos. El pico en $h\approx20$–23 y 27–30 corresponde al puente de San José y al inicio de Semana Santa, que ningún modelo anticipa del todo: la historia de entrenamiento no contiene ningún ciclo anual completo.
4. **Variabilidad entre semillas** (Figura 10). La GRU es más estable en prueba que el MLP (desviación estándar del MAE de 19 frente a 36), aunque en validación una semilla de la GRU divergió (MAE de 1238). Con una sola semilla habríamos podido concluir que la red "empata" (mejor semilla: 653) o que pierde por mucho (peor: 851).
5. **Curvas de aprendizaje** (Figura 6 y Figura 7). La pérdida de validación se estanca en 5 a 20 épocas mientras la de entrenamiento sigue bajando: el problema está limitado por los datos (unos 10 meses de historia), no por la capacidad del modelo.
6. **Búsqueda** (Figura 8 y Figura 9). El MAE de validación de las 40 configuraciones se mueve en un rango estrecho alrededor de los 620 a 640 pasajeros (mejor MLP: 621,2; mejor GRU: 636,8), de modo que la búsqueda ajusta poco más allá de los mejores valores.

![Error por horizonte](../modulo1_demanda/figuras/error_por_horizonte.png)

**Figura 5.** MAE y MASE por horizonte $h=1,\dots,30$ en prueba, con banda mín–máx entre semillas. Fuente: elaboración propia con datos de `modulo1_demanda/resultados/` (`modulo1_demanda/figuras/error_por_horizonte.png`).

![Curvas de aprendizaje del MLP](../modulo1_demanda/figuras/curvas_aprendizaje_mlp.png)

**Figura 6.** Curvas de aprendizaje del MLP final con la época de parada. Fuente: elaboración propia con datos de `modulo1_demanda/resultados/historial_mlp_semilla*.json`.

![Curvas de aprendizaje de la red recurrente](../modulo1_demanda/figuras/curvas_aprendizaje_rnn.png)

**Figura 7.** Curvas de aprendizaje de la GRU final con la época de parada. Fuente: elaboración propia con datos de `modulo1_demanda/resultados/historial_rnn_semilla*.json`.

![Búsqueda de hiperparámetros del MLP](../modulo1_demanda/figuras/busqueda_mlp.png)

**Figura 8.** MAE de validación de cada una de las 40 configuraciones probadas del MLP. Fuente: elaboración propia con datos de `modulo1_demanda/resultados/busqueda_mlp.csv`.

![Búsqueda de hiperparámetros de la red recurrente](../modulo1_demanda/figuras/busqueda_rnn.png)

**Figura 9.** MAE de validación de cada una de las 40 configuraciones probadas de la red recurrente. Fuente: elaboración propia con datos de `modulo1_demanda/resultados/busqueda_rnn.csv`.

![Comparación entre semillas](../modulo1_demanda/figuras/comparacion_semillas.png)

**Figura 10.** Diagramas de caja de las 30 semillas de cada red frente a las referencias deterministas. Fuente: elaboración propia con datos de `modulo1_demanda/resultados/semillas_mlp.csv` y `semillas_rnn.csv`.

Figura 11 y Figura 12 comparan pronóstico y demanda real por ruta; la segunda contiene la temporada alta de marzo.

![Pronóstico frente a real](../modulo1_demanda/figuras/pronostico_vs_real_panel.png)

**Figura 11.** Pronóstico frente a demanda real en las 10 rutas de evaluación, con la banda entre la media μ y el P90 de la red. Fuente: elaboración propia con datos de `modulo1_demanda/resultados/pred_*.parquet`.

![Pronóstico frente a real, último origen](../modulo1_demanda/figuras/pronostico_vs_real_panel_ultimo.png)

**Figura 12.** Igual que la figura anterior para el último origen de prueba (1 de marzo de 2026), que contiene el puente de San José y el inicio de Semana Santa. Fuente: elaboración propia con datos de `modulo1_demanda/resultados/pred_*.parquet`.

### 3.7 Preguntas de negocio

#### Pregunta 1 y 2: flota y conductores para los próximos 30 días

> **Nota de procedencia.** Estos resultados se calcularon sobre la serie completa (11 614 572 registros) con el pronóstico de la mejor red, y **reemplazan** el análisis de flota y conductores del documento inicial de la Parte A, que se basaba en un subconjunto de la base (sección 3.1).

**Método.** Con el pronóstico de la mejor red (media entre semillas de $\mu$ y de $q^{(0{,}9)}$ del último origen de prueba, 2 a 31 de marzo de 2026) se dimensiona por ruta y por día (`modulo1_demanda/src/dimensionamiento.py`). Para cada sentido,

$$\text{despachos}=\Big\lceil \frac{D}{\text{cap}\cdot\text{occ}}\Big\rceil,\qquad
\text{ciclo}=\frac{2\,\text{dist}}{v}+2\,t_{\text{alist}},\qquad
\text{vueltas}=\max\!\Big(1,\Big\lfloor\frac{H_{\text{op}}}{\text{ciclo}}\Big\rfloor\Big).$$

Una vuelta (ida más regreso) cubre un despacho en cada sentido, así que los dos sentidos de un corredor $c=\{A\to B,\,B\to A\}$ **se acoplan**: la flota se fija por el sentido más exigente, y los conductores se calculan con las horas efectivas de trabajo de cada vehículo y la jornada legal:

$$\text{vehículos}_c=\Big\lceil\frac{\max(\text{despachos}_{AB},\,\text{despachos}_{BA})}{\text{vueltas}}\Big\rceil,\qquad
\text{turnos}=\Big\lceil\frac{\text{vueltas usadas}\cdot\text{ciclo}}{J}\Big\rceil,$$

$$\text{conductores}_c=\Big\lceil \text{vehículos}_c\cdot\text{turnos}\cdot\frac{7}{d_{\text{lab}}}\cdot\frac{1}{1-a}\Big\rceil.$$

Los totales del corredor se atribuyen a cada sentido en proporción a sus despachos. Esto resuelve la limitación de la versión anterior, que dimensionaba cada ruta dirigida por separado.

**Parámetros y fuentes** (`modulo1_demanda/config/operacion.yaml`). Tabla 12 resume cuáles son normativos y cuáles son supuestos del equipo.

**Tabla 12.** Parámetros del dimensionamiento de flota y conductores. Fuente: elaboración propia con datos de `modulo1_demanda/config/operacion.yaml` y la normativa citada.

| Parámetro | Valor | Origen |
|---|---|---|
| Capacidad por clase de vehículo | microbús 12, microbús grande 19, bus 40 sillas | Normativo en cuanto a grupos: Decreto 1079 de 2015, arts. 2.2.1.4.7.3 y 2.2.1.4.7.4 (Presidencia de la República, 2015) y Ley 769 de 2002, art. 2 (Congreso de Colombia, 2002); la capacidad exacta la fija la ficha de homologación, así que los valores son supuestos dentro del rango |
| Jornada del conductor $J$ | 7 h por día (42 h semanales en 6 días) | Ley 336 de 1996, art. 36 (Congreso de Colombia, 1996); Código Sustantivo del Trabajo (CST) art. 161 modificado por la Ley 2101 de 2021, con 42 h semanales desde el 15 de julio de 2026 (Congreso de Colombia, 2021; Presidente de la República, 1950) |
| Días laborables $d_{\text{lab}}$ | 6 por semana (factor de descanso 7/6) | CST art. 172 (descanso dominical remunerado) |
| Vacaciones | 15 días hábiles al año, dentro del ausentismo | CST art. 186 |
| Segundo conductor | Recorridos de más de 8 h | Resolución 315 de 2013, art. 6 (Ministerio de Transporte, 2013); se registra como umbral, no se modela aparte |
| Ausentismo $a$ | 8 % | **Supuesto del equipo**: no encontramos una tasa oficial; incluye vacaciones e incapacidades y se analiza en sensibilidad |
| Ocupación objetivo, velocidad media, alistamiento, horas de operación | 0,85; 55 km/h; 0,5 h por extremo; 18 h | Supuestos de política y de operación. La distancia es en línea recta, así que subestima la vial |

**Resultados.** Con el pronóstico puntual, las 10 rutas (7 corredores) requieren en promedio 562 vehículos por día (**pico de 695**) y 1 802 conductores por día (**pico de 2 243**). Con el P90, 730 vehículos por día (**pico de 899**) y 2 339 conductores (**pico de 2 901**). Acumulado en los 30 días, la flota-día es 16 861 con la media y 21 896 con el P90, y los conductores-día son 54 067 y 70 169. Tabla 13 detalla el pico por corredor.

**Tabla 13.** Vehículos y conductores en el día pico de cada corredor, 2 a 31 de marzo de 2026. Fuente: elaboración propia con datos de `modulo1_demanda/resultados/flota_30d.csv`.

| Corredor | Clase de vehículo (por sentido) | Vehículos pico (μ) | Conductores pico (μ) | Vehículos pico (P90) | Conductores pico (P90) |
|---|---|---|---|---|---|
| 05001-05615 Medellín → Rionegro | microbús | 33 | 126 | 43 | 164 |
| 11001-15759 Bogotá ↔ Sogamoso | microbús grande | 152 | 579 | 197 | 750 |
| 11001-25307 Bogotá ↔ Girardot | microbús / microbús grande | 118 | 449 | 153 | 583 |
| 11001-25740 Bogotá → Sibaté | microbús | 62 | 236 | 81 | 309 |
| 11001-73001 Bogotá ↔ Ibagué | bus | 56 | 214 | 72 | 274 |
| 11001-76001 Bogotá ↔ Cali | microbús grande / bus | 240 | 609 | 311 | 789 |
| 52356-76001 Ipiales → Cali | bus | 92 | 234 | 119 | 302 |
| **Suma de picos diarios simultáneos** | | **695** | **2 243** | **899** | **2 901** |

La suma de la última fila es el pico del total diario, que no coincide con la suma de las columnas porque los corredores no alcanzan su máximo el mismo día. Los corredores con ciclos largos (Bogotá↔Cali e Ipiales→Cali) hacen una sola vuelta por día, y por eso requieren muchos vehículos y solo 2 turnos de conductor por vehículo (frente a 3 en los demás).

Figura 13 muestra el perfil diario de flota y conductores.

![Flota y conductores a 30 días](../modulo1_demanda/figuras/flota_conductores_30d.png)

**Figura 13.** Flota y conductores necesarios por día durante los 30 días del horizonte, con pronóstico puntual y con P90. Fuente: elaboración propia con datos de `modulo1_demanda/resultados/flota_30d.csv`.

**Sensibilidad.** Si la demanda real resulta 10 % mayor o menor que el pronóstico, el pico de vehículos pasa de 695 a 763 (+9,8 %) o a 626 (−9,9 %), y el de conductores de 2 243 a 2 464 o a 2 023. Tabla 14 varía cada supuesto en $\pm10\,\%$ y $\pm20\,\%$ (la tabla completa, con el P90, está en `sensibilidad_flota.csv`). El parámetro más influyente es la **capacidad por vehículo**, con elasticidad del pico de vehículos de aproximadamente $-1{,}0$ (entre $-0{,}83$ y $-1{,}24$ según el tamaño de la variación), seguido de la **demanda**, con elasticidad cercana a $+1{,}0$ (0,98 a 0,99). Las horas de operación y la velocidad solo importan cuando se reducen en 20 % (elasticidades de $-1{,}64$ y $-1{,}56$) y casi nada cuando aumentan. La ocupación objetivo tiene un efecto irregular (no monótono). Atribuimos esas irregularidades al redondeo hacia arriba y a la reasignación de clase de vehículo, pero no lo verificamos con un experimento aparte. El ausentismo no está incluido en este barrido: su efecto es directo (multiplica los conductores por $1/(1-a)$) y no se barrió en el análisis.

**Tabla 14.** Sensibilidad del pico de vehículos y conductores (pronóstico puntual; base: 695 vehículos y 2 243 conductores). Fuente: elaboración propia con datos de `modulo1_demanda/resultados/sensibilidad_flota.csv`.

| Parámetro | Variación | Pico de vehículos | Pico de conductores |
|---|---|---|---|
| Demanda ($\times$ factor) | −20 % | 557 | 1 799 |
| Demanda ($\times$ factor) | −10 % | 626 | 2 023 |
| Demanda ($\times$ factor) | +10 % | 763 | 2 464 |
| Demanda ($\times$ factor) | +20 % | 832 | 2 685 |
| Capacidad por vehículo | −20 % | 867 | 2 798 |
| Capacidad por vehículo | +20 % | 579 | 1 870 |
| Horas de operación | −20 % | 923 | 2 344 |
| Horas de operación | +20 % | 659 | 2 139 |
| Velocidad media | −20 % | 912 | 3 010 |
| Velocidad media | +20 % | 666 | 1 941 |
| Ocupación objetivo | −20 % | 692 | 2 332 |
| Ocupación objetivo | +20 % | 704 | 2 340 |

Un hallazgo operativo: reducir las horas de operación en 20 % aumenta los vehículos a 923 y los conductores a 2 344, porque cada vehículo hace menos vueltas por día. Figura 14 resume gráficamente los barridos.

![Sensibilidad de la flota](../modulo1_demanda/figuras/sensibilidad_flota.png)

**Figura 14.** Sensibilidad de la flota total y del pico de vehículos a los supuestos operativos. Fuente: elaboración propia con datos de `modulo1_demanda/resultados/sensibilidad_flota.csv`.

#### Pregunta 3: valor del pronóstico

**Método.** Se compara la mejor red (GRU, 30 semillas) con la mejor referencia (ingenuo estacional) sobre los 4 orígenes de prueba, dimensionando con la media o con el P90. Pasajeros sin atender $=\max(0,\,y-\text{sillas ofrecidas})$; vehículos-día sobrantes $=\max(0,\text{planeados}-\text{requeridos})$. La demanda real exigía 95 245 vehículos-día. Tabla 15 presenta los resultados.

**Tabla 15.** Valor del pronóstico en prueba (4 orígenes × 30 días × 10 rutas). Fuente: elaboración propia con datos de `modulo1_demanda/resultados/q3_resumen.csv`.

| Modelo | Dimensiona con | % pasajeros sin atender | Pasajeros sin atender | Vehículos-día sobrantes | Vehículos-día faltantes |
|---|---|---|---|---|---|
| Naive estacional | μ (puntual) | 2,95 % | 107 960 | 9 805 | 6 395 |
| Naive estacional | P90 | 0,36 % | 13 248 | 54 238 | 615 |
| GRU (30 semillas) | μ (puntual) | 4,19 ± 1,61 % | 153 397 ± 58 799 | 8 219 ± 2 747 | 10 084 ± 2 946 |
| GRU (30 semillas) | P90 | 0,68 ± 0,27 % | 24 767 ± 9 930 | 28 013 ± 6 367 | 1 756 ± 918 |

Con un costo total de $c_u$ por pasajero sin atender más $c_v$ por vehículo-día sobrante, el cuantil óptimo es $\tau^\ast=c_u/(c_u+c_v/A)$ con $A\approx64$ sillas efectivas por vehículo-día; el P90 es óptimo cuando un vehículo-día sobrante cuesta lo mismo que unos 7 pasajeros perdidos. Figura 15 y Figura 16 barren la razón $r=c_v/c_u$.

![Costo según la razón de costos](../modulo1_demanda/figuras/q3_costos.png)

**Figura 15.** Costo total en función de la razón $r=c_v/c_u$ para cada modelo y cuantil de dimensionamiento. Fuente: elaboración propia con datos de `modulo1_demanda/resultados/q3_costos.csv`.

![Opción ganadora por razón de costos](../modulo1_demanda/figuras/q3_barras.png)

**Figura 16.** Resumen de la valoración del pronóstico por modelo y regla de dimensionamiento. Fuente: elaboración propia con datos de `modulo1_demanda/resultados/q3_resumen.csv`.

- Con $r\le0{,}2$ (perder un pasajero es muy caro) gana el P90 del ingenuo, que casi no deja a nadie en tierra.
- Con $0{,}5\le r\le3$ gana el **P90 de la red**: cubre casi lo mismo (0,7 % sin atender) con la mitad de vehículos-día sobrantes que el P90 del ingenuo (28 013 frente a 54 238).
- Con $r\ge5$ gana el **pronóstico puntual del ingenuo**, porque la ocupación objetivo de 85 % ya funciona como colchón (dimensionar con $\mu/0{,}85$ equivale a un cuantil por encima de la media).
- Con $r=10$, el P90 de la red cuesta en promedio 250 734 unidades menos que el P90 del ingenuo, más de 4,6 desviaciones estándar entre semillas (desviación de 54 135), y gana en las 30 semillas.

**Recomendación.** Dimensionar con un cuantil alto de la red si la empresa valora la pérdida de un pasajero (ingreso más daño reputacional) en al menos un tercio del costo de un vehículo-día ocioso; en caso contrario, el ingenuo puntual con ocupación del 85 % es suficiente.

#### Pregunta 4: temporada alta

Tabla 16 compara, con el pronóstico del último origen de prueba, los periodos de temporada alta que el horizonte contiene frente a periodos normales equivalentes. El fin de año no puede evaluarse por el hueco de reporte.

**Tabla 16.** Efecto de la temporada alta sobre la demanda, la flota y los conductores (pronóstico puntual y P90). Fuente: elaboración propia con datos de `modulo1_demanda/resultados/temporada_alta.csv`.

| Ventana (frente a un periodo normal equivalente) | Demanda | Δ demanda | Vehículos pico adicionales (μ / P90) | Conductores pico adicionales (μ / P90) |
|---|---|---|---|---|
| Puente de San José, semana 17 a 23 de marzo (frente a 10 a 16) | μ | +9,2 % | +57 / +73 | +183 / +236 |
| Puente de San José, sáb–lun 21 a 23 de marzo (frente a 14 a 16) | μ | +11,5 % | +60 / +76 | +201 / +259 |
| Inicio de Semana Santa, dom–mar 29 a 31 de marzo (frente a 15 a 17) | μ | +12,1 % | +69 / +83 | +221 / +264 |

**Recomendación de contratación.** El pico adicional es de 57 a 69 vehículos con el pronóstico puntual (8 % a 10 % de los 695 del pico base) y de 73 a 83 con el P90 (8 % a 9 % de 899), y dura de 3 a 7 días. Con esa magnitud y duración, nuestra recomendación es **no ampliar la flota propia**, que quedaría ociosa el resto del año, sino cubrir el excedente con **arrendamiento temporal o convenios con otras empresas** y reservar los vehículos propios para la demanda base. Es un juicio basado en estas cifras: el análisis no incluye costos de arrendamiento ni de convenios, y la decisión final depende de la razón de costos $r$ de la Pregunta 3 [PENDIENTE: costos reales de arrendamiento y de convenios].

Para los tres periodos el P90 da incrementos relativos de demanda ligeramente menores (8,8 %, 11,0 % y 11,3 %) pero requiere más vehículos y conductores adicionales en términos absolutos. Los incrementos del pronóstico (9 % a 12 %) son más moderados que los que se observaron en los datos para los puentes (+22,1 %) y la Semana Santa de 2025 (+27,9 %), consistente con que ningún modelo anticipa del todo estos picos (sección 3.6).

### 3.8 Discusión: qué aportó la red frente a la referencia

- **Métricas.** En MAE y MASE, el ingenuo estacional es mejor (627,5 frente a 692 y 691,5). En RMSE y en pérdida cuantílica, las redes son mejores (RMSE de 963 frente a 1 010; pérdida cuantílica de 162 frente a 237). La cobertura del P90 de 0,90 frente a 0,96 indica un cuantil mejor calibrado.
- **Variabilidad entre semillas.** La desviación del MAE es de 36,1 en el MLP y 19,2 en la GRU, del mismo orden que la diferencia entre las dos referencias (628 frente a 656). Con una semilla, el orden entre modelos podría cambiar.
- **Costo de cómputo.** Las referencias tardan segundos. La búsqueda más las 30 semillas cuestan unos 15 y 13 minutos por red en una GPU RTX 3060.
- **Interpretabilidad.** El ingenuo y la regresión Poisson son directamente interpretables. La red parte del ingenuo y aprende una corrección multiplicativa acotada, lo que permite inspeccionar cuánto se aleja de la referencia, pero no explica por qué.
- **Negocio.** Para el pronóstico puntual, la red no justifica su complejidad: su diferencia de costo con el ingenuo es indistinguible del ruido entre semillas. Para el cuantil alto, sí: reduce los vehículos-día sobrantes a la mitad con una cobertura equivalente. El valor está en cuantificar la incertidumbre, no en mejorar la media.

**Aprendizajes.**

1. La calidad de los datos pesó más que cualquier hiperparámetro. Tratar los huecos de reporte como faltantes y no como ceros fue la decisión más importante.
2. Un modelo global entrenado con 100 rutas redujo el sobreajuste frente a entrenar solo con las 10 evaluadas.
3. La salida relativa al ingenuo convierte la red en un modelo de correcciones, pero con 10 meses de historia la corrección aprendida no generaliza mejor que la referencia en la media.
4. Las pérdidas de conteo necesitan normalización cuando las rutas difieren en escala.
5. Con 30 semillas cambian las conclusiones que habríamos sacado con una.

### 3.9 Limitaciones

- **Poca historia:** menos de un año, sin un ciclo anual completo y con el fin de año perdido en el hueco de reporte. La estacionalidad anual no puede aprenderse.
- **Pocos orígenes de prueba:** solo 4, porque la base termina el 7 de abril de 2026 y el horizonte es de 30 días.
- **Días festivos marcados como incompletos:** el umbral global también marca el Viernes Santo de 2025 y del 31 de marzo al 5 de abril de 2026; puede tratarse de caídas reales de despachos en días santos y no de fallas de reporte. [PENDIENTE Parte A: revisar este criterio.]
- **Demanda censurada por la oferta:** el P90 aprende la variabilidad de lo observado, no de la demanda latente.
- **Parámetros operativos parcialmente supuestos:** la jornada, los descansos y los grupos de capacidad tienen sustento normativo, pero la capacidad exacta por vehículo, la ocupación objetivo, la velocidad, las horas de operación, el alistamiento y el ausentismo (8 %) son supuestos del equipo. La distancia de las rutas es en línea recta y subestima la vial.
- **Pregunta 3 sin acople de sentidos:** la valoración del pronóstico (Q3) dimensiona cada ruta dirigida por separado y usa una jornada de 8 h, a diferencia de las Preguntas 1 y 2.

---

## 4. Módulo 2: clasificación de conducción distractiva

### 4.1 Datos y caso de uso

**Caso de uso.** El conductor recibe una alerta sonora o visual en cabina, mientras maneja, cuando el sistema detecta una conducta de riesgo (escribir en el teléfono, hablar por teléfono u otros comportamientos riesgosos). El supervisor de flota recibe después un registro del evento (hora, ruta y tipo de conducta), no un flujo de video. La alerta busca que el conductor retome la atención; el registro alimenta medidas preventivas (capacitación y conversación con el conductor), no sanciones automáticas. El vehículo impone cámara de tipo celular o de cabina, cómputo limitado a bordo y baja latencia. Como supuesto del equipo, la decisión debe tomarse en menos de un segundo por imagen [PENDIENTE: justificar este supuesto con una fuente o una medición]. El modelo de transferencia final tiene 11,2 millones de parámetros (10,6 millones entrenables), manejable en un dispositivo de borde moderno; la CNN desde cero tiene 238 109.

**Fuente y construcción.** Usamos el *Multi-Class Driver Behavior Image Dataset* (Afridi et al., 2024), descrito en *Data in Brief* (Afridi et al., 2025a). El artículo declara como repositorio Zenodo (Afridi et al., 2025b) y el enunciado del curso cita Mendeley Data (Afridi et al., 2024). Como no podíamos asumir que ambos contuvieran lo mismo, descargamos el archivo de Zenodo y verificamos el SHA-256 de las 7 276 imágenes de `particiones.csv`: coinciden las 7 276. Según el artículo, 178 conductores fueron fotografiados en Dhaka con dos teléfonos (iPhone 11 y Moto Edge 50 Fusion), con etiquetado manual en cinco clases. El artículo declara 7 286 imágenes; pudimos leer 7 276 (10 archivos corruptos: 4 de `Turning` y 6 de `Other`).

**Aumento de datos previo a la publicación.** El artículo se contradice. Su sección 3.3 dice que el aumento se aplicó en línea durante el entrenamiento (rotación hasta 15°, volteo horizontal, brillo y recorte aleatorio), mientras que la sección 3.4 y su Tabla 2 muestran variantes guardadas en disco (rotación y zoom, volteo horizontal y vertical, brillo, cizalla, escala y desplazamiento) en la misma carpeta de su clase original. Su diagrama de flujo coloca el aumento **antes** de la división en entrenamiento, validación y prueba, lo que, si se aplicó así, implica fuga de información. Su matriz de confusión suma exactamente 1 500 por clase (7 500 imágenes, más que el conjunto completo) y no describe el modelo ni el protocolo; por eso no la usamos como referencia.

**Imágenes por clase y partición.** Tabla 17 muestra la composición, y Figura 17 la ilustra.

**Tabla 17.** Imágenes por clase y partición. Fuente: elaboración propia con datos de `modulo2_conduccion/resultados/distribucion_clase_particion.csv`.

| Clase | Imágenes | % del total | Entrenamiento | Validación | Prueba |
|---|---|---|---|---|---|
| Safe Driving | 1 679 | 23,1 | 1 146 | 223 | 310 |
| Turning | 1 339 | 18,4 | 937 | 200 | 202 |
| Texting on Phone | 1 561 | 21,5 | 1 119 | 249 | 193 |
| Talking on the Phone | 1 513 | 20,8 | 1 068 | 241 | 204 |
| Other | 1 184 | 16,3 | 820 | 181 | 183 |
| **Total** | **7 276** | 100 | 5 090 | 1 094 | 1 092 |

![Distribución de imágenes por clase y partición](../modulo2_conduccion/figuras/distribucion_clase_particion.png)

**Figura 17.** Distribución de imágenes por clase y por partición. Fuente: elaboración propia con datos de `modulo2_conduccion/resultados/distribucion_clase_particion.csv`.

**Resolución.** El artículo afirma que cada imagen mide 400×600 píxeles y, en otra sección, que todas se redimensionaron a 224×224. Los datos no concuerdan: el 91,1 % (6 629) mide 640×480; hay 183 imágenes de 683×384 en formato PNG con nombres de archivo que empiezan por una fecha de 2019 (el artículo dice que todo se recolectó en octubre de 2024 en formato JPEG), y fotografías de teléfono de hasta 4096×3072 (por ejemplo, 182 de 3072×4096 y 135 de 2460×3280).

**Procedencia probable.** El 91,1 % de las imágenes es JPEG de 640×480 con nombres `img_N.jpg` (N entre 0 y 102 129). Ese formato (resolución, patrón de nombres y rango de numeración cercano a los 102 150 archivos de la competencia) **coincide con el de *State Farm Distracted Driver Detection*** (State Farm, 2016), que el propio artículo cita. Ese conjunto contiene 22 424 imágenes etiquetadas de solo 26 conductores, con cuadros consecutivos casi idénticos. Solo cerca del 6 % de las imágenes (`IMG_2024…`, fotos de teléfono de alta resolución) parece de producción propia de los autores. Es una **hipótesis fuerte, no demostrada**: no comparamos imagen por imagen con el original. Si fuera cierta, (1) la descripción del artículo no correspondería a la mayor parte del conjunto, y habría que revisar las condiciones de uso de los datos originales; y (2) las particiones, hechas por clústeres de copias casi idénticas pero no por conductor, pondrían a los mismos conductores en entrenamiento, validación y prueba, de modo que las métricas medirían en buena medida el reconocimiento de conductores y escenas ya vistos. Una verificación posible es recuperar `driver_imgs_list.csv` de la competencia, que asigna un identificador de conductor a cada `img_N.jpg`, y repetir la evaluación dejando conductores completos fuera de entrenamiento.

**Análisis descriptivo.**

- **Balance de clases.** Desbalance moderado: la razón entre la clase mayor (`Safe Driving`, 1 679) y la menor (`Other`, 1 184) es 1,42, por lo que reportamos el $F_1$ macro junto con la exactitud. La prueba no es proporcional por clase (`Safe Driving` es 28,4 % de la prueba y 23,1 % del total, por la partición por clústeres): un clasificador que siempre dijera `Safe Driving` tendría 28 % de exactitud.
- **Iluminación y orientación** (Tabla 18). Las clases difieren poco en brillo (7 puntos como máximo frente a una dispersión de 12 a 16 dentro de cada clase) y casi no hay imágenes oscuras (percentil 5 de 76,8 o más), aunque el artículo menciona imágenes nocturnas. Es una medida cruda [PENDIENTE: confirmar mirando las imágenes más oscuras].
- **Ángulo, tipo de vehículo y encuadre.** En `modulo2_conduccion/figuras/ejemplos_por_clase.png`, la gran mayoría de las imágenes son de 640×480 y muestran el interior de un automóvil con la cámara en el costado del copiloto, de perfil o tres cuartos y con el conductor casi completo (torso, brazos y volante), con el teléfono visible en las clases correspondientes; una minoría son fotografías de mayor resolución tomadas dentro de un bus, con el conductor de frente y encuadre más cercano, y hay imágenes de 683×384 de otra cámara con marca de tiempo. En algunas imágenes de `Turning` el conductor queda girado o parcialmente tapado. Estas variables no se miden automáticamente: es una inspección visual de 20 ejemplos. Figura 18 muestra ejemplos representativos de cada clase.
- **Duplicados.** No hay duplicados exactos por SHA-256. El agrupamiento por *dHash* (distancia de Hamming ≤ 2) produjo 3 341 clústeres para 7 276 imágenes, con uno de hasta 126; 79 clústeres tienen etiquetas mezcladas (ruido de etiquetas o fusiones por encadenamiento del hash).

**Tabla 18.** Iluminación (brillo medio, escala 0–255) y orientación por clase. Fuente: elaboración propia con datos de `modulo2_conduccion/resultados/resumen_iluminacion_por_clase.csv`.

| Clase | Media | Desv. est. | Percentil 5 | % verticales |
|---|---|---|---|---|
| Safe Driving | 93,6 | 13,0 | 79,2 | 5,8 |
| Turning | 95,1 | 13,6 | 80,3 | 5,3 |
| Texting on Phone | 91,8 | 11,5 | 76,8 | 2,1 |
| Talking on the Phone | 93,1 | 11,7 | 77,7 | 2,6 |
| Other | 98,9 | 16,3 | 79,1 | 9,2 |

![Ejemplos por clase](../modulo2_conduccion/figuras/ejemplos_por_clase.png)

**Figura 18.** Ejemplos representativos de cada clase. Fuente: elaboración propia con imágenes del *Multi-Class Driver Behavior Image Dataset* (`modulo2_conduccion/figuras/ejemplos_por_clase.png`).

**Hipótesis previas sobre las clases difíciles y su resultado.**

- **H1: `Other` será la más difícil**, porque agrupa conductas heterogéneas (beber, conversar con pasajeros, somnolencia). **Confirmada**: su $F_1$ medio en 30 semillas es 0,476 en la CNN y 0,888 en la transferencia, la peor clase en ambos.
- **H2: `Safe Driving` y `Turning` se confundirán** (en ambas el conductor está atento con las manos en el volante). **Refutada en la CNN** (0 errores entre ellas en la matriz de la mejor semilla); en la transferencia sí se confunden en 9 de sus 48 errores.
- **H3: `Texting` y `Talking` se confundirán** (ambas involucran un teléfono). **Refutada en gran parte**: en la CNN ninguna imagen de `Texting` se predice como `Talking` y solo 3 en sentido contrario, probablemente porque la posición de la mano (oreja o regazo) es muy distinta.

### 4.2 Metodología y fundamentación

**Partición sin fuga.** Calculamos para cada imagen el SHA-256 y un *dHash* de 64 bits; las imágenes con el mismo SHA-256 o con distancia de Hamming ≤ 2 se agruparon (Union-Find) y cada clúster completo se asignó a una sola partición (semilla 42), aproximando la proporción 70/15/15 por clase. La partición es la misma para todos los modelos. El *dHash* convierte la imagen a escala de grises de $9\times8$ y fija $h_{r,c}=\mathbb{1}\{g_{r,c+1}>g_{r,c}\}$; la distancia es la de Hamming sobre los 64 bits.

**Por qué no basta y cómo se verificó.** El SHA-256 no puede fallar como verificación (los duplicados exactos ya están en el mismo clúster) y el *dHash* es frágil frente a volteos, rotaciones, recortes y cambios de brillo, que son las transformaciones del aumento original. Por eso añadimos una verificación independiente con *embeddings* de una ResNet18 preentrenada y congelada, **centrados** con la media de entrenamiento $\bar{\boldsymbol{\phi}}$:

$$s(\mathbf{x},\mathbf{x}')=\frac{\tilde{\boldsymbol{\phi}}(\mathbf{x})^{\top}\tilde{\boldsymbol{\phi}}(\mathbf{x}')}{\|\tilde{\boldsymbol{\phi}}(\mathbf{x})\|\,\|\tilde{\boldsymbol{\phi}}(\mathbf{x}')\|},\qquad
s^{*}(\mathbf{q})=\max_{\mathbf{x}\in\mathcal{D}_{\text{train}}}\max\{s(\mathbf{q},\mathbf{x}),\,s(\mathbf{q}^{\leftrightarrow},\mathbf{x})\},$$

donde $\mathbf{q}^{\leftrightarrow}$ es el espejo horizontal. Una imagen es sospechosa si $s^{*}\ge\tau$. Tabla 19 presenta los resultados y Figura 19 las distribuciones de similitud.

**Tabla 19.** Imágenes cuyo vecino más cercano en entrenamiento supera cada umbral de similitud coseno. Fuente: elaboración propia con datos de `modulo2_conduccion/resultados/fuga_resumen.csv`.

| Similitud ≥ | Validación | Prueba | Entrenamiento → otro clúster |
|---|---|---|---|
| 0,90 | 124 (11,3 %) | 136 (12,5 %) | 531 (10,4 %) |
| 0,95 | 8 (0,7 %) | 9 (0,8 %) | 50 (1,0 %) |
| 0,98 | 0 | 0 | 0 |

![Similitud coseno entre particiones](../modulo2_conduccion/figuras/fuga_similitud.png)

**Figura 19.** Distribución de la similitud coseno con características centradas entre particiones. Fuente: elaboración propia con datos de `modulo2_conduccion/resultados/fuga_*.csv`.

Ninguna imagen de validación ni de prueba llega a 0,98 y solo 9 de 1 092 de prueba superan 0,95, una tasa igual a la de entrenamiento contra otros clústeres. Al excluir las 136 imágenes con similitud ≥ 0,90, el $F_1$ macro de la regresión logística pasa de 0,838 a 0,826: el efecto es pequeño. La hipótesis de que los números de archivo consecutivos señalaran fotos de una misma sesión no se confirmó (781 pares consecutivos con similitud mediana de −0,011). **Lo que esta verificación no cubre:** (1) solo contempla el volteo horizontal; (2) la sensibilidad se calculó solo con la regresión logística, que usa los mismos *embeddings*, así que es en parte circular [PENDIENTE: repetirla con las predicciones de la CNN y del transfer]; (3) **no descarta fuga por conductor**: descarta copias casi idénticas, no que un mismo conductor aparezca en entrenamiento y prueba.

**Modelo de referencia.** Regresión logística multinomial con $L_2$ sobre los 512 descriptores de una ResNet18 preentrenada en ImageNet (Deng et al., 2009; He et al., 2016) y congelada, estandarizados con media y desviación de entrenamiento. Con *logits* $\mathbf{z}=\mathbf{W}\tilde{\boldsymbol{\phi}}+\mathbf{b}$ y $\mathbf{W}\in\mathbb{R}^{5\times512}$, minimiza

$$\tfrac12\|\mathbf{W}\|_F^2+C_{\text{reg}}\sum_{i=1}^{N}\big(-\log p_{i,c_i}\big),$$

estrictamente convexo en $\mathbf{W}$, por lo que tiene un único mínimo, hallado con L-BFGS (Liu y Nocedal, 1989; Pedregosa et al., 2011). Como es determinista, 30 semillas darían el mismo modelo; su incertidumbre se reporta como intervalo *bootstrap* del 95 % por percentiles, remuestreando $B=1000$ veces las 1 092 imágenes de prueba (Efron y Tibshirani, 1993). Tiene $5\cdot512+5=2\,565$ parámetros; se probaron 7 valores de $C_{\text{reg}}$ y se eligió 0,1 por $F_1$ macro de validación (0,773).

**CNN desde cero.** Cuatro bloques `Conv3×3 → BatchNorm → ReLU → MaxPool 2×2` con 24, 48, 96 y 192 canales, *pooling* promedio global, `Dropout(0,28)`, `Linear 192→96`, `ReLU`, `Dropout(0,14)` y `Linear 96→5` (Figura 20). La convolución, con núcleo $\mathbf{W}\in\mathbb{R}^{C_{\text{out}}\times C_{\text{in}}\times k\times k}$, es

$$Y_{o,i,j}=\sum_{c=1}^{C_{\text{in}}}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1}W_{o,c,u,v}\,X_{c,\;si+u-p,\;sj+v-p},\qquad H_{\text{out}}=\Big\lfloor\frac{H+2p-k}{s}\Big\rfloor+1.$$

Las convoluciones no usan sesgo, porque la normalización por lotes que las sigue lo absorbería. El *pooling* máximo $2\times2$ con paso 2 propaga el gradiente solo al argmax de cada ventana, y el promedio global $z_c=\frac{1}{HW}\sum_{i,j}X_{c,i,j}$ resume cada canal. Con $C=(3,24,48,96,192)$, el número de parámetros es

$$P=\sum_{b=1}^{4}\big(9\,C_{b-1}C_b+2C_b\big)+(192\cdot96+96)+(96\cdot5+5)=696+10\,464+41\,664+166\,272+18\,528+485=238\,109.$$

**Softmax y entropía cruzada.** Con $p_k=e^{z_k}/\sum_j e^{z_j}$ y etiquetas $\mathbf{y}\in\{0,1\}^C$, la probabilidad multinomial de un ensayo es $\prod_k p_k^{y_k}$. Maximizar la verosimilitud de $N$ imágenes independientes equivale a minimizar la entropía cruzada $\ell=-\frac1N\sum_i\sum_k y_{ik}\log p_{ik}$. Si la clase verdadera es $c$, $\ell=-z_c+\log\sum_je^{z_j}$ y $\partial\ell/\partial z_k=p_k-y_k$.

**Transferencia (ajuste fino).** (Figura 21) El modelo $f=g_{\boldsymbol{\theta}_{\text{head}}}\circ\phi_{\boldsymbol{\theta}_{\text{bb}}}$ reemplaza la cabeza de una base preentrenada en ImageNet-1K. La búsqueda elige entre ResNet18 (He et al., 2016), MobileNetV3-Small (Howard et al., 2019) y EfficientNet-B0 (Tan y Le, 2019) y descongela los últimos $k\in\{1,2,\text{todos}\}$ bloques; los parámetros descongelados se actualizan con AdamW (sección 2.4) con tasas diferenciales $\eta_{\text{bb}}\ll\eta_{\text{head}}$ para evitar el olvido catastrófico, y el resto no recibe gradiente. La pérdida es la entropía cruzada con suavizado de etiquetas (sección 2.5), cuyo mínimo con $\varepsilon=0{,}10$ y $C=5$ es $-(0{,}92\ln0{,}92+4\cdot0{,}02\ln0{,}02)=0{,}390$; por eso la pérdida de entrenamiento se estabiliza cerca de 0,41 y no de 0. El aumento de datos es una composición estocástica $\mathcal{T}=T_{\text{norm}}\circ T_{\text{color}}\circ T_{\text{rot}}\circ T_{\text{crop}}$: recorte con reescalado a $224\times224$, rotación afín

$$\begin{bmatrix}u'\\v'\end{bmatrix}=\begin{bmatrix}\cos\alpha&-\sin\alpha\\\sin\alpha&\cos\alpha\end{bmatrix}\begin{bmatrix}u-u_0\\v-v_0\end{bmatrix}+\begin{bmatrix}u_0\\v_0\end{bmatrix},\quad\alpha\sim\mathcal{U}(-\alpha_{\max},\alpha_{\max}),$$

brillo y contraste $\mathbf{I}'=\mathrm{clip}(b\cdot\mathbf{I},0,1)$ y $\mathrm{clip}\big(c(\mathbf{I}-\bar{\mathbf{I}})+\bar{\mathbf{I}},0,1\big)$, y normalización con la media y desviación de ImageNet. En validación y prueba solo se redimensiona y normaliza. El modelo final usa el régimen de aumento *light* (rotación de hasta 8°); el volteo horizontal solo se usa en el régimen *strong* (probabilidad 0,3), porque en cabina la posición del volante es asimétrica.

**Métricas.** Con la matriz de confusión $M$, $\mathrm{TP}_c=M_{cc}$, $\mathrm{FP}_c=\sum_{i\ne c}M_{ic}$, $\mathrm{FN}_c=\sum_{j\ne c}M_{cj}$; precisión, sensibilidad, $F_{1,c}=2\mathrm{Prec}_c\mathrm{Sens}_c/(\mathrm{Prec}_c+\mathrm{Sens}_c)$, $F_{1,\text{macro}}=\frac1C\sum_cF_{1,c}$ y exactitud $\sum_cM_{cc}/\sum_{ij}M_{ij}$.

**Interpretabilidad (Grad-CAM).** Sea $A^k$ el $k$-ésimo mapa de activación de la última capa convolucional y $y^c$ el *logit* de la clase $c$ (Selvaraju et al., 2017):

$$\alpha_k^c=\frac{1}{uv}\sum_{i,j}\frac{\partial y^c}{\partial A^k_{ij}},\qquad L^c_{\text{Grad-CAM}}=\mathrm{ReLU}\Big(\sum_k\alpha^c_kA^k\Big),$$

que se interpola bilinealmente a $224\times224$ y se normaliza a $[0,1]$.

![Arquitectura de la CNN desde cero](../modulo2_conduccion/figuras/arquitectura_cnn_detallada.png)

**Figura 20.** Arquitectura de la CNN desde cero con dimensiones, funciones de activación y 238 109 parámetros entrenables. Fuente: elaboración propia con `modulo2_conduccion/figuras/arquitectura_cnn_detallada.png`.

![Arquitectura del modelo de transferencia](../modulo2_conduccion/figuras/arquitectura_transfer.png)

**Figura 21.** Arquitectura del modelo de transferencia (ResNet18 con cabeza `Dropout → Linear(512, 5)`; 10 559 749 parámetros entrenables de 11 242 821 totales). Fuente: elaboración propia con `modulo2_conduccion/figuras/arquitectura_transfer.png`.

**Presupuesto de búsqueda (regla de comparación justa).** Optuna con TPE (Akiba et al., 2019; Bergstra et al., 2011), semilla 0, el mismo presupuesto para ambas familias: 8 ensayos de 8 épocas cada uno, optimizando el $F_1$ macro de validación; la prueba no intervino. La configuración final de cada familia se entrenó con 30 semillas (0 a 29), hasta 15 épocas, AdamW, decaimiento coseno, precisión mixta y parada temprana con paciencia 4. Se usó una NVIDIA GeForce RTX 4050 Laptop GPU (6 GB). Tabla 20 resume el presupuesto.

**Tabla 20.** Presupuesto de búsqueda y complejidad (Módulo 2). Fuente: elaboración propia con datos de `modulo2_conduccion/resultados/busqueda_*.csv`, `semillas_*.csv`, `referencia_logreg.csv` y `config/mejor_*.yaml`.

| Familia | Ensayos | Tiempo de búsqueda | Mejor configuración (validación) | $F_1$ de validación en la búsqueda | Parámetros entrenables | Tiempo de 30 semillas |
|---|---|---|---|---|---|---|
| Regresión logística (referencia) | 7 valores de $C_{\text{reg}}$ | 20,4 s | $C_{\text{reg}}=0{,}1$ | 0,773 | 2 565 | n. a. (determinista) |
| CNN desde cero | 8 | 472,4 s | 4 bloques (24 a 192 canales); dropout 0,28; $\eta=1{,}98\times10^{-3}$; lote 64; aumento medio; $\varepsilon=0$ | 0,600 | 238 109 | 2 932 s (48,9 min) |
| Transferencia | 8 | 655,2 s | ResNet18, 2 bloques descongelados; dropout 0,22; $\eta_{\text{head}}=2{,}76\times10^{-4}$, $\eta_{\text{bb}}=4{,}73\times10^{-5}$; lote 64; aumento ligero; $\varepsilon=0{,}10$ | 0,904 | 10 559 749 (11 242 821 totales) | 2 112 s (35,2 min) |

En la búsqueda del modelo de transferencia, el ensayo con MobileNetV3-Small completamente descongelado alcanzó $F_1$ de validación de 0,9029, prácticamente empatado con ResNet18 (0,9039), con apenas 1,00 millón de parámetros frente a 10,56 millones: es una alternativa competitiva para hardware embebido.

### 4.3 Resultados en prueba

Tabla 21 y Tabla 22 presentan el desempeño en el conjunto de prueba (N = 1 092); Figura 22 muestra la variabilidad entre semillas. Las curvas de aprendizaje están en Figura 23 y Figura 24 y la búsqueda de hiperparámetros en Figura 25 y Figura 26.

**Tabla 21.** Desempeño global en prueba (N = 1 092). Redes: media ± desviación estándar de 30 semillas y rango [mín; máx]. Fuente: elaboración propia con datos de `modulo2_conduccion/resultados/comparacion_prueba.csv`, `referencia_logreg.csv` y `semillas_*.csv`.

| Modelo | Parámetros entrenables | $F_1$ macro | Exactitud | Mejor semilla ($F_1$ / exactitud) |
|---|---|---|---|---|
| Regresión logística (referencia) | 2 565 | 0,838 (IC 95 % bootstrap: 0,816 a 0,860) | 0,842 | n. a. |
| CNN desde cero | 238 109 | 0,751 ± 0,137 [0,328; 0,837] (mediana 0,803) | 0,771 ± 0,114 [0,434; 0,843] | Semilla 21 (0,837 / 0,842) |
| Transferencia (ResNet18) | 10 559 749 | **0,944 ± 0,010** [0,912; 0,955] | **0,946 ± 0,009** [0,916; 0,956] | Semilla 8 (0,955 / 0,956) |

**Tabla 22.** Métricas por clase en prueba (media ± desviación estándar de 30 semillas). Fuente: elaboración propia con datos de `modulo2_conduccion/resultados/metricas_por_clase_prueba.csv`.

| Clase (n en prueba) | CNN: precisión | CNN: sensibilidad | CNN: $F_1$ | Transferencia: precisión | Transferencia: sensibilidad | Transferencia: $F_1$ |
|---|---|---|---|---|---|---|
| Safe Driving (310) | 0,797 ± 0,116 | 0,883 ± 0,028 | 0,833 ± 0,078 | **0,941 ± 0,022** | **0,963 ± 0,016** | **0,952 ± 0,011** |
| Turning (202) | 0,896 ± 0,079 | 0,833 ± 0,113 | 0,858 ± 0,095 | **0,943 ± 0,019** | **0,952 ± 0,012** | **0,947 ± 0,010** |
| Texting on Phone (193) | 0,838 ± 0,222 | 0,775 ± 0,238 | 0,797 ± 0,242 | **0,970 ± 0,013** | **0,951 ± 0,005** | **0,961 ± 0,007** |
| Talking on the Phone (204) | 0,802 ± 0,144 | 0,801 ± 0,228 | 0,789 ± 0,198 | **0,982 ± 0,008** | **0,966 ± 0,008** | **0,974 ± 0,005** |
| Other (183) | 0,489 ± 0,084 | 0,471 ± 0,119 | 0,476 ± 0,103 | **0,895 ± 0,037** | **0,882 ± 0,039** | **0,888 ± 0,027** |

Para la regresión logística de referencia, las métricas por clase en prueba (`modulo2_conduccion/resultados/metricas_por_clase_logreg.csv`) son, como precisión / sensibilidad / F1: conducción segura 0,866 / 0,858 / 0,862; giro 0,888 / 0,901 / 0,894; escribir en el teléfono 0,800 / 0,829 / 0,814; hablar por teléfono 0,911 / 0,853 / 0,881; otros comportamientos 0,725 / 0,749 / 0,737. Para la referencia, la clase «otros» es la más difícil.

![Comparación entre modelos con 30 semillas](../modulo2_conduccion/figuras/comparacion_semillas_3modelos.png)

**Figura 22.** Diagramas de caja del $F_1$ macro y la exactitud en prueba de las 30 semillas de cada red, con la regresión logística como línea de referencia y su intervalo bootstrap. Fuente: elaboración propia con datos de `modulo2_conduccion/resultados/semillas_cnn.csv`, `semillas_transfer.csv` y `referencia_logreg.csv`.

![Curvas de aprendizaje de la CNN](../modulo2_conduccion/figuras/curvas_aprendizaje_cnn.png)

**Figura 23.** Curvas de aprendizaje de la CNN desde cero (pérdida, exactitud y $F_1$ macro) con la época de parada temprana. Fuente: elaboración propia con datos de `modulo2_conduccion/modelos/historial_cnn_semilla0.json`.

![Curvas de aprendizaje del modelo de transferencia](../modulo2_conduccion/figuras/curvas_aprendizaje_transfer.png)

**Figura 24.** Curvas de aprendizaje del modelo de transferencia con la época de parada temprana. Fuente: elaboración propia con datos de `modulo2_conduccion/modelos/historial_transfer_semilla0.json`.

![Búsqueda de hiperparámetros de la CNN](../modulo2_conduccion/figuras/busqueda_cnn.png)

**Figura 25.** $F_1$ macro de validación de los 8 ensayos de Optuna de la CNN desde cero. Fuente: elaboración propia con datos de `modulo2_conduccion/resultados/busqueda_cnn.csv`.

![Búsqueda de hiperparámetros del modelo de transferencia](../modulo2_conduccion/figuras/busqueda_transfer.png)

**Figura 26.** $F_1$ macro de validación de los 8 ensayos de Optuna del modelo de transferencia. Fuente: elaboración propia con datos de `modulo2_conduccion/resultados/busqueda_transfer.csv`.

**Lectura de resultados.**

1. **La CNN desde cero no superó a la regresión logística.** Ninguna de sus 30 semillas supera el $F_1$ de la referencia (la mejor, 0,837, queda al nivel de 0,838) con 93 veces más parámetros. Su media es 8,7 puntos inferior y su variabilidad es enorme: 3 semillas colapsaron ($F_1<0{,}5$: semillas 15, 4 y 10) y una cuarta cayó a 0,540 (semilla 9), mientras que 17 de 30 superaron 0,80.
2. **Los colapsos coinciden con paradas tempranas prematuras** (Figura 23). Las semillas 4 y 10 pararon en la época 6 con su mejor época en la 2, y la 15 paró en la 8 con su mejor época en la 4. Con paciencia 4 y una validación muy ruidosa al comienzo, la parada temprana corta corridas que aún no han despegado. Además, 14 de las 30 corridas lograron su mejor época en la última (la 15): el techo de épocas también limita.
3. **La búsqueda fue poco informativa para la CNN** (Figura 25): el $F_1$ de validación a 8 épocas estuvo entre 0,33 y 0,60, mientras que el modelo final llegó a 0,71 de media. Estas conclusiones valen para este presupuesto (8 configuraciones; 8 y 15 épocas) y no para las CNN en general.
4. **El modelo de transferencia sí aportó** (Figura 24 y Figura 26): +10,6 puntos de $F_1$ macro sobre la referencia, las 30 semillas quedan por encima de ella, y su desviación es 14 veces menor que la de la CNN (0,010 frente a 0,137). Ya alcanza cerca de 85 % de exactitud de validación en la época 1 y 90 % en la época 3. Incluso su peor semilla ($F_1$ = 0,912) supera a la mejor de la CNN (0,837).
5. **Asimetría de la comparación.** La referencia usa características preentrenadas en ImageNet y la CNN no, así que la comparación mide el valor del preentrenamiento tanto como el de la arquitectura.
6. **Sesgo al elegir la "mejor semilla".** El código elige la mejor semilla por el $F_1$ de **prueba**, lo que infla la métrica reportada: por validación, la mejor semilla de la CNN sería la 3 ($F_1$ de prueba 0,812, frente a 0,837 de la semilla 21) y la del transfer sería la 24 (0,945, frente a 0,955 de la semilla 8). Conviene reportar solo la media y la desviación; la matriz de confusión, el Grad-CAM y la política de alertas dependen de esa elección.
7. **Alcance.** Todos estos números se obtuvieron con particiones que no separan conductores: pueden sobrestimar el desempeño ante conductores nuevos.

**Matriz de confusión.** Tabla 23 y Figura 27 muestran la matriz de la mejor semilla de transferencia (semilla 8; 1 044 aciertos y 48 errores). De los 48 errores, 9 (18,8 %) son confusiones entre `Safe Driving` y `Turning` (sin impacto en la alerta binaria), 11 (22,9 %) son confusiones entre clases de distracción (la alerta igualmente se dispara), 12 (25,0 %) son falsas alarmas y 16 (33,3 %) son distracciones no detectadas, de las cuales 12 (75 %) corresponden a `Other`.

**Tabla 23.** Matriz de confusión en prueba de la mejor semilla de transferencia (semilla 8). Filas: clase real; columnas: clase predicha. Fuente: elaboración propia con datos de `modulo2_conduccion/resultados/matriz_confusion_transfer.csv`.

| Real \ Predicha | Safe Driving | Turning | Texting on Phone | Talking on the Phone | Other | Total real | Sensibilidad |
|---|---|---|---|---|---|---|---|
| **Safe Driving** | **296** | 6 | 2 | 1 | 5 | 310 | 95,5 % |
| **Turning** | 3 | **195** | 1 | 0 | 3 | 202 | 96,5 % |
| **Texting on Phone** | 1 | 2 | **184** | 0 | 6 | 193 | 95,3 % |
| **Talking on the Phone** | 1 | 0 | 1 | **200** | 2 | 204 | 98,0 % |
| **Other** | 7 | 5 | 0 | 2 | **169** | 183 | 92,3 % |

![Matriz de confusión en prueba](../modulo2_conduccion/figuras/matriz_confusion_prueba.png)

**Figura 27.** Matriz de confusión en prueba de la mejor semilla del modelo de transferencia. Fuente: elaboración propia con datos de `modulo2_conduccion/resultados/matriz_confusion_transfer.csv`.

**Diez aciertos y diez errores.** Seleccionamos dos aciertos y dos errores de mayor confianza por clase en la prueba de la semilla 8 (Figura 28, Figura 29, Tabla 24 y Tabla 25; archivos y confianzas en `ejemplos_aciertos_10.csv` y `ejemplos_errores_10.csv`).

![Diez aciertos](../modulo2_conduccion/figuras/ejemplos_aciertos_10.png)

**Figura 28.** Diez imágenes bien clasificadas de la prueba (dos por clase, semilla 8 del modelo de transferencia). Fuente: elaboración propia con imágenes del conjunto de datos (`modulo2_conduccion/figuras/ejemplos_aciertos_10.png`).

![Diez errores](../modulo2_conduccion/figuras/ejemplos_errores_10.png)

**Figura 29.** Diez imágenes mal clasificadas de la prueba (dos por clase, de mayor confianza). Fuente: elaboración propia con imágenes del conjunto de datos (`modulo2_conduccion/figuras/ejemplos_errores_10.png`).

**Tabla 24.** Diez aciertos y la evidencia visual de Grad-CAM. Fuente: elaboración propia con datos de `modulo2_conduccion/resultados/ejemplos_aciertos_10.csv` y `modulo2_conduccion/figuras/gradcam_aciertos.png`.

| # | Archivo (resolución) | Clase (confianza) | Evidencia visual y lectura de Grad-CAM |
|---|---|---|---|
| 1 | `img_75384.jpg` (640×480) | Safe Driving (0,96) | Perfil izquierdo, postura erguida, ambas manos en el volante; Grad-CAM ilumina brazos, volante y pecho. |
| 2 | `img_46689.jpg` (640×480) | Safe Driving (0,96) | Ambas manos firmes en el volante y cabeza hacia la vía; activa antebrazos y parte superior del volante. |
| 3 | `2019-04-2416-03-03.png` (683×384) | Turning (0,97) | Cámara frontal; cabeza girada y mano cruzando el volante; se concentra en el rostro girado y el cuello. |
| 4 | `img_69688.jpg` (640×480) | Turning (0,96) | Torso y cabeza rotados hacia atrás; ilumina el rostro vuelto y el hombro rotado. |
| 5 | `img_17320.jpg` (640×480) | Texting on Phone (0,96) | Celular en la mano derecha, mirada a la pantalla; señala la mano que sostiene el teléfono. |
| 6 | `img_45976.jpg` (640×480) | Texting on Phone (0,96) | Cuadro similar del mismo conductor; localiza el dispositivo y la mano derecha. |
| 7 | `img_30234.jpg` (640×480) | Talking on the Phone (0,98) | Teléfono en la oreja derecha; foco compacto sobre antebrazo, mano y oreja. |
| 8 | `img_21755.jpg` (640×480) | Talking on the Phone (0,98) | Segunda toma del mismo clúster (ambos en prueba); activación consistente en mano-oreja. |
| 9 | `img_17827.jpg` (640×480) | Other (0,98) | Mano derecha hacia la frente mientras conduce con la izquierda; resalta el brazo elevado. |
| 10 | `img_23655.jpg` (640×480) | Other (0,98) | Mano levantada hacia la boca; enfoca la mano junto al rostro. |

**Tabla 25.** Diez errores de alta confianza, su impacto en la alerta y el diagnóstico. Fuente: elaboración propia con datos de `modulo2_conduccion/resultados/ejemplos_errores_10.csv` y `modulo2_conduccion/figuras/gradcam_errores.png`.

| # | Archivo (resolución) | Real → predicha (confianza) | Impacto en la alerta | Diagnóstico |
|---|---|---|---|---|
| 1 | `IMG_20241028_142503412_HDR_AE.jpg` (3072×4096) | Safe Driving → Turning (0,70) | Ninguno | Cabina de bus con volante casi horizontal y cámara lateral oblicua; Grad-CAM atiende al volante y al perfil de la cabina. |
| 2 | `IMG_20240930_144113851_HDR_AE.jpg` (3072×4096) | Safe Driving → Turning (0,68) | Ninguno | Conductor de bus con ligera inclinación de cabeza; activación dispersa en pecho y ventana. |
| 3 | `IMG_20240930_141202267_HDR.jpg` (4096×3072) | Turning → Other (0,80) | Falsa alarma | Una mano en el volante y mirada al costado; en un fotograma aislado la pose es ambigua. |
| 4 | `IMG_20240930_132530096_HDR_AE.jpg` (2460×3280) | Turning → Safe Driving (0,79) | Ninguno | Volante a la derecha y perspectiva frontal-lateral; la cabeza gira ligeramente. |
| 5 | `IMG_20240930_140733217_HDR.jpg` (4096×3072) | Texting → Other (0,93) | Ninguno | Teléfono negro camuflado contra la ventana del bus; Grad-CAM ignora la mano con el celular. |
| 6 | `2019-04-2417-31-36.png` (683×384) | Texting → Turning (0,90) | No detectada | El celular queda recortado en el borde inferior de la imagen. |
| 7 | `img_41743.jpg` (640×480) | Talking → Texting (0,80) | Ninguno | Único error del subconjunto 640×480; mano frente al pecho y cabeza agachada. |
| 8 | `2019-04-2416-38-34.png` (683×384) | Talking → Other (0,68) | Ninguno | El brazo izquierdo con reloj cruza el primer plano y acapara la activación. |
| 9 | `2019-04-2417-26-43.png` (683×384) | Other → Turning (0,91) | No detectada | Mano a la boca/nariz con la otra en el volante; se confunde con un giro. |
| 10 | `IMG_20240930_140725155_HDR.jpg` (4096×3072) | Other → Safe Driving (0,88) | No detectada | Cabina de bus sin objeto visible; en un fotograma la señal es casi indistinguible de conducción segura. |

**Hallazgo central del análisis de errores.** El patrón dominante es un **desplazamiento de dominio por tipo de cámara y vehículo**: aunque el 91,1 % del conjunto es la cámara lateral de automóvil (640×480), 9 de los 10 errores de mayor confianza provienen de las dos fuentes minoritarias: 6 de las fotografías de alta resolución en cabinas de bus y automóvil (cerca de 6 % de los datos) y 3 de la cámara frontal (2,5 %). El único error del subconjunto mayoritario es una confusión menor entre dos clases de teléfono.

### 4.4 Interpretabilidad

Figura 30 y Figura 31 superponen los mapas Grad-CAM de la última capa convolucional (`layer4[-1]` de ResNet18) sobre los diez aciertos y los diez errores.

![Grad-CAM sobre aciertos](../modulo2_conduccion/figuras/gradcam_aciertos.png)

**Figura 30.** Mapas Grad-CAM sobre los diez aciertos de la Figura 28. Fuente: elaboración propia con `modulo2_conduccion/figuras/gradcam_aciertos.png`.

![Grad-CAM sobre errores](../modulo2_conduccion/figuras/gradcam_errores.png)

**Figura 31.** Mapas Grad-CAM sobre los diez errores de la Figura 29. Fuente: elaboración propia con `modulo2_conduccion/figuras/gradcam_errores.png`.

- **Señales causales aprendidas (aciertos).** En `Texting` y `Talking`, el calor se concentra sobre el teléfono, la mano que lo sujeta y la zona de la oreja o la pantalla, sin depender del fondo exterior de la ventanilla. En `Turning`, sobre la cabeza, el cuello y el brazo cruzando el volante. En `Other`, sobre gestos de mano hacia el rostro. Esto indica que, en el subconjunto principal, el modelo no explota artefactos triviales de iluminación o identidad del vehículo. Es evidencia cualitativa de 10 imágenes y no una prueba de que no existan atajos.
- **Mecanismos de fallo (errores).** (1) Recorte y oclusión en cámara frontal (errores 6 y 8): el dispositivo queda en el borde o tapado por el brazo. (2) Bajo contraste del objeto en cabina de bus (error 5). (3) Geometría distinta del puesto de conducción en bus (errores 1, 2, 3 y 10): el volante grande casi horizontal y el asiento elevado no coinciden con los sedanes que dominan el entrenamiento.

### 4.5 Preguntas de negocio

#### Pregunta 1: política de alertas

**Agrupación.** Definimos las clases con alerta $\mathcal{A}=\{\text{Texting},\text{Talking},\text{Other}\}$ y sin alerta $\mathcal{A}^c=\{\text{Safe Driving},\text{Turning}\}$. Girar el volante y mirar a los espejos es conducción normal: alertar en cada giro produciría fatiga de alarmas y llevaría a desactivar el sistema. Las dos primeras clases implican distracción visual, manual y cognitiva por el teléfono; `Other` agrupa conductas de riesgo (comer o beber, manipular objetos, soltar el volante, somnolencia). Se emite alerta si

$$P(\text{alerta}\mid\mathbf{x})=\sum_{c\in\mathcal{A}}P(y=c\mid\mathbf{x})\ge\theta,$$

y las tasas por cada 1 000 imágenes son $\mathrm{FA}_{1000}(\theta)=1000\,\mathrm{FP}(\theta)/N$ y $\mathrm{ND}_{1000}(\theta)=1000\,\mathrm{FN}(\theta)/N$. El umbral óptimo dado el costo relativo $r=c_{\mathrm{FN}}/c_{\mathrm{FP}}$ es $\theta^\ast(r)=\arg\min_\theta[\mathrm{FA}_{1000}(\theta)+r\,\mathrm{ND}_{1000}(\theta)]$.

**Resultados.** En prueba hay 580 imágenes con alerta y 512 sin alerta. Tabla 26 y Figura 32 muestran el barrido de 12 umbrales promediado sobre las 30 semillas del modelo de transferencia, y Tabla 27 el umbral óptimo por razón de costos.

**Tabla 26.** Falsas alarmas y distracciones no detectadas por 1 000 imágenes según el umbral (media ± desviación estándar de 30 semillas) y costo esperado para distintas razones $r$. Fuente: elaboración propia con datos de `modulo2_conduccion/resultados/politica_alertas_umbrales.csv`.

| Umbral $\theta$ | Falsas alarmas / 1 000 | No detectadas / 1 000 | Sensibilidad | Especificidad | Costo ($r=1$) | Costo ($r=3$) | Costo ($r=5$) | Costo ($r=10$) |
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

![Falsas alarmas y distracciones no detectadas según el umbral](../modulo2_conduccion/figuras/politica_alertas_umbrales.png)

**Figura 32.** Falsas alarmas y distracciones no detectadas por 1 000 imágenes según el umbral de alerta, y curvas de costo esperado. Fuente: elaboración propia con datos de `modulo2_conduccion/resultados/politica_alertas_umbrales.csv`.

**Tabla 27.** Umbral óptimo $\theta^\ast$ según la razón de costos $r$. Fuente: elaboración propia con datos de `modulo2_conduccion/resultados/politica_alertas_optimos.csv`.

| Razón $r=c_{\mathrm{FN}}/c_{\mathrm{FP}}$ | Umbral óptimo | Falsas alarmas / 1 000 | No detectadas / 1 000 | Sensibilidad | Costo mínimo / 1 000 |
|---|---|---|---|---|---|
| 1 (simétrico) | 0,45 | 16,1 | 16,0 | 97,0 % | 32,1 |
| 2 | 0,40 | 19,9 | 13,2 | 97,5 % | 46,4 |
| 3 | 0,35 | 24,5 | 11,0 | 97,9 % | 57,4 |
| **5 (recomendado)** | **0,30** | **30,4** | **9,3** | **98,3 %** | **76,8** |
| 8 | 0,20 | 53,1 | 6,4 | 98,8 % | 104,4 |
| 10 | 0,20 | 53,1 | 6,4 | 98,8 % | 117,2 |

**Recomendación.** En transporte intermunicipal, omitir una distracción real (riesgo de siniestro con decenas de pasajeros, responsabilidad civil, daño reputacional) cuesta más que una falsa alarma sonora. Elegimos $\theta=0{,}30$ (óptimo para $r=5$): sensibilidad de 98,3 %, 9,3 distracciones no detectadas y 30,4 falsas alarmas por cada 1 000 imágenes. El valor $r=5$ es un supuesto del equipo, no una cifra medida. Evaluado fotograma a fotograma, ese umbral emitiría unas 30 falsas alertas cada 1 000 cuadros (casi dos por minuto a un cuadro por segundo), por lo que en producción debe combinarse con una ventana de persistencia (por ejemplo, alertar si se supera $\theta$ en 3 de 5 fotogramas consecutivos). Si los falsos positivos fueran transitorios e independientes, la tasa efectiva caería por debajo de 1 por cada 1 000 segundos; esa estimación depende de un supuesto de independencia que no verificamos.

#### Pregunta 2: generalización a una flota colombiana

No estimamos una cifra, porque ningún dato del equipo lo permite; formulamos hipótesis comprobables.

1. **Conductores y escenas ya vistos.** Si la mayor parte de los datos proviene de pocos conductores, el desempeño con conductores nuevos podría ser menor que el medido. Es la hipótesis más importante.
2. **Geometría de la cabina.** Las fotos de Bangladesh (volante a la derecha, 6 % a 9 % de los datos) quedan invertidas respecto a Colombia (volante a la izquierda). Se puede probar volteando las imágenes de prueba y comparando el $F_1$.
3. **Iluminación.** El conjunto casi no tiene imágenes oscuras y las rutas colombianas incluyen trayectos nocturnos, túneles y montaña; se espera peor desempeño de noche y con contraluz.
4. **Cámara y encuadre.** Una cámara instalada tendrá posición, ángulo y distancia fijos, distintos de los del conjunto (en parte teléfono de mano, a veces vertical).
5. **Prevalencia.** La proporción de conductas de riesgo en Colombia puede diferir; la precisión de la alerta cambia aunque no cambie la sensibilidad, y el umbral debe recalibrarse.
6. **Clase `Other`.** Es la menos transferible: pueden faltar subconductas o aparecer otras (por ejemplo, tomar un tinto o hablar con el ayudante).

**Cómo validarlo antes de implementar.** (1) Reunir un conjunto local etiquetado, con consentimiento informado y cumpliendo la normativa colombiana de protección de datos personales (sección 7), que cubra rutas, horarios, tipos de bus y conductores distintos; con unos 200 ejemplos por clase, el intervalo del 95 % de una exactitud cercana a 0,9 mide ±4 puntos. (2) Particionar por conductor y por vehículo, no por imagen. (3) Evaluar por estrato (día y noche, tipo de vehículo, cámara) y reportar falsas alarmas y no detectadas por cada 1 000 imágenes. (4) Probar el volteo horizontal y recalibrar el umbral con la prevalencia local. (5) Operar en modo sombra durante semanas, comparando con revisión humana, antes de activar alertas. (6) Monitorear la distribución de probabilidades y las tasas de alerta para detectar deriva.

#### Pregunta 3: medidas preventivas

1. **Protocolo de tolerancia cero y bloqueo del celular en cabina.** Ataca `Texting` y `Talking`, las distracciones mejor detectadas ($F_1$ = 0,961 y 0,974): en la mejor semilla solo 4 de 397 casos con teléfono pasaron sin alerta. Las alertas confirmadas permiten auditoría de seguridad vial, retroalimentación individual e incentivos, junto con soportes bloqueados para el teléfono y radio manos libres.
2. **Estandarizar la cámara de cabina y ajustar el modelo con datos propios.** El 60 % de los peores errores ocurrió en cabinas de bus y el 30 % en encuadres frontales con el celular recortado. Antes de desplegar, fijar una posición lateral-superior que abarque rostro, volante y regazo, y reunir entre 1 500 y 3 000 fotogramas anotados en buses propios para un ajuste fino local. Esta cifra de fotogramas es una estimación del equipo.
3. **Subdividir `Other` e integrar sensores de fatiga y telemetría.** `Other` concentra 12 de las 16 distracciones no detectadas. Complementar con indicadores de somnolencia (parpadeo, cámara infrarroja nocturna) y telemetría del vehículo (frenadas bruscas, desvío de carril).
4. **Política de alertas escalonada.** Aviso visual si la distracción persiste 2 a 3 segundos con $\theta=0{,}30$; alerta sonora y registro en el centro de control si supera 5 segundos o si es `Texting`/`Talking` (precisión de 97 % a 98 %); y suprimir alertas durante giros legítimos con la señal de direccionales o el ángulo de dirección.

### 4.6 Discusión: qué aportó la red frente a la referencia

- **Métricas.** La regresión logística (0,838) supera en media a la CNN desde cero (0,751) y queda 10,6 puntos por debajo del modelo de transferencia (0,944).
- **Variabilidad entre semillas.** La CNN es inestable (desviación 0,137; 3 colapsos y una cuarta semilla en 0,540) y la transferencia es estable (0,010).
- **Costo de cómputo.** La referencia entrena en segundos sobre características extraídas una sola vez (1 078 s, casi todo por leer fotos de hasta 12 megapíxeles). La CNN tarda 97 s por corrida en promedio y la transferencia 70 s, pese a tener 44 veces más parámetros entrenables.
- **Interpretabilidad.** La regresión logística es lineal sobre descriptores fijos pero no ofrece mapas espaciales; la transferencia admite Grad-CAM.
- **Negocio.** Para una alerta en cabina, la transferencia justifica su complejidad por desempeño y estabilidad. La CNN pequeña no la justifica con este presupuesto de entrenamiento: un modelo lineal sobre características preentrenadas es mejor y casi gratuito de entrenar.

**Aprendizajes.**

1. Un modelo lineal sobre características preentrenadas es una referencia fuerte y debe incluirse siempre.
2. Una partición por clústeres de *hash* no demuestra por sí sola la ausencia de fuga: hace falta una verificación independiente y calibrada, y agrupar por conductor cuando se pueda.
3. La similitud coseno sobre características positivas (tras ReLU) no discrimina si no se centra.
4. La parada temprana con paciencia corta y validación ruidosa puede arruinar corridas; hay que inspeccionar las semillas una a una.
5. La mejor semilla se elige con validación, nunca con prueba.
6. La documentación de un conjunto de datos puede contradecirse con sus propios archivos (resolución, fechas, aumento, procedencia).

### 4.7 Limitaciones

1. **Procedencia y conductores:** la mayor parte de los datos parece provenir de un conjunto de 26 conductores y la partición no separa conductores.
2. **Verificación de fuga acotada:** solo volteo horizontal y *embeddings* de una red preentrenada; sensibilidad calculada solo con la referencia.
3. **Fotogramas aislados:** sin contexto temporal, varias poses de `Turning` y `Other` son ambiguas.
4. **Presupuesto de búsqueda reducido:** 8 configuraciones de 8 épocas por familia; la CNN no converge dentro de 15 épocas en 14 de 30 corridas.
5. **Diferencia geográfica y de flota:** el conjunto proviene de Bangladés y de grabaciones controladas en automóviles particulares, no de buses intermunicipales colombianos.
6. **Iluminación nocturna:** la mayoría de las imágenes son diurnas.
7. **Heterogeneidad de `Other`:** impide distinguir una acción breve de bajo riesgo (acomodar el espejo) de una crítica (quedarse dormido).
8. **Documentación inconsistente** del conjunto (resolución, fechas, aumento y matriz de confusión de los autores).

---

## 5. Módulo 3: recomendación de destinos turísticos

### 5.1 Datos y caso de uso

**Fuente.** Usamos el *Travel Recommendation Dataset* (*India Travel Recommender System Dataset*), publicado en Kaggle por Aman Mehra (Mehra, s. f.). Son cuatro archivos CSV (`modulo3/data/`): usuarios, destinos, *reviews* e historial de visitas. Tabla 28 resume su contenido.

**Tabla 28.** Descripción de los datos del Módulo 3. Fuente: elaboración propia con datos de `modulo3/results/metrics/dataset_diagnosis.json` y de los CSV de `modulo3/data/`.

| Elemento | Valor |
|---|---|
| Usuarios | 999 (variables: ID, nombre, correo, preferencias, género, número de adultos, número de niños) |
| Destinos | 1 000 (variables: ID, nombre, estado, tipo, popularidad, mejor época para visitar) |
| Interacciones | 1 998 pares únicos usuario-destino: 999 *reviews* (calificación y texto) y 999 registros de historial (calificación y fecha de visita, del 1 de enero al 20 de marzo de 2024); no se solapan |
| Escala de calificación | Entera, de 1 a 5; media 2,96; 39,1 % de las interacciones (781) con calificación ≥ 4 |
| Densidad de la matriz usuario–destino | $1\,998/(999\times1\,000)=0{,}002$ (0,2 %); *sparsity* 0,998 |
| Interacciones por usuario | Mínimo 1, mediana 2, media 2,33, máximo 7; 532 usuarios (53,3 %) tienen 2 o menos |
| Interacciones por destino | Mínimo 1, mediana 2, media 2,31, máximo 7; 541 destinos tienen 2 o menos; los 10 destinos más frecuentes concentran 3,2 % de las interacciones |
| Calidad | Sin valores faltantes, sin filas duplicadas y sin referencias inválidas de usuario o destino |

**¿Reales o sintéticos?** Los archivos locales no declaran su carácter y no encontramos una declaración en la documentación del repositorio. [PENDIENTE: confirmar en la ficha de Kaggle si el conjunto se describe como real o sintético y citar lo que diga.] No afirmamos una clasificación que los datos no respaldan, pero sí documentamos regularidades verificables que importan para las conclusiones: las 999 calificaciones de cada fuente se reparten casi uniformemente entre 1 y 5 (216 y 201 de las *reviews* con 4 y 5; 198 con 1); los 1 000 destinos tienen exactamente 200 de cada uno de cinco tipos, cinco estados y cinco épocas de visita, y solo cinco nombres distintos (por lo que un mismo nombre, como "Goa Beaches", corresponde a muchos identificadores); y los 999 usuarios solo tienen tres combinaciones de preferencias (*Beaches, Historical*; *Nature, Adventure*; *City, Historical*), con 333 usuarios cada una. Esta regularidad es compatible con datos generados por un procedimiento, aunque no lo demuestra. La consecuencia práctica es que, si la señal entre perfil y calificación fuera un artefacto de la generación, una red no tendría de dónde aprenderla; lo comprobamos abajo.

**Caso de uso.** Un cliente interesado en turismo, en una plataforma de viajes de la empresa (aplicación web o móvil), al explorar destinos o iniciar una reserva. Se muestran $K=10$ destinos (se experimenta con $K\in\{5,10,20\}$). Al momento de la inferencia se dispone de las preferencias del usuario, el tamaño del grupo, el historial anterior y las variables del destino (estado, tipo, época). Un usuario nuevo recibe popularidad o popularidad condicionada por perfil. Se excluyen los destinos ya vistos en entrenamiento y validación.

**Análisis descriptivo.** Figura 33 muestra las distribuciones de interacciones por usuario y por destino.

![Distribuciones de interacciones](../modulo3/results/figures/interaction_distributions.png)

**Figura 33.** Distribución de interacciones por usuario y por destino. Fuente: elaboración propia con datos de `modulo3/results/metrics/combined_interactions.csv`.

La distribución tiene una cola corta: ningún usuario ni destino supera 7 interacciones, lejos de la cola larga típica de datos reales de recomendación. Formulamos dos hipótesis sobre lo que explica las preferencias y las contrastamos con los datos (cálculos puntuales del equipo con `scipy`, no incluidos en los scripts del repositorio):

- **H1: los usuarios califican mejor los destinos cuyo tipo coincide con sus preferencias declaradas.** No se sostiene: la calificación media es 2,94 con coincidencia y 2,98 sin ella (prueba de Mann–Whitney, $p=0{,}51$); la fracción de calificaciones ≥ 4 es 38,2 % frente a 39,8 %. Solo el 42 % de las interacciones corresponde a un tipo preferido.
- **H2: los destinos de mayor popularidad registrada reciben más interacciones.** No se sostiene: la correlación de Spearman entre la variable `Popularity` y el número de interacciones es $-0{,}011$ ($p=0{,}72$).

Estas dos pruebas anticipan el resultado de la sección 5.4: la información de contenido no contiene señal útil sobre las calificaciones.

### 5.2 Metodología y fundamentación

**Partición.** Aleatoria por usuario (las fechas no cubren una serie común a todos los usuarios, así que no se afirma una partición temporal): 1 066 interacciones en entrenamiento, 326 en validación y 606 en prueba. Un usuario con una interacción la deja en entrenamiento; con dos, una va a entrenamiento y otra a prueba; con tres o más, se reservan entrenamiento, validación y prueba. Los pares de las tres particiones no se intersectan y ningún usuario queda con el entrenamiento vacío (`partition_verification.json`). Un positivo de evaluación es una interacción de prueba con calificación ≥ 4; hay 230 positivos de prueba, uno por cada uno de 230 usuarios. Los candidatos excluyen todo lo visto en entrenamiento y validación, y todos los modelos comparten índices, partición, candidatos y $K$.

**Modelos** (los de referencia usan solo el entrenamiento):

1. **Popularidad.** $p_i=0{,}7\,C_i+0{,}3\,\bar r_i$, con $C_i$ el número de interacciones de entrenamiento y $\bar r_i$ la calificación media del destino.
2. **Item-KNN** (Sarwar et al., 2001). Similitud coseno entre destinos, $\mathrm{sim}(i,j)=\dfrac{\mathbf{x}_i^{\top}\mathbf{x}_j}{\|\mathbf{x}_i\|\,\|\mathbf{x}_j\|}$, y predicción por media ponderada de los $k=30$ vecinos observados por el usuario, $\hat r_{u,i}=\dfrac{\sum_{j\in N_u(i)}|\mathrm{sim}(i,j)|\,r_{u,j}}{\sum_{j\in N_u(i)}|\mathrm{sim}(i,j)|}$.
3. **Factorización por SVD truncada** (Koren et al., 2009). Con la matriz $M$ centrada por usuario, $M\approx U_k\Sigma_kV_k^{\top}$ con $k=20$ factores y $\hat r_{u,i}=\mu_u+(U_k\Sigma_kV_k^{\top})_{u,i}$.
4. **Content-NCF**, una red de filtrado colaborativo neuronal (He et al., 2017) con contenido (Figura 34). Con *embeddings* $\mathbf{e}_u=E_u(u)$ y $\mathbf{e}_i=E_i(i)$ de dimensión 8 y características binarias $\mathbf{f}_u$ (preferencias, género, adultos, niños) y $\mathbf{f}_i$ (estado, tipo, época),

$$\mathbf{c}_u=\mathrm{ReLU}(\mathbf{W}_u\mathbf{f}_u+\mathbf{b}_u),\quad\mathbf{c}_i=\mathrm{ReLU}(\mathbf{W}_i\mathbf{f}_i+\mathbf{b}_i),\quad\mathbf{z}_{ui}=[\mathbf{e}_u;\mathbf{c}_u;\mathbf{e}_i;\mathbf{c}_i]\in\mathbb{R}^{32},$$

$$s_{ui}=\mathrm{MLP}(\mathbf{z}_{ui}),\qquad \mathrm{MLP}=\mathrm{Linear}(32,16)\to\mathrm{ReLU}\to\mathrm{Dropout}(0{,}2)\to\mathrm{Linear}(16,8)\to\mathrm{ReLU}\to\mathrm{Linear}(8,1).$$

**Pérdida a partir de un modelo probabilístico.** Se modela $p(y=1\mid u,i)=\sigma(s_{ui})=1/(1+e^{-s_{ui}})$, de modo que $y_{ui}\sim\mathrm{Bernoulli}\big(\sigma(s_{ui})\big)$ y $p(y_{ui}\mid u,i)=\sigma(s_{ui})^{y_{ui}}\,(1-\sigma(s_{ui}))^{1-y_{ui}}$. Maximizar la verosimilitud de ejemplos independientes equivale a minimizar la entropía cruzada binaria,

$$\mathcal{L}=-\frac{1}{N}\sum_{(u,i)}\Big[y_{ui}\log\sigma(s_{ui})+(1-y_{ui})\log\big(1-\sigma(s_{ui})\big)\Big],\qquad \frac{\partial\mathcal{L}_{ui}}{\partial s_{ui}}=\sigma(s_{ui})-y_{ui},$$

que `BCEWithLogitsLoss` calcula de forma estable sobre el *logit*. Las etiquetas son: positivo ($y=1$) para una interacción de entrenamiento con calificación ≥ 4; neutral o negativa ($y=0$) para una de entrenamiento con calificación menor; y 4 **negativos muestreados sin reemplazo por usuario** entre los destinos que no aparecen en entrenamiento, validación ni prueba (así, un positivo de prueba nunca se usa como negativo). El muestreo se hace una vez, no en cada época.

**Métricas.** Con $R_u$ el conjunto relevante del usuario y $\pi_u(K)$ su ranking de $K$ destinos:

$$\mathrm{Precision@}K=\frac{|R_u\cap\pi_u(K)|}{K},\qquad \mathrm{Recall@}K=\frac{|R_u\cap\pi_u(K)|}{|R_u|},$$

$$\mathrm{NDCG@}K=\frac{\mathrm{DCG@}K}{\mathrm{IDCG@}K},\quad \mathrm{DCG@}K=\sum_{j=1}^{K}\frac{\mathbb{1}[\pi_u(j)\in R_u]}{\log_2(j+1)},\quad \mathrm{IDCG@}K=\sum_{j=1}^{\min(|R_u|,K)}\frac{1}{\log_2(j+1)},$$

(Järvelin y Kekäläinen, 2002), promediadas sobre los usuarios con positivos de prueba (230). La **cobertura** del catálogo es $\mathrm{Coverage@}K=|\bigcup_u\pi_u(K)|/|I|$; la **participación de los 10 destinos más recomendados** (*top-10 share*) es la fracción de recomendaciones asignada a ellos, y el **coeficiente de Gini** mide la desigualdad entre las frecuencias de recomendación.

> **Corrección a la documentación del módulo.** El archivo `modulo3/docs/FUNDAMENTACION_MATEMATICA.md` escribe la entropía cruzada sin el signo "+" entre los dos términos y define el IDCG de forma incompleta. Las ecuaciones de este reporte son las correctas; el código (`evaluation.py`) implementa las ecuaciones correctas.

**Referencia aleatoria.** Con unos 1 000 candidatos y un positivo por usuario, un ranking al azar acierta con probabilidad $\approx K/|\text{candidatos}|\approx0{,}01$ para $K=10$: en 230 usuarios se esperan unos 2,3 aciertos y $\text{Precision@10}\approx0{,}001$ (cálculo nuestro, no del repositorio). Ese es el punto de comparación de todos los resultados siguientes.

![Arquitectura de Content-NCF](../modulo3/results/figures/neural_architecture.png)

**Figura 34.** Arquitectura de Content-NCF: 999 *embeddings* de usuario y 1 000 de destino (dimensión 8), proyecciones de contenido a dimensión 8, concatenación de 32, MLP de 16 y 8 neuronas con ReLU y dropout, y un *logit*. Fuente: elaboración propia con `modulo3/results/figures/neural_architecture.png` y `neural_model_info.json`.

**Parámetros entrenables.** La red final tiene 16 985: 15 992 de *embeddings* ($999\cdot8+1\,000\cdot8$), 673 del MLP ($32\cdot16+16+16\cdot8+8+8+1$) y 320 de las proyecciones de contenido (por diferencia; implica que las dimensiones de contenido de usuario y destino suman 38).

**Búsqueda y presupuesto.** Probamos 3 configuraciones definidas a mano (no hay muestreador automático), con hasta 30 épocas y parada temprana, y elegimos la de menor pérdida de validación (Tabla 29 y Figura 35). La prueba no participó.

**Tabla 29.** Búsqueda de hiperparámetros de Content-NCF (semilla 42). Fuente: elaboración propia con datos de `modulo3/results/metrics/hyperparameter_search.json`.

| Dimensión del *embedding* | Capa oculta | Tasa de aprendizaje | Decaimiento de pesos | Lote | Mejor época | Pérdida de validación | Parámetros |
|---|---|---|---|---|---|---|---|
| **8** | **16** | **0,001** | **$10^{-5}$** | **512** | **6** | **0,67598** | **16 985** |
| 16 | 32 | 0,001 | $10^{-5}$ | 512 | 4 | 0,67825 | 35 249 |
| 16 | 32 | 0,0005 | $10^{-5}$ | 256 | 4 | 0,67796 | 35 249 |

La búsqueda total tomó 12,3 s. Las tres pérdidas de validación difieren en el tercer decimal, y la pérdida de una predicción constante de probabilidad 0,5 es $\ln2=0{,}693$: la red apenas mejora frente a no saber nada.

![Búsqueda de hiperparámetros de Content-NCF](../modulo3/results/figures/hyperparameter_search.png)

**Figura 35.** Pérdida de validación de las tres configuraciones probadas de Content-NCF. Fuente: elaboración propia con datos de `modulo3/results/metrics/hyperparameter_search.json`.

**Curvas de aprendizaje.** Figura 36 muestra el entrenamiento de la configuración elegida: el mejor estado es la época 6 (pérdida de validación 0,676) y la parada temprana actúa en la época 10, con restauración del mejor estado. La pérdida de entrenamiento sigue bajando (de 0,722 a 0,383) mientras la de validación sube desde la época 7 (de 0,676 a 0,781): es sobreajuste a partir de la época 6.

![Curva de aprendizaje de Content-NCF](../modulo3/results/figures/neural_training.png)

**Figura 36.** Pérdida de entrenamiento y de validación por época de Content-NCF, con parada temprana en la época 10 y mejor época 6. Fuente: elaboración propia con datos de `modulo3/results/metrics/neural_training_history.csv`.

### 5.3 Resultados

**Ejecución base (semilla 42).** Tabla 30 compara los cuatro modelos con $K\in\{10,20\}$ (el detalle con $K=5$ está en `model_comparison.csv`) y Figura 37 muestra las métricas en función de $K$. A este tamaño, **un acierto vale mucho**: $\text{Precision@10}=0{,}00087$ equivale a 2 aciertos en los 2 300 lugares del ranking (230 usuarios × 10), y $0{,}00043$ a 1.

**Tabla 30.** Comparación de modelos en la ejecución base, 230 usuarios evaluados. Fuente: elaboración propia con datos de `modulo3/results/metrics/model_comparison.csv`.

| Modelo | P@10 | R@10 | NDCG@10 | P@20 | R@20 | NDCG@20 | Aciertos en el top-10 |
|---|---|---|---|---|---|---|---|
| Popularidad | 0,00087 | 0,00870 | 0,00286 | 0,00087 | 0,01739 | 0,00506 | 2 |
| Item-KNN | 0,00043 | 0,00435 | 0,00274 | 0,00065 | 0,01304 | 0,00497 | 1 |
| SVD (factorización) | 0,00043 | 0,00435 | 0,00274 | 0,00065 | 0,01304 | 0,00497 | 1 |
| Content-NCF | 0,00000 | 0,00000 | 0,00000 | 0,00065 | 0,01304 | 0,00340 | 0 |

![Precision, Recall y NDCG según K](../modulo3/results/figures/ranking_metrics.png)

**Figura 37.** Precision, Recall y NDCG en función de $K$ para cada modelo (ejecución base). Fuente: elaboración propia con datos de `modulo3/results/metrics/model_comparison.json`.

**Treinta semillas de Content-NCF.** Entrenamos la configuración final con 30 semillas (1000 a 1029), sin fallos, en 313,5 s en total (Tabla 31, Figura 38 y Figura 39).

**Tabla 31.** Content-NCF en 30 semillas independientes. Fuente: elaboración propia con datos de `modulo3/results/metrics/neural_seed_experiment.csv` y `.json`.

| Métrica | Media | Desv. est. | Mediana | Mín | Máx |
|---|---|---|---|---|---|
| Precision@5 | 0,00099 | 0,00085 | 0,00087 | 0 | 0,00261 |
| Recall@5 | 0,00493 | 0,00423 | 0,00435 | 0 | 0,01304 |
| NDCG@5 | 0,00317 | 0,00278 | 0,00305 | 0 | 0,01087 |
| Precision@10 | 0,00110 | 0,00061 | 0,00087 | 0 | 0,00217 |
| Recall@10 | 0,01101 | 0,00612 | 0,00870 | 0 | 0,02174 |
| NDCG@10 | 0,00511 | 0,00297 | 0,00520 | 0 | 0,01358 |
| Precision@20 | 0,00098 | 0,00041 | 0,00087 | 0,00022 | 0,00196 |
| Recall@20 | 0,01957 | 0,00821 | 0,01739 | 0,00435 | 0,03913 |
| NDCG@20 | 0,00726 | 0,00301 | 0,00704 | 0,00117 | 0,01358 |
| Cobertura del catálogo@10 | 0,182 | 0,071 | 0,167 | 0,070 | 0,332 |

![Distribución entre 30 semillas](../modulo3/results/figures/neural_seed_boxplot.png)

**Figura 38.** Diagramas de caja de Precision, Recall y NDCG para $K=5,10,20$ en las 30 semillas de Content-NCF. Fuente: elaboración propia con datos de `modulo3/results/metrics/neural_seed_experiment.csv`.

![Variabilidad entre semillas](../modulo3/results/figures/neural_seed_variability.png)

**Figura 39.** Métricas de cada una de las 30 semillas de Content-NCF. Fuente: elaboración propia con datos de `modulo3/results/metrics/neural_seed_experiment.csv`.

**Lectura.** El Precision@10 medio de Content-NCF (0,0011 ± 0,0006) equivale a unos 2,5 aciertos en 2 300 lugares, y varía de 0 a 5 entre semillas; la popularidad obtuvo 2 y Item-KNN y SVD, 1. Las diferencias son de uno o dos aciertos y no son estadísticamente distinguibles de la referencia aleatoria (unos 2,3 aciertos esperados). La media de las 30 semillas en NDCG@10 (0,0051) es mayor que la de los modelos deterministas (0,0027 a 0,0029), pero comparar la media de 30 semillas con una única ejecución determinista de otros modelos, sobre una única partición, no es una comparación equivalente, y la diferencia equivale a uno o dos usuarios. La cobertura del catálogo de Content-NCF en 30 semillas (0,18) sí varía de forma apreciable entre semillas (0,07 a 0,33), lo que refleja que la red sin señal produce rankings distintos según la inicialización.

**Cobertura y concentración.** Tabla 32 y Figura 40 muestran que la popularidad concentra el 99,1 % de las recomendaciones en sus 10 destinos más recomendados y cubre solo 1,1 % del catálogo; Item-KNN y SVD, más de 88 %. Content-NCF (ejecución base) alcanza 11,0 % de cobertura y reduce la concentración a 52,2 %. Figura 41 relaciona popularidad registrada y frecuencia de recomendación.

**Tabla 32.** Cobertura del catálogo y concentración de las recomendaciones (ejecución base, $K=10$). Fuente: elaboración propia con datos de `modulo3/results/metrics/catalog_metrics.json`.

| Modelo | Cobertura | Top-10 share | Gini | Destinos distintos recomendados |
|---|---|---|---|---|
| Popularidad | 0,011 | 0,991 | 0,990 | 11 |
| Item-KNN | 0,154 | 0,883 | 0,978 | 154 |
| SVD (factorización) | 0,086 | 0,913 | 0,985 | 86 |
| Content-NCF | 0,110 | 0,522 | 0,967 | 110 |

![Cobertura y concentración](../modulo3/results/figures/catalog_concentration.png)

**Figura 40.** Cobertura del catálogo y concentración de las recomendaciones por modelo. Fuente: elaboración propia con datos de `modulo3/results/metrics/catalog_metrics.json`.

![Popularidad frente a frecuencia de recomendación](../modulo3/results/figures/popularity_frequency.png)

**Figura 41.** Popularidad registrada de cada destino frente a la frecuencia con que se recomienda. Fuente: elaboración propia con datos de `modulo3/results/figures/popularity_frequency.png` y `Expanded_Destinations.csv`.

**Proyección de los destinos.** Figura 42 proyecta con t-SNE los destinos a partir de la representación que usa la red (*embedding* aprendido de dimensión 8 concatenado con la proyección de contenido de dimensión 8, 16 variables en total). **No aparecen grupos por tipo de destino**: los cinco tipos (aventura, playa, ciudad, histórico, naturaleza) están mezclados en una sola nube. Si la red hubiera aprendido que el tipo determina las preferencias, esperaríamos agrupaciones; su ausencia es coherente con que el tipo no explica las calificaciones (H1 de la sección 5.1). Es una proyección con un solo valor de perplejidad y sin repetición, así que no se debe leer más estructura de la que se ve.

![Proyección t-SNE de los destinos](../modulo3/results/figures/destination_tsne.png)

**Figura 42.** Proyección t-SNE de los destinos coloreada por tipo. Fuente: elaboración propia con `modulo3/results/figures/destination_tsne.png`.

**Usuarios con pocas y muchas interacciones.** Definimos "pocas interacciones" como 2 o menos en entrenamiento (208 de los 230 usuarios evaluados) y "muchas" como más de 2 (22 usuarios). Tabla 33 muestra el Recall@10 y el NDCG@10 por segmento.

**Tabla 33.** Desempeño por segmento (ejecución base). Fuente: elaboración propia con datos de `modulo3/results/metrics/segments.json`.

| Modelo | Recall@10, pocas (208 usuarios) | Recall@10, muchas (22) | NDCG@10, pocas | NDCG@10, muchas |
|---|---|---|---|---|
| Popularidad | 0,0096 | 0 | 0,0032 | 0 |
| Item-KNN | 0,0048 | 0 | 0,0030 | 0 |
| SVD (factorización) | 0,0048 | 0 | 0,0030 | 0 |
| Content-NCF | 0 | 0 | 0 | 0 |

Con solo 22 usuarios en el segmento de muchas interacciones, ninguna cifra de esa columna es interpretable (un acierto equivaldría a 0,045 de Recall).

**Cinco usuarios.** Tabla 34 muestra el perfil, el historial y las tres primeras recomendaciones de Content-NCF para cinco usuarios con perfiles distintos (`five_user_profiles.json`, con el detalle de los cuatro modelos).

**Tabla 34.** Perfil, historial y top-3 de Content-NCF para cinco usuarios. Fuente: elaboración propia con datos de `modulo3/results/recommendations/five_user_profiles.json`.

| Usuario | Perfil | Historial observado (calificación, tipo) | Top-3 de Content-NCF (puntaje) |
|---|---|---|---|
| 1 | Beaches, Historical; mujer; 1 adulto, 0 niños | Taj Mahal (5, Historical); Goa Beaches (3, Beach) | Leh Ladakh (0,470); Kerala Backwaters (0,466); Goa Beaches (0,465) |
| 2 | Nature, Adventure; hombre; 2 adultos, 2 niños | Goa Beaches (5, Beach); Leh Ladakh (5, Adventure); Goa Beaches (2, Beach) | Goa Beaches (0,483); Goa Beaches (0,480); Goa Beaches (0,480) |
| 3 | City, Historical; mujer; 2 adultos, 0 niños | Kerala Backwaters (4, Nature); Taj Mahal (4, Historical) | Kerala Backwaters (0,453); Kerala Backwaters (0,450); Jaipur City (0,450) |
| 4 | Beaches, Historical; mujer; 1 adulto, 0 niños | Kerala Backwaters (1, Nature); Goa Beaches (1, Beach); Kerala Backwaters (3, Nature); Leh Ladakh (2, Adventure); Goa Beaches (5, Beach) | Jaipur City (0,455); Kerala Backwaters (0,455); Goa Beaches (0,454) |
| 5 | Nature, Adventure; mujer; 2 adultos, 2 niños | Jaipur City (3, City); Leh Ladakh (3, Adventure) | Goa Beaches (0,440); Jaipur City (0,438); Kerala Backwaters (0,437) |

¿Tienen sentido? Parcialmente y por coincidencia. El usuario 1 (playas e historia) recibe una playa (Goa) y destinos de otros tipos; el usuario 2 (naturaleza y aventura) recibe tres destinos llamados "Goa Beaches" (tres identificadores distintos con el mismo nombre, de tipo playa), que no coinciden con su preferencia pero sí con lo que ya calificó con 5; los usuarios 3 y 4 reciben nombres que ya aparecen en su historial (con otros identificadores) y tipos no siempre preferidos. Los puntajes (0,44 a 0,48) están todos cerca de 0,5: la red casi no discrimina entre destinos. Los puntajes son salidas de una sigmoide, no probabilidades calibradas. Con los modelos clásicos, Popularidad devuelve la misma lista (Taj Mahal, Leh Ladakh, Jaipur City) a todos, y Item-KNN y SVD devuelven puntajes iguales para usuarios con poca señal. Estas coincidencias con el perfil son descriptivas y no demuestran preferencia real.

### 5.4 Preguntas de negocio

#### Pregunta 1: usuarios nuevos

Simulamos usuarios nuevos ocultando todo el historial al ordenar, conservando solo el perfil declarado (preferencias, género, adultos y niños), sobre los 230 usuarios con positivos de prueba y con los 1 000 destinos como candidatos. Comparamos dos estrategias: **popularidad global** y **popularidad condicionada por perfil** (bonificación de 2,0 para destinos del tipo o estado preferido y de 0,5 para grupos de 4 o más). Tabla 35 presenta el resultado.

**Tabla 35.** Estrategias para usuarios nuevos (hit-rate@10, 230 usuarios simulados). Fuente: elaboración propia con datos de `modulo3/results/metrics/cold_start_comparison.json`.

| Estrategia | Hit-rate@10 | Usuarios acertados |
|---|---|---|
| Popularidad global | 0,0087 | 2 |
| Popularidad condicionada por perfil | 0,0087 | 2 |

Cada estrategia acierta a 2 usuarios de 230 (0,87 %), lo que coincide con lo esperado de un ranking aleatorio (1 %). **No hay diferencia robusta**, y es coherente con que el perfil no explica las calificaciones (H1). Recomendamos mostrar a un cliente sin historial una lista diversa de popularidad y tratar los primeros clics como la fuente real de información. La simulación conserva atributos que un cliente completamente desconocido no tendría, por lo que solo es válida como experimento de historial oculto.

#### Pregunta 2: concentración de la demanda

Sí, en los modelos clásicos. Siguiendo la popularidad, el 99,1 % de las recomendaciones recaería en los 10 destinos más recomendados, y el modelo solo recomendaría 11 destinos distintos (cobertura de 1,1 %; Gini 0,990) (Tabla 32). Item-KNN y SVD concentran 88 % y 91 %. Content-NCF concentra menos (52 %) pero porque su ranking tiene menos estructura, no porque entienda mejor la diversidad. Para la empresa, seguir la recomendación de popularidad significaría saturar las rutas y la capacidad de unos pocos destinos mientras el resto del catálogo no recibe tráfico; conviene monitorear cobertura, exposición por destino y la fracción de viajes a destinos menos populares, e imponer reglas de diversidad si se despliega.

#### Pregunta 3: campaña

El destino de mayor popularidad registrada es "Goa Beaches" (ID 987; popularidad 9,50; tipo playa). Lo mostraríamos al segmento de 333 usuarios cuya preferencia contiene "Beach" (*Beaches, Historical*). No existen eventos de conversión (clics, reservas), así que **no podemos estimar conversiones desde el modelo**; presentamos escenarios hipotéticos con tasas supuestas (Tabla 36).

**Tabla 36.** Escenarios hipotéticos de conversión para el segmento objetivo (333 usuarios). Fuente: elaboración propia con datos de `modulo3/results/metrics/marketing_scenario.json`.

| Tasa hipotética | Conversiones esperadas | Estatus |
|---|---|---|
| 1 % | 3 | Hipótesis, no observación |
| 2 % | 7 | Hipótesis, no observación |
| 5 % | 17 | Hipótesis, no observación |

Los supuestos: la tasa de conversión es un valor que fijamos, no un resultado del modelo; el segmento se define por la preferencia declarada, que según H1 no predice calificaciones más altas; y el puntaje del modelo (9,50) es la popularidad observada, no una probabilidad de compra. La estimación real requeriría una prueba A/B con reservas o clics verificables.

### 5.5 Discusión: qué aportó la red frente a la referencia

- **Métricas.** Ninguna. Content-NCF obtuvo 0 aciertos en el top-10 en la ejecución base y 2,5 en promedio en 30 semillas; Popularidad, 2; Item-KNN y SVD, 1; y un ranking aleatorio, unos 2,3. Todas las diferencias son de uno o dos usuarios.
- **Variabilidad entre semillas.** Es del mismo orden que la media (Precision@10: 0,0011 ± 0,0006; de 0 a 0,0022). Una ejecución con semilla 42 y cero aciertos y una de otra semilla con cinco serían ambas compatibles con el azar.
- **Costo de cómputo.** Búsqueda de 12,3 s y 30 semillas en 313,5 s; los modelos de referencia se ajustan en segundos. No hay un beneficio que justifique el costo, aunque este es bajo.
- **Interpretabilidad.** Popularidad es trivial de explicar; la red no tiene un mecanismo de explicación y su proyección no muestra estructura por tipo.
- **Negocio.** Con estos datos, no recomendamos desplegar la red ni ningún otro modelo como recomendador personalizado: los resultados sirven para demostrar la metodología y los límites del conjunto. Para producción se necesitaría más interacciones reales por usuario, datos temporales, registro de clics y reservas, y calibración.
- **Contexto de la literatura.** Que un modelo neuronal no supere a baselines bien ajustados es un hallazgo frecuente en la literatura de recomendación (Ferrari Dacrema et al., 2019; Rendle et al., 2020); aquí la causa más probable es la falta de señal en los datos, no la arquitectura.

**Aprendizajes.**

1. Con 2,3 interacciones por usuario y 1 000 destinos, las métricas de ranking son casi puro ruido: un solo acierto cambia la métrica en un orden de magnitud. Hay que expresar las métricas como aciertos y compararlas con la referencia aleatoria.
2. Una media de 30 semillas no es comparable con una única corrida de un modelo determinista sobre una única partición.
3. Verificar si el perfil explica las calificaciones (H1, H2) antes de entrenar la red habría anticipado el resultado.
4. Los scores de una sigmoide no son probabilidades calibradas, y los nombres de destinos repetidos distorsionan la lectura de las listas.
5. Más *embeddings* que datos: 15 992 de los 16 985 parámetros son *embeddings* de identificadores que casi no se observan, lo que facilita el sobreajuste que muestra la curva de aprendizaje.

### 5.6 Limitaciones

- La procedencia está documentada pero el carácter real o sintético no se declara en los archivos (pendiente de confirmar en la fuente), y los datos muestran regularidades que sugieren un procedimiento de generación.
- Solo hay 1 998 pares sobre 999 000 combinaciones posibles; los resultados top-$K$ son extremadamente sensibles a pocos positivos.
- La partición es aleatoria por usuario y única, no temporal ni repetida; los modelos clásicos no tienen variabilidad entre semillas pero sí entre particiones, que no medimos.
- Las calificaciones no equivalen a satisfacción, clic ni reserva; el umbral ≥ 4 es una definición operativa.
- La búsqueda de hiperparámetros es mínima (3 configuraciones), mucho menor que la de los otros módulos.
- Los puntajes no están calibrados; los datos no permiten estimar probabilidades de compra.
- El experimento de usuarios nuevos conserva el perfil, por lo que no representa a un cliente completamente desconocido.
- No hay evidencia fuera de India ni fuera de la distribución disponible.

---

## 6. Regla de comparación justa: presupuesto, semillas y complejidad

Tabla 37 reúne, para cada módulo y familia, lo que exige la regla: mismos datos y particiones dentro de cada módulo, presupuesto de búsqueda explícito, 30 semillas para cada red final y número de parámetros entrenables.

**Tabla 37.** Presupuesto de búsqueda, cómputo, semillas y complejidad por módulo y familia. Fuente: elaboración propia con datos de las secciones 3 a 5 y de `modulo1_demanda/resultados/`, `modulo2_conduccion/resultados/` y `modulo3/results/metrics/`.

| Módulo | Familia | Configuraciones probadas | Tiempo de búsqueda | Semillas (red final) | Tiempo de las 30 semillas | Parámetros entrenables | Hardware |
|---|---|---|---|---|---|---|---|
| M1 | Naive estacional | 0 | 0 s | n. a. (determinista) | n. a. | 0 | n. a. |
| M1 | Regresión Poisson | 12 | 30 s | n. a. (determinista) | n. a. | 4 140 | n. a. |
| M1 | MLP | 40 (TPE) | 568 s | 30 (0 a 29) | 482 s | 23 776 | RTX 3060 |
| M1 | GRU | 40 (TPE) | 396 s | 30 (0 a 29) | 309 s | 438 592 | RTX 3060 |
| M2 | Regresión logística | 7 valores de $C_{\text{reg}}$ | 20,4 s | n. a. (determinista; IC bootstrap) | n. a. | 2 565 | n. a. |
| M2 | CNN desde cero | 8 × 8 épocas (TPE) | 472,4 s | 30 (0 a 29) | 2 932 s | 238 109 | RTX 4050 Laptop |
| M2 | Transferencia (ResNet18) | 8 × 8 épocas (TPE) | 655,2 s | 30 (0 a 29) | 2 112 s | 10 559 749 | RTX 4050 Laptop |
| M3 | Popularidad | 0 | 0 s | n. a. (determinista) | n. a. | 0 | n. a. |
| M3 | Item-KNN ($k=30$) | 0 (fijado en configuración) | n. a. | n. a. (determinista) | n. a. | 0 (matriz de similitud almacenada) | n. a. |
| M3 | SVD (20 factores) | 0 (fijado en configuración) | n. a. | n. a. (determinista) | n. a. | 0 entrenables por gradiente (unos 40 000 valores almacenados) | n. a. |
| M3 | Content-NCF | 3 (a mano) | 12,3 s | 30 (1000 a 1029) | 313,5 s | 16 985 | [PENDIENTE: hardware del Módulo 3] |

Tres salvedades. (1) Dentro de cada módulo, las dos redes recibieron el mismo presupuesto (M1: 40 y 40; M2: 8 y 8; M3: una sola red), pero las referencias tuvieron menos ajuste que las redes (M1: 12 configuraciones; M2: 7 valores de $C_{\text{reg}}$; M3: ninguno); esto favorece a las redes y, aun así, no ganaron en M1 (media) ni en M3. (2) Los presupuestos **no son comparables entre módulos** (40, 8 y 3 configuraciones) porque dependen del costo de cada entrenamiento. (3) En los módulos 1 y 2, las 30 semillas varían la inicialización y el orden de los lotes; en el Módulo 3 varían además los negativos muestreados, y la partición es única. Los tiempos del Módulo 1 (482 s y 309 s) son los que reporta el documento del módulo para las 30 semillas; en `semillas_*.csv` cada partición (validación y prueba) suma unos 480 s para el MLP y 306 s para la GRU, de modo que el cómputo total en ambas particiones es de unos 960 s y 612 s.

---

## 7. Ética

Esta sección es un análisis del equipo; no es asesoría jurídica. Las normas se citan de su fuente oficial y deben revisarse con la oficina jurídica de la empresa antes de cualquier implementación.

### 7.1 Manejo de datos

- **Módulo 1.** Los datos de la Superintendencia de Transporte son agregados por terminal, ruta y fecha: no contienen datos de pasajeros ni de conductores individuales. El riesgo no es de privacidad individual sino de uso: un pronóstico de flota y conductores puede traducirse en turnos y cargas de trabajo. Los parámetros de jornada, descanso y ausentismo deben respetar la normativa laboral citada en la sección 3.7 y no usarse para exigir jornadas mayores que las legales.
- **Módulo 2.** Las imágenes de conductores son datos personales. Si se usaran para reconocer o identificar a una persona, serían además datos biométricos, que la Ley Estatutaria 1581 de 2012 (art. 5) incluye entre los datos sensibles (Congreso de Colombia, 2012); si solo se usan para clasificar una conducta, sin identificar a la persona, su condición de dato sensible depende de esa finalidad y de cómo se traten. En ambos casos, el tratamiento requiere finalidad definida, autorización previa e informada del titular y medidas de seguridad (Congreso de Colombia, 2012). En este trabajo no capturamos imágenes: usamos un conjunto público cuyo consentimiento y condiciones de uso no pudimos verificar (sección 4.1: la mayor parte de las imágenes parece provenir de otra competencia, y no pudimos verificar el consentimiento de los 178 conductores que declara el artículo). Este reporte sí reproduce paneles con imágenes del conjunto (ejemplos por clase, aciertos, errores y Grad-CAM) con fines de análisis; la ficha del conjunto en Mendeley Data (Afridi et al., 2024) lo declara bajo la licencia Creative Commons Attribution 4.0 International (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/legalcode), según los metadatos de DataCite (DOI 10.17632/mzb4b6dff3.1). Las imágenes se reproducen bajo esa licencia con atribución a los autores; si la procedencia de State Farm se confirma, habría que revisar además las condiciones de esa competencia. El difuminado de rostros queda como recomendación para cualquier uso fuera del contexto académico.
- **Módulo 3.** El archivo de usuarios incluye las columnas `Name` y `Email`. Desconocemos si corresponden a personas reales (sección 5.1); si lo fueran, serían datos personales y no deberían estar en un repositorio público. Los modelos solo usan identificadores, preferencias, género y composición del grupo. Recomendamos retirar nombre y correo del repositorio publicado o confirmar que son ficticios [PENDIENTE: confirmar el origen de las columnas `Name` y `Email` y decidir si se retiran del repositorio].
- **Principios para una implementación real.** Minimización (recoger solo lo necesario), finalidad (no reutilizar las imágenes de cabina para evaluar al personal sin autorización), retención limitada (conservar el evento de alerta y no el video), seguridad (cifrado y control de acceso) y transparencia con los conductores y los usuarios.

### 7.2 Sesgos de los conjuntos de datos

- **M1 (demanda).** Capta solo ventas en terminal de origen, de rutas formales; excluye a quien aborda en la vía y a las rutas informales, y la demanda está censurada por la oferta. Las rutas con más pasajeros (que son las que modelamos) están sobrerrepresentadas frente a las rutas pequeñas, y un modelo entrenado con ellas puede servir peor a corredores pequeños o rurales. Los huecos de reporte no son aleatorios: se concentran en diciembre y en cortes de ciertas rutas.
- **M2 (conducción).** Es un conjunto de otro país (Bangladés), con volante a la derecha en parte de las imágenes y, probablemente, en su mayoría con escenas escenificadas de pocos conductores (sección 4.1). La composición demográfica de los conductores no está documentada, así que no podemos descartar diferencias de desempeño por género, tono de piel, uso de gafas o tipo de vehículo. Los errores se concentran en cabinas de bus y en cámara frontal (sección 4.3), que son las fuentes minoritarias: un sistema así rendiría peor justamente en el vehículo de la empresa. Las etiquetas son manuales y la clase `Other` es heterogénea.
- **M3 (recomendación).** Los datos tienen 5 destinos distintos por nombre, tres perfiles de preferencia y una distribución uniforme de calificaciones (sección 5.1). Una red entrenada con ellos no puede aprender preferencias reales y, si lo hiciera, solo reflejaría el procedimiento que las generó. La recomendación por popularidad produce un sesgo de popularidad (sección 5.4).

### 7.3 Riesgos de cada sistema si se implementara

Tabla 38 resume los riesgos de cada sistema y la mitigación que proponemos.

**Tabla 38.** Riesgos y mitigación por sistema. Fuente: elaboración propia a partir de los resultados de las secciones 3 a 5.

| Sistema | Riesgos | Mitigación propuesta |
|---|---|---|
| Pronóstico y planeación (M1) | Dimensionar de menos deja pasajeros sin servicio y de más genera ociosidad; usar el modelo para presionar jornadas; fallas silenciosas por huecos de reporte. | Usar el cuantil alto para cubrir la incertidumbre; validar contra la normativa laboral; monitorear la calidad del reporte; revisión humana de los despachos. |
| Detección de distracción (M2) | Vigilancia permanente del conductor; falsas alarmas que erosionan la confianza (30 por cada 1 000 imágenes con $\theta=0{,}30$); distracciones no detectadas con sensación falsa de seguridad; sanciones automáticas injustas; datos biométricos. | Alertas en cabina sin registro de video; uso preventivo y no sancionatorio; ventana de persistencia; modo sombra y evaluación por conductor antes de activar; consentimiento y política de datos. |
| Recomendación (M3) | Recomendar sin señal real daría una falsa personalización; concentración de demanda en pocos destinos; presentar puntajes como probabilidades; uso de datos personales para publicidad sin consentimiento. | No desplegar como personalizado con estos datos; reglas de diversidad; mostrar el puntaje como orden y no como probabilidad; autorización de datos de marketing. |

---

## 8. Uso de IA

Usamos herramientas de IA generativa (Claude, mediante agentes de código) como apoyo para escribir código, depurar, analizar resultados y redactar borradores, bajo revisión humana de las decisiones de modelado y de cada cifra reportada. Esta sección resume lo que cada módulo documentó; los prompts se transcriben literalmente de los documentos del repositorio, como extractos cuando el documento solo conserva un extracto. Tabla 39 resume los usos y sus prompts documentados.

**Tabla 39.** Uso de IA por módulo, prompts documentados y su impacto. Fuente: elaboración propia con datos de `modulo1_demanda/docs/resultados_parteB.md` (sección 7), `modulo2_conduccion/docs/resultados_parteA.md` (sección 10) y `resultados_parteB.md` (sección 9).

| Módulo y parte | Uso de IA documentado | Prompts documentados | Impacto y verificación |
|---|---|---|---|
| M1, Parte A | Asistente conversacional para escribir el cuaderno de Colab (carga del CSV con `csv.QUOTE_NONE`, cruce con DIVIPOLA, selección de las 5 rutas de mayor volumen, imputación por mediana del mismo día de la semana, variables de calendario, contraste de hipótesis y modelos ingenuo estacional y Ridge) y para redactar el documento de la Parte A. | Reconstruidos a partir del código (no literales): «Carga el CSV de despachos de la Superintendencia de Transporte, que tiene comillas sin cerrar, y crúzalo con DIVIPOLA»; «Construye series diarias por ruta para las 5 rutas con más pasajeros e imputa los días sin registro»; «Ajusta un ingenuo estacional y una regresión lineal con rezagos de 30 días y calendario sin fuga de información». | El cuaderno no verificó el número de filas leídas ni la cobertura de los periodos analizados; esos errores se corrigieron en la integración (secciones 3.1, 3.5 y 9). |
| M1, Parte B | Claude como orquestador; agentes subordinados escribieron el código a partir de especificaciones con contratos de datos explícitos (`DISENO_PARTE_B.md`). | Cinco bloques: (1) series, calendario, particiones con origen rodante, métricas y referencias provisionales; (2) pérdidas (Poisson, binomial negativa, pinball), modelos MLP y RNN y entrenamiento con parada temprana; (3) mejoras: modelo global con 100 rutas, NLL escalada y salida relativa al ingenuo; (4) búsqueda Optuna, protocolo de pasos fijos y 30 semillas; (5) Pregunta 3 y figuras. Literales en los hallazgos B-1 a B-3 (sección 9). | La IA aceleró sobre todo el código repetitivo (CLI, figuras). Las decisiones que más cambiaron el resultado (huecos por ruta, escalado de la pérdida, protocolo de pasos fijos) surgieron de inspeccionar los resultados, no de la IA. Tres hallazgos de error. |
| M2, Parte A | Asistente (Claude) para implementación, depuración, análisis y borradores: extracción de características, regresión logística, verificación de fuga y figuras. | Reconstruidos a partir del código (no literales): «Extrae características con una ResNet18 preentrenada y congelada y ajusta una regresión logística multinomial con las mismas particiones»; «Verifica que no haya imágenes iguales o casi iguales entre particiones y mide la sensibilidad de las métricas al excluirlas». | El asistente cometió un error de métrica (hallazgo A-1, sección 9). Las cifras provienen de los archivos de `resultados/`; la hipótesis de procedencia (sección 4.1) se marca como no demostrada. |
| M2, Parte B | Agente de IA como asistente de implementación, depuración y documentación, bajo supervisión humana. | Cinco bloques: (1) revisión de la estructura del repositorio y diseño del paquete `modulo2_conduccion/`; (2) descarga, auditoría de integridad, deduplicación por *dHash* y partición balanceada; (3) CNN desde cero y `TransferModel` con descongelamiento parcial, tasas diferenciales y aumentos en GPU; (4) optimización de E/S en Windows, búsqueda Optuna y 30 semillas; (5) evaluación, Grad-CAM, política de alertas, figuras y redacción. Literales (extractos) en los hallazgos B-1 a B-3. | Las correcciones críticas surgieron de auditar los archivos de `resultados/` y las figuras, no de aceptar la salida inicial del agente. Tres hallazgos de error. |
| M3 | Asistente de código para estructurar el proyecto reproducible (`run_pipeline.py`, `run_project.py`, `src/`), implementar las referencias (popularidad, Item-KNN, SVD) y el Content-NCF, el experimento de 30 semillas, las pruebas metodológicas y el reporte HTML/PDF del módulo. | Reconstruidos a partir del código y los archivos del módulo (no literales): «Diagnostica las cuatro tablas del Travel Recommendation Dataset y combina reseñas e historial sin duplicar interacciones»; «Implementa un filtrado colaborativo neuronal con variables de contenido del usuario y del destino, entropía cruzada binaria y muestreo de negativos»; «Evalúa Precision, Recall y NDCG@K, cobertura y usuarios con pocas interacciones, y ejecuta 30 semillas». | Las métricas del módulo no se distinguen del azar (sección 5.5) y la fundamentación tenía dos errores de ecuaciones, ya corregidos (sección 9). |
| Integración final (recalculo de la Parte A del M1, aplicación web y este reporte) | Un agente orquestador repartió el trabajo entre asistentes de código: investigación normativa en fuentes primarias, `descriptivo.py` y `dimensionamiento.py`, capas de servicio y páginas de la aplicación, redacción y construcción de este reporte, y verificación de referencias. | Extractos literales en los hallazgos M1-A1 y M3-1. Otros encargos: «Investiga normativa colombiana VIGENTE […] desde FUENTES PRIMARIAS oficiales […] NO inventes nada: si no encuentras la fuente primaria de un dato, dilo explícitamente»; «Verifica CADA referencia contra una fuente en línea […] No uses tu memoria como verificación». | Aceleró la integración de los tres módulos en la aplicación y el reporte. Dos errores detectados (hallazgos M1-A1 y M3-1). Los valores normativos sin fuente primaria se dejaron como supuestos declarados (ausentismo) y la aplicación se probó página por página antes de publicarla. |

**Discusión del impacto.** Las dos partes documentadas coinciden en tres lecciones. (1) La IA es útil para código repetitivo y para acelerar la exploración, pero sus afirmaciones sobre los datos ("no es un error de código", "Poisson entrena mal con estos datos") deben demostrarse con un conteo independiente, una derivación o un gráfico. (2) Los errores más costosos no fueron de sintaxis sino de supuestos: marcar como completos días que no lo eran, usar un umbral de similitud sin mirar su distribución, escoger una versión de datos sin verificar su contenido. (3) Las decisiones con más impacto en el resultado final nacieron de inspeccionar resultados por ruta, por semilla y por clase, no de la salida del asistente. En este reporte, además, redactamos y verificamos las cifras contra los archivos de resultados y detectamos inconsistencias entre documentos (sección 11).

---

## 9. Cacería de la alucinación

Documentamos los hallazgos de los documentos de cada módulo con los seis pasos que exige el enunciado: (1) prompt, (2) respuesta de la IA, (3) sospecha, (4) evidencia, (5) corrección y (6) lección. Los prompts de los hallazgos B de ambos módulos están transcritos como extractos en los documentos de origen y se reproducen así. La categoría (matemáticas, código, datos del mundo real, bibliografía, conceptos) es nuestra clasificación según el contenido de cada hallazgo. Tabla 40 resume los hallazgos.

**Tabla 40.** Resumen de los hallazgos de la cacería de la alucinación. Fuente: elaboración propia con datos de los documentos de cada módulo (`resultados_parteB.md` del M1; `resultados_parteA.md` y `resultados_parteB.md` del M2).

| Código | Módulo | Hallazgo | Categorías | Estado |
|---|---|---|---|---|
| M1-B1 | 1 | La detección de días incompletos dejaba sin marcar el hueco de diciembre | Código; datos del mundo real | Documentado |
| M1-B2 | 1 | "Poisson entrena mal con estos datos; usar binomial negativa" | Conceptos; matemáticas | Documentado |
| M1-B3 | 1 | "Las redes apenas superan a la media; es la poca historia, no un error" | Código; datos del mundo real | Documentado |
| M2-A1 | 2 | "Similitud coseno ≥ 0,95 entre *embeddings* marca las casi copias" | Código; matemáticas (métrica) | Documentado (prompt reconstruido) |
| M2-B1 | 2 | "*dHash* con distancia 6 y `StratifiedShuffleSplit` garantizan particiones balanceadas sin fuga" | Código; datos | Documentado |
| M2-B2 | 2 | "La CNN es demasiado pesada para esta GPU; habría que reducir el experimento" | Conceptos; código | Documentado |
| M2-B3 | 2 | "Usar la versión más reciente (v2) del dataset en Mendeley Data" | Datos del mundo real | Documentado |
| M1-A1 | 1 (Parte A) | La fórmula de flota cobraba la vuelta completa a cada sentido y los turnos por las horas de la terminal; la IA atribuyó el exceso a otra causa | Matemáticas | Documentado |
| M3-1 | 3 | Referencias "verificadas de memoria": apellido equivocado (Ferrari Dacrema) y datos no confirmables en el registro de Zenodo | Bibliografía | Documentado |

**Cobertura del requisito.** Hay 9 hallazgos documentados (el enunciado exige al menos 5), con al menos uno en cada módulo, y las cinco categorías quedan cubiertas (Tabla 41).

**Tabla 41.** Categorías del enunciado cubiertas por los hallazgos documentados. Fuente: elaboración propia.

| Categoría | Hallazgos | Cubierta |
|---|---|---|
| Matemáticas | M1-A1, M1-B2, M2-A1 | Sí |
| Código | M1-B1, M1-B3, M2-A1, M2-B1, M2-B2 | Sí |
| Datos del mundo real | M1-B1, M1-B3, M2-B1, M2-B3 | Sí |
| Bibliografía | M3-1 | Sí |
| Conceptos | M1-B2, M2-B2 | Sí |

### Módulo 1

#### Hallazgo M1-B1 (código y datos): la detección de días incompletos dejaba sin marcar el hueco de diciembre

1. **Prompt (literal, extracto):** «Detecta días incompletos de forma automática y documentada: total global de registros del día < `umbral_incompleto` (config, por defecto 0.6) × mediana móvil centrada de 28 días del total global […]».
2. **Respuesta de la IA:** implementó una mediana móvil iterada sobre los días no marcados y afirmó que «así un hueco más largo que la ventana también se detecta». Su reporte decía: «Los días del 4 al 13 de dic. no quedan marcados».
3. **Sospecha:** esos días tenían unos 130 registros, frente a unos 35 000 normales; era imposible que fueran días completos.
4. **Evidencia:** dentro de un hueco de 33 días, más largo que la ventana de 28, la mediana centrada se calcula casi solo con días del propio hueco. La referencia queda baja y ningún día cae por debajo de 0,6 veces ella. Lo comprobamos con el conteo diario de registros por fecha (`awk` sobre el CSV crudo).
5. **Corrección:** arrancar marcando los días por debajo de 0,6 veces la mediana **global** y luego iterar. Quedan marcados los 33 días del hueco.
6. **Lección:** validar los marcadores contra un conteo independiente y mirar la serie antes de modelar. "Se itera hasta converger" no garantiza converger a lo correcto.

#### Hallazgo M1-B2 (conceptos y matemáticas): «Poisson entrena mal con estos datos; usar binomial negativa»

1. **Prompt:** «`perdidas.py`: `nll_poisson(y, mu, mask)`, `nll_negbin(y, mu, alpha, mask)` […] Verifica […] que la pérdida baja».
2. **Respuesta de la IA:** «Con los datos reales (miles de pasajeros por día) Poisson entrenó mal: la pérdida de validación subió de 3236 a más de 24000 y quedó como mejor la época 0. Con negbin baja de forma estable». Cambió el valor por defecto a la binomial negativa.
3. **Sospecha:** la Poisson es una verosimilitud válida para conteos; que diverja indica un problema numérico, no de especificación.
4. **Evidencia (derivación):** con $\mu=s_r\,\mathrm{softplus}(a)$, $\ \partial\mathcal{L}_{\text{Pois}}/\partial a=s_r\,\sigma(a)\,(1-y/\mu)$. El gradiente es proporcional a la escala de la ruta ($s_r\approx3\,000$ a $5\,000$) y desborda el paso de Adam (Kingma y Ba, 2015) en las rutas grandes; la binomial negativa lo atenúa porque su dispersión aprendida reduce el peso de los errores.
5. **Corrección:** dividir la NLL de cada objetivo por $s_r$ (una verosimilitud ponderada). Después, Poisson entrena de forma estable (pérdida monótona decreciente). La binomial negativa sigue siendo la elegida por la búsqueda, ahora por desempeño y no por un error numérico.
6. **Lección:** ante un "el modelo X no sirve", derivar el gradiente antes de aceptar la explicación. Una divergencia suele ser de escala.

#### Hallazgo M1-B3 (código y datos): «las redes apenas superan a la media; es por la poca historia, no un error»

1. **Prompt:** «Verifica […] que las predicciones tienen sentido».
2. **Respuesta de la IA:** «Las redes apenas superan a la media por ruta […] La causa es la poca historia, con huecos de calendario; no es un error de código».
3. **Sospecha:** en la figura de pronóstico frente a real (origen del 1 de marzo de 2026), Medellín→Rionegro caía a 0 pasajeros durante 14 días seguidos y el error se disparaba en $h\ge20$ para todos los modelos.
4. **Evidencia:** una ruta de unos 3 000 pasajeros diarios no pasa a 0 por demanda. El conteo crudo muestra 0 despachos del 17 al 30 de marzo en esa ruta mientras el resto del sistema reportaba con normalidad: un corte de reporte tratado como demanda real.
5. **Corrección:** detectar cortes por ruta (`umbral_corte_ruta`), con 240 ruta-días marcados, y re-ejecutar todo el pipeline. El MAE del ingenuo en prueba pasó de 678 a 628 y la comparación entre modelos se mantuvo en la misma dirección.
6. **Lección:** "no es un error de código" es una afirmación que hay que demostrar. Graficar el pronóstico frente a lo real **por ruta** antes de agregar métricas lo habría evitado.

#### Hallazgo M1-A1 (matemáticas): la fórmula de flota contaba dos veces la vuelta y los turnos por las horas de la terminal

1. **Prompt (literal, extracto del encargo de `dimensionamiento.py` a un asistente de código):** «despachos = ceil(D·factor/(cap·ocupación)), tiempo de ciclo (ida y regreso, distancia/velocidad + alistamiento, como en valor_pronostico.py), vueltas por vehículo y día = max(1, floor(horas_operacion / ciclo)), vehiculos = ceil(despachos / vueltas), conductores = ceil(vehiculos · turnos_por_vehiculo · factor_descanso / (1 − ausentismo)) donde turnos_por_vehiculo = ceil(horas_operacion / jornada_diaria_h)». La fórmula del encargo la había propuesto otro asistente de IA al planear el trabajo.
2. **Respuesta de la IA:** implementó la fórmula tal cual y reportó un pico de 947 vehículos y 3 608 conductores para las 10 rutas. Lo explicó así: «Estas cifras son muy altas porque `valor_pronostico.tabla_rutas` asigna microbus (12 sillas) a las rutas cortas y buseta (19 sillas) a varias largas, y el ciclo de las rutas largas deja una sola vuelta por día».
3. **Sospecha:** el ciclo ya incluye ida **y** regreso, pero cada ruta dirigida se dimensionaba por separado. En las 10 rutas hay tres corredores con sus dos sentidos (Bogotá–Sogamoso, Bogotá–Girardot y Bogotá–Cali), así que el mismo vehículo se contaba dos veces. Además, los turnos salían de las 18 horas de operación de la terminal, aunque un vehículo de Medellín–Rionegro con pocas vueltas trabaja menos horas.
4. **Evidencia (derivación y experimento):** una vuelta de duración $T_c$ sirve un despacho en cada sentido; por lo tanto, la flota de un corredor $\{A\to B, B\to A\}$ es $\lceil \max(d_{AB}, d_{BA})/v\rceil$ y no $\lceil d_{AB}/v\rceil+\lceil d_{BA}/v\rceil$. Recalculado con la misma demanda y los mismos parámetros, el pico baja de 947 a 695 vehículos y el de conductores de 3 608 a 2 050 (con jornada de 8 h). La explicación de la IA (clases pequeñas) no cambia entre las dos fórmulas, así que no explicaba la diferencia.
5. **Corrección:** acoplar los sentidos en corredores y calcular los turnos con las horas efectivas de trabajo del vehículo (`modulo1_demanda/src/dimensionamiento.py`, parámetro `acoplar_sentidos`, sección 3.7).
6. **Lección:** revisar qué cuenta cada término de una fórmula (aquí, que el ciclo ya incluye el regreso) antes de aceptar una explicación de por qué el resultado "es alto". Una cifra sospechosa merece una derivación, no una justificación verbal.

#### Candidatos adicionales de la Parte A del Módulo 1 (origen no confirmado)

Al revisar el documento inicial de la Parte A encontramos además tres errores verificables. No sabemos si provienen de una salida de IA, así que no los presentamos como hallazgos de la cacería; los dejamos documentados como verificaciones:

- **Carga parcial del archivo.** El análisis usó 5 009 041 de las 11 614 572 filas, por lo que su cobertura (183 días) y sus rutas más grandes eran las del final del archivo, ordenado por fecha descendente. *Evidencia (paso 4):* el recuento de filas y de fechas mínima y máxima sobre el CSV completo (11 614 572 filas; 2 de abril de 2025 a 7 de abril de 2026). *Corrección (paso 5):* leer la base completa y recalcular todo. *Lección (paso 6):* contrastar el número de filas leídas con el del archivo (por ejemplo, con `wc -l`) antes de analizar.
- **Cruce DIVIPOLA del 100 %.** Falso en la base completa: 6 de los 795 códigos municipales (77101 a 77106) no están en DIVIPOLA (sección 3.1). *Lección:* repetir cada verificación de integridad sobre el conjunto completo.
- **Hipótesis H3 (fin de año, +34,7 %).** No evaluable con los datos completos, porque el hueco de reporte cubre el periodo. *Lección:* comprobar la cobertura de los datos en el periodo antes de contrastar una hipótesis sobre él.

### Módulo 2

#### Hallazgo M2-A1 (código y métricas): «Similitud coseno ≥ 0,95 entre *embeddings* marca las casi copias»

1. **Prompt (reconstruido, no literal):** se pegó el código de `src/` y se pidió «escribe un script que verifique que no hay imágenes casi iguales entre entrenamiento, validación y prueba usando los *embeddings* de la red preentrenada»; tras ese mensaje el asistente escribió `verificar_fuga.py`.
2. **Respuesta de la IA:** la función de similitud normalizaba los *embeddings* sin restarles la media ($X/\|X\|$) y marcaba como sospechosa toda imagen de validación o prueba con similitud coseno ≥ 0,95 con su vecino de entrenamiento.
3. **Sospecha:** en la primera corrida real el umbral marcó 998 de 1 092 imágenes de prueba (91 %) como casi copias, y la mediana de similitud con el vecino más cercano era 0,97 incluso entre imágenes de entrenamiento de clústeres distintos. La mediana de las copias conocidas del mismo clúster (0,986) apenas superaba la de imágenes sin relación. La tabla de sensibilidad dejaba solo 94 imágenes y la exactitud caía de 0,84 a 0,56.
4. **Evidencia:** un experimento. Al centrar los *embeddings* con la media de entrenamiento, la similitud mediana de pares al azar pasó a −0,022, la mediana del vecino más cercano de prueba bajó de 0,97 a 0,81 y las imágenes de prueba con similitud ≥ 0,95 bajaron de 998 (91 %) a 9 (0,8 %). Las características de una ResNet tras ReLU son no negativas: cualquier par de vectores tiene coseno alto y el coseno sin centrar no mide parecido.
5. **Corrección:** centrar con la media de entrenamiento antes de normalizar, calibrar el umbral contra las distribuciones de referencia (pares al azar y copias conocidas) y emitir una advertencia si más de la mitad de prueba supera el umbral.
6. **Lección:** antes de usar un umbral de similitud hay que mirar su distribución en pares sin relación y en copias conocidas. La prueba con datos sintéticos gaussianos centrados no detectó el defecto; la verificación debió hacerse con características reales o de la misma naturaleza (no negativas), con un chequeo del porcentaje marcado.

#### Hallazgo M2-B1 (código y datos): «`dHash` con distancia 6 y `StratifiedShuffleSplit` garantizan particiones balanceadas sin fuga»

1. **Prompt (extracto):** «Agrupa duplicados cercanos por dHash antes de partir en 70/15/15 estratificado por clase para evitar fuga entre entrenamiento, validación y prueba».
2. **Respuesta de la IA:** configuró `max_hamming_dist = 6` con *Union-Find* y particionó los clústeres con `StratifiedShuffleSplit`, reportando que el proceso terminó sin fugas (`fuga_sha256_verificada = 0`).
3. **Sospecha:** al revisar el conteo de imágenes por clase en `resumen_datos.json`, la prueba tenía apenas 10 imágenes de `Talking on the Phone` y 11 de `Texting on Phone`, frente a 80 de `Turning` y 76 de `Other`.
4. **Evidencia:** con distancia de Hamming 6 sobre un hash de 64 bits, el encadenamiento transitivo de *Union-Find* colapsó miles de imágenes distintas en solo 599 clústeres, incluyendo un megaclúster de 1 934 imágenes. Al asignar un megaclúster entero a entrenamiento, las clases quedaban vacías o muy desbalanceadas en validación y prueba.
5. **Corrección:** reducir `max_hamming_dist` a 2 (3 341 clústeres, tamaño máximo 126) y sustituir `StratifiedShuffleSplit` por una asignación voraz por tamaño de clúster que equilibra el déficit de cada clase en cada partición. Las clases en prueba quedaron entre 183 y 310 imágenes, con 0 fugas SHA-256.
6. **Lección:** "cero fugas" no garantiza particiones válidas; hay que auditar la distribución de tamaños de clúster y el conteo final por clase y partición antes de entrenar.

#### Hallazgo M2-B2 (conceptos y código): «La CNN es demasiado pesada para esta GPU; habría que reducir el experimento»

1. **Prompt (extracto):** «Ejecuta la búsqueda de hiperparámetros para la CNN y Transfer Learning en la GPU local».
2. **Respuesta de la IA:** la primera corrida quedó bloqueada con 0 % de utilización de GPU y, al reducir `num_workers`, cada ensayo de la CNN tomaba unos 362 s, lo que sugería simplificar el presupuesto o el número de semillas.
3. **Sospecha:** una CNN de 238 109 parámetros con imágenes de 224×224 en una RTX 4050 debería procesar 5 090 imágenes en pocos segundos por época, no en 45 s.
4. **Evidencia:** con `resumen_datos.json` y `nvidia-smi` se comprobó que cientos de imágenes tenían hasta 4096×3072 (3 a 4 MB por JPEG). En Windows, `DataLoader(num_workers=4, persistent_workers=True)` generaba bloqueos y, con `num_workers=0`, la CPU pasaba más del 90 % del tiempo decodificando y redimensionando imágenes de 12 MP mientras la GPU esperaba.
5. **Corrección:** una caché determinista pre-redimensionada a 256×256, tensores `uint8` precargados en RAM (unos 1 GB) y aumento de datos en la GPU (`torchvision.transforms.v2`). El tiempo por ensayo bajó de unos 360 s a unos 50 a 60 s (6 a 7 veces más rápido), lo que permitió 16 ensayos de Optuna y 60 corridas de semillas en 104 minutos.
6. **Lección:** antes de recortar el rigor experimental por lentitud, perfilar si el cuello de botella es la GPU o la E/S de CPU y disco.

#### Hallazgo M2-B3 (datos del mundo real): «Usar la versión más reciente (v2) del dataset en Mendeley Data»

1. **Prompt (extracto):** «Descarga el Multi-Class Driver Behavior Image Dataset de Mendeley Data y prepara el índice de clases».
2. **Respuesta de la IA:** al buscar el repositorio de Afridi et al., encontró la versión 2 (`6y3g6vs2k4`) como la más reciente del autor.
3. **Sospecha:** al consultar el inventario de la versión 2 antes de descargarla, solo aparecían 464 archivos sueltos sin carpetas de clases, lejos de las unas 7 286 imágenes de la descripción.
4. **Evidencia:** la versión 1 (`10.17632/mzb4b6dff3.1`, la del enunciado) contiene el archivo comprimido completo de 2,55 GB con las cinco subcarpetas etiquetadas y 7 286 imágenes; la versión 2 solo publicó el subconjunto adicional de fotografías de alta resolución.
5. **Corrección:** descargar y verificar explícitamente la versión 1 y registrar el conteo real por clase en `resumen_datos.json`.
6. **Lección:** verificar tamaño, estructura de carpetas y conteo de muestras de un repositorio externo contra el artículo o la ficha antes de construir el cargador.

*Nota.* Este hallazgo se refiere a Mendeley Data; la Parte A del módulo verificó después los datos contra la versión de Zenodo (sección 4.1).

### Módulo 3

#### Hallazgo M3-1 (bibliografía): referencias "verificadas de memoria"

1. **Prompt (literal, extracto del encargo de este reporte a un asistente de IA):** «Cita fuentes reales y verificables (Goodfellow, Bengio & Courville 2016; Rumelhart, Hinton & Williams 1986; Kingma & Ba 2015; Loshchilov & Hutter 2019; Srivastava et al. 2014; Ioffe & Szegedy 2015; Prechelt 1998, etc.) — solo referencias que existan con DOI/URL que puedas dar».
2. **Respuesta de la IA:** entregó 52 referencias en APA con DOI y afirmó: «No pude abrir los enlaces desde aquí; las verifiqué de memoria y contra los docs». Entre ellas, la referencia que sostiene la discusión del Módulo 3 (sección 5.5) aparecía con el primer autor «Dacrema, M.» y se citaba como «Dacrema et al., 2019».
3. **Sospecha:** "verificar de memoria" no es verificar, y el enunciado penaliza las referencias erróneas. Decidimos contrastar cada una de las 52 con su registro.
4. **Evidencia:** el registro de Crossref del DOI 10.1145/3298689.3347058 lista como primer autor a Maurizio **Ferrari Dacrema** (apellido compuesto), con Cremonesi y Jannach, páginas 101–109. En la misma revisión, el registro de DataCite de la versión de Zenodo del conjunto del Módulo 2 tenía otro orden de autores y no confirmaba la «Versión 3» que la IA había escrito. Las otras 48 referencias coincidieron con Crossref, DataCite, arXiv, las actas (PMLR, NeurIPS, CVF, JMLR) o el Gestor Normativo de Función Pública.
5. **Corrección:** «Ferrari Dacrema, M., Cremonesi, P., & Jannach, D. (2019)», reubicada en el orden alfabético y con la cita del texto corregida; el registro de Zenodo, con el orden de autores de DataCite y sin la versión no confirmada.
6. **Lección:** una referencia generada por IA solo cuenta como verificada cuando se contrasta con el registro del DOI (Crossref o DataCite) o con la fuente primaria, no con la memoria del modelo. Los apellidos compuestos y el orden de autores son los errores más frecuentes y los más fáciles de pasar por alto.

#### Verificación adicional del Módulo 3 (origen no confirmado)

Además encontramos un error verificable en la documentación del módulo; no sabemos si el texto proviene de una IA, así que lo dejamos como verificación y no como hallazgo: el archivo `modulo3/docs/FUNDAMENTACION_MATEMATICA.md` escribe la entropía cruzada binaria sin el signo "+" entre los dos términos y define el IDCG de forma incompleta. *Evidencia (paso 4):* a partir de la verosimilitud Bernoulli $p(y\mid u,i)=\sigma(s)^{y}(1-\sigma(s))^{1-y}$, el logaritmo negativo es $-[y\log\sigma(s)+(1-y)\log(1-\sigma(s))]$ (sección 5.2), y `evaluation.py` implementa $\mathrm{IDCG@}K=\sum_{j=1}^{\min(|R_u|,K)}1/\log_2(j+1)$. *Corrección (paso 5):* las ecuaciones de la sección 5.2. *Lección (paso 6):* contrastar cada ecuación escrita con la implementación y derivarla antes de citarla.

---

## 10. Conclusiones

**Módulo 1: demanda.** Las redes no mejoran el pronóstico puntual frente al ingenuo estacional con la historia disponible (MAE de 692 frente a 628) pero sí el cuantil alto: la pérdida cuantílica baja 32 % y la cobertura del P90 queda en 0,90. Con ese cuantil, la red reduce a la mitad los vehículos-día sobrantes frente al P90 del ingenuo (28 013 frente a 54 238) con 0,7 % de pasajeros sin atender, y, con una razón de costos de 10, gana en las 30 semillas. Para el próximo mes, la operación requeriría un pico de 695 vehículos y 2 243 conductores con el pronóstico puntual y de 899 y 2 901 con el P90, y la temporada alta añadiría entre 57 y 83 vehículos por unos días. La calidad de los datos (huecos de reporte) pesó más que cualquier hiperparámetro, y las hipótesis de fin de año y de Semana Santa de 2026 no pudieron contrastarse.

**Módulo 2: conducción distractiva.** El modelo de transferencia (ResNet18) alcanza un $F_1$ macro de 0,944 ± 0,010 frente a 0,838 de la regresión logística, con las 30 semillas por encima de la referencia; la CNN desde cero (0,751 ± 0,137) no la supera y es inestable. Un umbral de 0,30 da 98,3 % de sensibilidad con unas 30 falsas alarmas por 1 000 imágenes, a combinar con una ventana de persistencia. Estas cifras provienen de particiones que no separan conductores y de un conjunto cuya procedencia es dudosa, por lo que no deben tomarse como una estimación del desempeño en la flota colombiana.

**Módulo 3: recomendación.** Con 999 usuarios, 1 000 destinos y 1 998 interacciones (densidad de 0,2 %), ningún modelo, incluida la red, se distingue de un ranking aleatorio, y los datos muestran que el perfil declarado y la popularidad no explican las calificaciones. No recomendamos desplegar un recomendador personalizado con estos datos; las conclusiones sirven para demostrar la metodología y sus límites.

**Transversales.** (1) Una referencia simple y bien elegida es difícil de superar con pocos datos, y debe incluirse siempre. (2) Con una sola semilla habríamos llegado a conclusiones distintas en los tres módulos. (3) Las comparaciones solo son justas si se explicitan el presupuesto de búsqueda y las particiones, y aun así las referencias recibieron menos ajuste que las redes. (4) La IA aceleró el trabajo y también produjo errores plausibles que solo se detectaron contrastando con conteos, derivaciones y gráficos independientes.

**Trabajo futuro.** Particionar por conductor en el Módulo 2; recolectar un ciclo anual completo y revisar el criterio de días incompletos en el Módulo 1; conseguir interacciones y conversiones reales en el Módulo 3; y completar los pendientes marcados en este reporte.

---

## 11. Notas sobre la consistencia de la documentación

Al integrar los documentos de los módulos encontramos las siguientes diferencias, que resolvimos como se indica:

- **Colapsos de la CNN (M2).** Los documentos de la Parte A y de la Parte B no coincidían: la Parte A hablaba de 3 semillas con $F_1<0{,}5$ (semillas 4, 10 y 15) y la Parte B, de 4 semillas (4, 9, 10 y 15) con $F_1$ entre 0,328 y 0,540. Con `semillas_cnn.csv`, tres semillas están por debajo de 0,5 (15, 4 y 10) y la semilla 9 queda en 0,540. Corregimos ambos documentos para que digan lo mismo: 3 colapsos y una cuarta semilla en 0,540.
- **Tablas de la Parte A del M2.** La Tabla 4 citaba `resultados/comparacion_3modelos.csv`, que no existe en el repositorio (el equivalente es `resultados/comparacion_prueba.csv`), y `resultados_parteA.md` mencionaba `figuras_parteA.py`, que tampoco existe (los scripts son `src/figuras.py` y `figuras/figuras_comparacion.py`). Corregimos las referencias en `resultados_parteA.md`.
- **Autores y fuente del conjunto del M2.** Las referencias del mismo conjunto aparecen como "Afridi, A. S." y como "Afridi, M. A. S., et al."; la Parte A verificó los datos con Zenodo y la Parte B descargó Mendeley V1. Unificamos con la forma más completa [PENDIENTE: verificar los nombres de los autores y el año de cada versión en las fuentes primarias].
- **Particiones del M1 y procedencia de ceros.** El documento de la Parte A eliminaba los despachos con cero pasajeros y con más de 60; el pipeline final los conserva. Usamos el del pipeline final.
- **Tiempos del M1.** Los documentos reportan 482 s y 309 s para las 30 semillas; en `semillas_*.csv`, la suma por partición es 480 s y 306 s (sección 6).
- **Documentación matemática del M3.** Las ecuaciones de la pérdida y del IDCG en `FUNDAMENTACION_MATEMATICA.md` son incorrectas (sección 9); el informe HTML del módulo (`reports/final_report.html`) muestra las correctas.
- **Rutas dirigidas en el cálculo de flota (M1).** `valor_pronostico.py` (Pregunta 3) dimensiona cada ruta dirigida por separado y con jornada de 8 h; `dimensionamiento.py` (Preguntas 1, 2 y 4) acopla los sentidos y usa 7 h. Reportamos ambos con su alcance.
- **Nombres de clases de vehículo (M1).** El documento de la Parte B usa "buseta" para la clase de 19 sillas; `operacion.yaml` la llama ahora `microbus_grande`. Usamos el nombre actual.

---

## Referencias

Afridi, A. S., Kafy, A., Moon, N. N., & Shakil, M. S. (2024). *Multi-Class Driver Behavior Image Dataset* (Versión 1) [Conjunto de datos]. Mendeley Data. https://doi.org/10.17632/mzb4b6dff3.1

Afridi, A. S., Kafy, A., Moon, N. N., & Shakil, M. S. (2025a). A multi-class driver behavior dataset for real-time detection and road safety enhancement. *Data in Brief, 60*, Artículo 111529. https://doi.org/10.1016/j.dib.2025.111529

Afridi, A. S., Moon, N. N., Kafy, A., & Shakil, S. (2025b). *Multi-class driver behavior image dataset* [Conjunto de datos]. Zenodo. https://doi.org/10.5281/zenodo.14908802

Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. En *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining* (pp. 2623–2631). ACM. https://doi.org/10.1145/3292500.3330701

Bergstra, J., Bardenet, R., Bengio, Y., & Kégl, B. (2011). Algorithms for hyper-parameter optimization. En *Advances in Neural Information Processing Systems 24* (pp. 2546–2554). Curran Associates.

Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. En *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)* (pp. 1724–1734). Association for Computational Linguistics. https://doi.org/10.3115/v1/D14-1179

Congreso de Colombia. (1996, 20 de diciembre). *Ley 336 de 1996, Estatuto Nacional de Transporte*. https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=346

Congreso de Colombia. (2002, 6 de agosto). *Ley 769 de 2002, Código Nacional de Tránsito Terrestre*. https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=5557

Congreso de Colombia. (2012, 17 de octubre). *Ley Estatutaria 1581 de 2012*. https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=49981

Congreso de Colombia. (2021, 15 de julio). *Ley 2101 de 2021*. https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=166506

Cybenko, G. (1989). Approximation by superpositions of a sigmoidal function. *Mathematics of Control, Signals and Systems, 2*(4), 303–314. https://doi.org/10.1007/BF02551274

Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. En *2009 IEEE Conference on Computer Vision and Pattern Recognition* (pp. 248–255). IEEE. https://doi.org/10.1109/CVPR.2009.5206848

Departamento Administrativo Nacional de Estadística. (s. f.). *División Político-Administrativa de Colombia (DIVIPOLA)* [Conjunto de datos]. DANE. https://geoportal.dane.gov.co/geovisores/territorio/consulta-divipola-division-politico-administrativa-de-colombia/ (Recuperado el 1 de diciembre de 2026)

Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.

Ferrari Dacrema, M., Cremonesi, P., & Jannach, D. (2019). Are we really making much progress? A worrying analysis of recent neural recommendation approaches. En *Proceedings of the 13th ACM Conference on Recommender Systems* (pp. 101–109). ACM. https://doi.org/10.1145/3298689.3347058

Glorot, X., Bordes, A., & Bengio, Y. (2011). Deep sparse rectifier neural networks. En *Proceedings of the 14th International Conference on Artificial Intelligence and Statistics* (Vol. 15, pp. 315–323). PMLR. https://proceedings.mlr.press/v15/glorot11a.html

Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep learning*. MIT Press. https://www.deeplearningbook.org

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. En *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 770–778). IEEE. https://doi.org/10.1109/CVPR.2016.90

He, X., Liao, L., Zhang, H., Nie, L., Hu, X., & Chua, T.-S. (2017). Neural collaborative filtering. En *Proceedings of the 26th International Conference on World Wide Web* (pp. 173–182). ACM. https://doi.org/10.1145/3038912.3052569

Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735

Hornik, K., Stinchcombe, M., & White, H. (1989). Multilayer feedforward networks are universal approximators. *Neural Networks, 2*(5), 359–366. https://doi.org/10.1016/0893-6080(89)90020-8

Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., Wang, W., Zhu, Y., Pang, R., Vasudevan, V., Le, Q. V., & Adam, H. (2019). Searching for MobileNetV3. En *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)* (pp. 1314–1324). IEEE. https://doi.org/10.1109/ICCV.2019.00140

Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting, 22*(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001

Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. En *Proceedings of the 32nd International Conference on Machine Learning* (Vol. 37, pp. 448–456). PMLR. https://proceedings.mlr.press/v37/ioffe15.html

Järvelin, K., & Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. *ACM Transactions on Information Systems, 20*(4), 422–446. https://doi.org/10.1145/582415.582418

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. En *3rd International Conference on Learning Representations (ICLR)*. https://doi.org/10.48550/arXiv.1412.6980

Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica, 46*(1), 33–50. https://doi.org/10.2307/1913643

Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix factorization techniques for recommender systems. *Computer, 42*(8), 30–37. https://doi.org/10.1109/MC.2009.263

Liu, D. C., & Nocedal, J. (1989). On the limited memory BFGS method for large scale optimization. *Mathematical Programming, 45*(1–3), 503–528. https://doi.org/10.1007/BF01589116

Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. En *5th International Conference on Learning Representations (ICLR)*. https://doi.org/10.48550/arXiv.1608.03983

Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. En *7th International Conference on Learning Representations (ICLR)*. https://doi.org/10.48550/arXiv.1711.05101

McCulloch, W. S., & Pitts, W. (1943). A logical calculus of the ideas immanent in nervous activity. *The Bulletin of Mathematical Biophysics, 5*(4), 115–133. https://doi.org/10.1007/BF02478259

Mehra, A. (s. f.). *Travel Recommendation Dataset* [Conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset

Micikevicius, P., Narang, S., Alben, J., Diamos, G., Elsen, E., Garcia, D., Ginsburg, B., Houston, M., Kuchaiev, O., Venkatesh, G., & Wu, H. (2018). Mixed precision training. En *6th International Conference on Learning Representations (ICLR)*. https://doi.org/10.48550/arXiv.1710.03740

Ministerio de Transporte. (2013, 6 de febrero). *Resolución 315 de 2013*. https://www.alcaldiabogota.gov.co/sisjur/normas/Norma1.jsp?i=51704

Pascanu, R., Mikolov, T., & Bengio, Y. (2013). On the difficulty of training recurrent neural networks. En *Proceedings of the 30th International Conference on Machine Learning* (Vol. 28, pp. 1310–1318). PMLR. https://proceedings.mlr.press/v28/pascanu13.html

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., … Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. En *Advances in Neural Information Processing Systems 32*. https://papers.neurips.cc/paper/9015-pytorch-an-imperative-style-high-performance-deep-learning-library

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html

Prechelt, L. (1998). Early stopping — but when? En G. B. Orr & K.-R. Müller (Eds.), *Neural networks: Tricks of the trade* (pp. 55–69). Springer. https://doi.org/10.1007/3-540-49430-8_3

Presidencia de la República. (2015, 26 de mayo). *Decreto 1079 de 2015, Decreto Único Reglamentario del Sector Transporte*. https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=77889

Presidente de la República. (1950, 5 de agosto). *Decreto Ley 2663 de 1950, Código Sustantivo del Trabajo*. https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=199983

Rendle, S., Krichene, W., Zhang, L., & Anderson, J. (2020). Neural collaborative filtering vs. matrix factorization revisited. En *Proceedings of the 14th ACM Conference on Recommender Systems* (pp. 240–248). ACM. https://doi.org/10.1145/3383313.3412488

Rosenblatt, F. (1958). The perceptron: A probabilistic model for information storage and organization in the brain. *Psychological Review, 65*(6), 386–408. https://doi.org/10.1037/h0042519

Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature, 323*(6088), 533–536. https://doi.org/10.1038/323533a0

Salinas, D., Flunkert, V., Gasthaus, J., & Januschowski, T. (2020). DeepAR: Probabilistic forecasting with autoregressive recurrent networks. *International Journal of Forecasting, 36*(3), 1181–1191. https://doi.org/10.1016/j.ijforecast.2019.07.001

Sarwar, B., Karypis, G., Konstan, J., & Riedl, J. (2001). Item-based collaborative filtering recommendation algorithms. En *Proceedings of the 10th International Conference on World Wide Web* (pp. 285–295). ACM. https://doi.org/10.1145/371920.372071

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. En *Proceedings of the IEEE International Conference on Computer Vision (ICCV)* (pp. 618–626). IEEE. https://doi.org/10.1109/ICCV.2017.74

Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research, 15*(56), 1929–1958. https://jmlr.org/papers/v15/srivastava14a.html

State Farm. (2016). *State Farm distracted driver detection* [Competencia]. Kaggle. https://www.kaggle.com/c/state-farm-distracted-driver-detection

Superintendencia de Transporte. (s. f.). *Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera* [Conjunto de datos]. Datos Abiertos Colombia. https://www.datos.gov.co/d/eh75-8ah6 (Recuperado el 1 de diciembre de 2026)

Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., & Wojna, Z. (2016). Rethinking the inception architecture for computer vision. En *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 2818–2826). IEEE. https://doi.org/10.1109/CVPR.2016.308

Tan, M., & Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. En *Proceedings of the 36th International Conference on Machine Learning* (Vol. 97, pp. 6105–6114). PMLR. https://proceedings.mlr.press/v97/tan19a.html

Werbos, P. J. (1990). Backpropagation through time: What it does and how to do it. *Proceedings of the IEEE, 78*(10), 1550–1560. https://doi.org/10.1109/5.58337

Yu, K., & Moyeed, R. A. (2001). Bayesian quantile regression. *Statistics & Probability Letters, 54*(4), 437–447. https://doi.org/10.1016/S0167-7152(01)00124-9
