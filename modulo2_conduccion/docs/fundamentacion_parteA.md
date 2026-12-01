# Módulo 2: Fundamentación matemática de la CNN desde cero, el modelo de referencia y la verificación de fuga

*Operaciones de la CNN desde cero (convolución, *pooling*, normalización por lotes), *softmax* y entropía cruzada, modelo de referencia (regresión logística multinomial), intervalo *bootstrap* y verificación de fuga de información.*

---

## 1. Operaciones de la CNN desde cero

La red desde cero apila $B = 4$ bloques *Conv–BN–ReLU–MaxPool*, un *pooling* promedio global y un clasificador MLP. Sea $\mathbf{X} \in \mathbb{R}^{C_{\text{in}} \times H \times W}$ la entrada de una capa.

### 1.1 Convolución

Con un núcleo $\mathbf{W} \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times k \times k}$, paso $s$ y relleno $p$, la salida en el canal $o$ y la posición $(i, j)$ es

$$Y_{o,i,j} = b_o + \sum_{c=1}^{C_{\text{in}}} \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} W_{o,c,u,v}\; X_{c,\; s\,i + u - p,\; s\,j + v - p},$$

que es una correlación cruzada, como la implementan las bibliotecas de aprendizaje profundo. El tamaño espacial de la salida es

$$H_{\text{out}} = \left\lfloor \frac{H + 2p - k}{s} \right\rfloor + 1,$$

(análogo para el ancho). Con $k = 3$, $p = 1$ y $s = 1$ se conserva el tamaño, y la reducción espacial queda a cargo del *pooling*. El número de parámetros de la capa es $C_{\text{out}}\,C_{\text{in}}\,k^2$, más $C_{\text{out}}$ sesgos si se usan.

Cada convolución de la red **no usa sesgo** ($b_o = 0$): la normalización por lotes que la sigue resta la media del canal, de modo que un sesgo constante sería absorbido y sería redundante con el parámetro $\beta$ de la Sección 1.3. La función de activación es

$$\mathrm{ReLU}(x) = \max(0, x), \qquad \frac{d\,\mathrm{ReLU}}{dx} = \mathbb{I}\{x > 0\}.$$

### 1.2 *Pooling*

**Máximo $2\times 2$ con paso 2.** Para cada canal $c$:

$$Y_{c,i,j} = \max_{0 \le u,\, v \le 1} X_{c,\; 2i + u,\; 2j + v}.$$

No tiene parámetros, reduce a la mitad cada dimensión espacial y en la retropropagación el gradiente pasa solo a la posición del máximo ($\partial Y_{c,i,j} / \partial X_{c,i',j'} = 1$ si $(i', j')$ es el argmax de la ventana, y $0$ en las demás). Con entrada de $224\times 224$, las resoluciones tras los cuatro bloques son $112, 56, 28$ y $14$.

**Promedio global.** Tras el último bloque, $\mathbf{X} \in \mathbb{R}^{192 \times 14 \times 14}$ se resume en un vector de 192 valores:

$$z_c = \frac{1}{H W} \sum_{i=1}^{H} \sum_{j=1}^{W} X_{c,i,j}, \qquad \frac{\partial z_c}{\partial X_{c,i,j}} = \frac{1}{H W}.$$

### 1.3 Normalización por lotes

Sea $\mathcal{B} = \{x_1, \dots, x_m\}$ el conjunto de valores de un canal en un mini-lote (en una convolución, $m$ recorre el lote, el alto y el ancho). Se calculan

$$\mu_{\mathcal{B}} = \frac{1}{m}\sum_{i=1}^{m} x_i, \qquad \sigma_{\mathcal{B}}^2 = \frac{1}{m}\sum_{i=1}^{m}(x_i - \mu_{\mathcal{B}})^2,$$

$$\hat{x}_i = \frac{x_i - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}}, \qquad y_i = \gamma\,\hat{x}_i + \beta,$$

donde $\gamma$ y $\beta$ son parámetros aprendidos por canal (Ioffe y Szegedy, 2015); por eso un bloque con $C$ canales aporta $2C$ parámetros. Durante el entrenamiento se usan las estadísticas del lote y se mantienen promedios móviles

$$\mu_{\text{mov}} \leftarrow (1 - \rho)\,\mu_{\text{mov}} + \rho\,\mu_{\mathcal{B}}, \qquad \sigma^2_{\text{mov}} \leftarrow (1 - \rho)\,\sigma^2_{\text{mov}} + \rho\,\sigma^2_{\mathcal{B}},$$

con $\rho = 0{,}1$ por defecto; en validación y prueba se usan $\mu_{\text{mov}}$ y $\sigma^2_{\text{mov}}$. Cuando las estadísticas acumuladas aún no reflejan las de los datos, como ocurre en las primeras épocas, el comportamiento en evaluación difiere del de entrenamiento y la validación puede volverse ruidosa. Esta es una hipótesis compatible con el F1 de validación errático de las primeras épocas de la CNN (véase `resultados_parteA.md`, Sección 5), no una causa demostrada.

### 1.4 Conteo de parámetros entrenables

Con canales $C_0 = 3$, $C_1 = 24$, $C_2 = 48$, $C_3 = 96$, $C_4 = 192$, un clasificador $192 \to 96 \to 5$ y convoluciones sin sesgo:

$$P = \sum_{b=1}^{4}\big(9\,C_{b-1}\,C_b + 2\,C_b\big) + (192 \cdot 96 + 96) + (96 \cdot 5 + 5).$$

| Capa | Cálculo | Parámetros |
|---|---|---|
| Bloque 1 (Conv $3\to 24$ + BN) | $3\cdot 24\cdot 9 + 2\cdot 24$ | 696 |
| Bloque 2 (Conv $24\to 48$ + BN) | $24\cdot 48\cdot 9 + 2\cdot 48$ | 10.464 |
| Bloque 3 (Conv $48\to 96$ + BN) | $48\cdot 96\cdot 9 + 2\cdot 96$ | 41.664 |
| Bloque 4 (Conv $96\to 192$ + BN) | $96\cdot 192\cdot 9 + 2\cdot 192$ | 166.272 |
| Linear $192\to 96$ | $192\cdot 96 + 96$ | 18.528 |
| Linear $96\to 5$ | $96\cdot 5 + 5$ | 485 |
| **Total** | | **238.109** |

---

## 2. Función *softmax* y entropía cruzada desde la verosimilitud multinomial

Para una imagen $\mathbf{x}$ con *logits* $\mathbf{z} = f(\mathbf{x}) \in \mathbb{R}^{C}$ ($C = 5$ clases), la función *softmax* define

$$p_k = P(y = k \mid \mathbf{x}) = \frac{\exp(z_k)}{\sum_{j=1}^{C} \exp(z_j)}, \qquad p_k > 0, \quad \sum_{k=1}^{C} p_k = 1.$$

Si la etiqueta se codifica como $\mathbf{y} \in \{0,1\}^C$ con $\sum_k y_k = 1$, su probabilidad es multinomial con un solo ensayo:

$$P(\mathbf{y} \mid \mathbf{x}) = \prod_{k=1}^{C} p_k^{\,y_k}.$$

Con $N$ imágenes independientes, la verosimilitud es $\mathcal{L}(\boldsymbol{\theta}) = \prod_{i=1}^{N} \prod_{k=1}^{C} p_{ik}^{\,y_{ik}}$. Maximizarla equivale a minimizar la log-verosimilitud negativa promedio, que es la **entropía cruzada**:

$$\ell(\boldsymbol{\theta}) = -\frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{C} y_{ik}\,\log p_{ik}.$$

**Gradiente respecto a los *logits*.** Si la clase verdadera de una imagen es $c$, entonces $\ell = -\log p_c = -z_c + \log \sum_{j} e^{z_j}$ y

$$\frac{\partial \ell}{\partial z_k} = -\mathbb{I}\{k = c\} + \frac{e^{z_k}}{\sum_j e^{z_j}} = p_k - y_k.$$

El gradiente es la diferencia entre la probabilidad predicha y la etiqueta, y es el punto de partida de la retropropagación. Por estabilidad numérica, $\log \sum_j e^{z_j}$ se calcula restando $\max_j z_j$ a todos los *logits*. La CNN desde cero se entrenó con $\varepsilon = 0$ (sin suavizado de etiquetas), por lo que su pérdida es exactamente esta entropía cruzada. El caso con suavizado, usado por el modelo de transferencia, se formula en la Sección 1.2 de [`fundamentacion_parteB.md`](fundamentacion_parteB.md).

---

## 3. Modelo de referencia: regresión logística multinomial

Sea $\boldsymbol{\phi}(\mathbf{x}) \in \mathbb{R}^{512}$ el vector de características de una ResNet18 preentrenada en ImageNet y **congelada** (sus parámetros no se actualizan), y $\tilde{\boldsymbol{\phi}}$ su versión estandarizada con la media y la desviación estándar de **entrenamiento**:

$$\tilde{\phi}_j = \frac{\phi_j - \bar{\phi}_j^{\,\text{train}}}{s_j^{\,\text{train}}}.$$

El modelo es el de la Sección 2 con *logits* lineales, $\mathbf{z} = \mathbf{W}\tilde{\boldsymbol{\phi}} + \mathbf{b}$, $\mathbf{W} \in \mathbb{R}^{5 \times 512}$, y se ajusta minimizando la entropía cruzada con penalización $L_2$ (formulación de scikit-learn, Pedregosa et al., 2011):

$$\min_{\mathbf{W}, \mathbf{b}} \;\; \frac{1}{2}\|\mathbf{W}\|_F^2 + C_{\text{reg}} \sum_{i=1}^{N} \Big(-\log p_{i, c_i}\Big),$$

donde $C_{\text{reg}}$ es el inverso de la fuerza de regularización (el sesgo no se penaliza). Su gradiente por fila es

$$\nabla_{\mathbf{w}_k} = \mathbf{w}_k + C_{\text{reg}} \sum_{i=1}^{N} (p_{ik} - y_{ik})\,\tilde{\boldsymbol{\phi}}_i.$$

El problema es **convexo y estrictamente convexo en $\mathbf{W}$** por el término $L_2$, así que tiene un único mínimo, que se resuelve con L-BFGS (Liu y Nocedal, 1989). Como el mínimo es único y las características son fijas, el ajuste es determinista: 30 semillas producirían el mismo modelo (desviación entre semillas igual a cero). El número de parámetros entrenables es $5 \cdot 512 + 5 = 2.565$. El valor de $C_{\text{reg}}$ se elige entre $\{10^{-4}, 10^{-3}, \dots, 10^{2}\}$ maximizando el $F_{1,\text{macro}}$ en **validación**.

---

## 4. Intervalo *bootstrap* del $F_{1,\text{macro}}$

Como la referencia es determinista, su incertidumbre se mide sobre las imágenes de prueba (no sobre las semillas). Sea $\mathcal{S} = \{(y_i, \hat{y}_i)\}_{i=1}^{n}$ el conjunto de $n = 1092$ pares real–predicho y $\hat{\vartheta} = F_{1,\text{macro}}(\mathcal{S})$. Para $b = 1, \dots, B$ ($B = 1000$) se remuestrea $\mathcal{S}$ con reemplazo, obteniendo $\mathcal{S}^{*b}$, y se calcula $\hat{\vartheta}^{*b} = F_{1,\text{macro}}(\mathcal{S}^{*b})$. El intervalo del 95 % por el método de percentiles es

$$\Big[\,\hat{\vartheta}^{*}_{(0{,}025)},\; \hat{\vartheta}^{*}_{(0{,}975)}\,\Big],$$

donde $\hat{\vartheta}^{*}_{(q)}$ es el cuantil $q$ de $\{\hat{\vartheta}^{*b}\}$ (Efron y Tibshirani, 1993). Este intervalo refleja la variabilidad por la muestra de prueba y **no es comparable** con la desviación estándar entre semillas de las redes, que refleja la variabilidad del entrenamiento. Las definiciones de $F_{1,c}$ y $F_{1,\text{macro}}$ están en la Sección 3.1 de [`fundamentacion_parteB.md`](fundamentacion_parteB.md).

---

## 5. Verificación de fuga de información

### 5.1 Agrupamiento por *dHash*

Cada imagen se convierte a escala de grises y se redimensiona a $9 \times 8$ píxeles, con valores $g_{r,c}$. El *dHash* es el vector de 64 bits

$$h_{r,c} = \mathbb{I}\{\, g_{r,c+1} > g_{r,c} \,\}, \qquad r = 1,\dots,8,\; c = 1,\dots,8,$$

y la distancia entre dos imágenes es la distancia de Hamming $d_H(h, h') = \sum_{b=1}^{64} \mathbb{I}\{h_b \neq h'_b\}$. Se construye un grafo cuyos nodos son las imágenes y cuyas aristas unen pares con el mismo SHA-256 o con $d_H \le 2$; los **componentes conexos** (Union-Find) son los clústeres, y cada clúster completo se asigna a una sola partición. Como la relación "ser vecino" no es transitiva, un componente conexo puede enlazar por cadenas imágenes que no son parecidas entre sí; esto explica clústeres grandes (hasta 126 imágenes) y algunos clústeres con etiquetas mezcladas (79).

El SHA-256 no puede fallar como verificación, porque las imágenes con el mismo SHA-256 ya pertenecen al mismo clúster; y el *dHash* no es invariante a volteos, rotaciones ni recortes. Por eso se añade una verificación independiente.

### 5.2 Similitud coseno con características centradas

Las características de una ResNet tras ReLU y promedio global son no negativas, así que el coseno entre dos vectores cualesquiera es alto y no discrimina. Se **centran** con la media de entrenamiento $\bar{\boldsymbol{\phi}}$ antes de normalizar:

$$\tilde{\boldsymbol{\phi}}(\mathbf{x}) = \boldsymbol{\phi}(\mathbf{x}) - \bar{\boldsymbol{\phi}}, \qquad s(\mathbf{x}, \mathbf{x}') = \frac{\tilde{\boldsymbol{\phi}}(\mathbf{x})^\top \tilde{\boldsymbol{\phi}}(\mathbf{x}')}{\|\tilde{\boldsymbol{\phi}}(\mathbf{x})\|\,\|\tilde{\boldsymbol{\phi}}(\mathbf{x}')\|} \in [-1, 1].$$

Para una imagen de consulta $\mathbf{q}$ de validación o prueba, la similitud con su vecino más cercano en entrenamiento, considerando también su espejo horizontal $\mathbf{q}^{\leftrightarrow}$, es

$$s^{*}(\mathbf{q}) = \max_{\mathbf{x} \in \mathcal{D}_{\text{train}}} \max\Big\{\, s(\mathbf{q}, \mathbf{x}),\; s(\mathbf{q}^{\leftrightarrow}, \mathbf{x}) \,\Big\}.$$

La imagen se marca como sospechosa si $s^{*}(\mathbf{q}) \ge \tau$, y la proporción de sospechosas en una partición $\mathcal{P}$ es

$$\hat{\pi}_\tau(\mathcal{P}) = \frac{1}{|\mathcal{P}|} \sum_{\mathbf{q} \in \mathcal{P}} \mathbb{I}\{\, s^{*}(\mathbf{q}) \ge \tau \,\}.$$

Para interpretar $\hat{\pi}_\tau$ se calcula la misma cantidad como referencia para las imágenes de entrenamiento con su vecino más cercano de **otro clúster**, y la distribución de $s$ en pares al azar (mediana observada $\approx -0{,}02$) y en pares del mismo clúster (copias conocidas).

### 5.3 Sensibilidad de las métricas

Sea $\mathcal{S}_\tau$ el conjunto de imágenes de prueba sospechosas. Las métricas se recalculan sin ellas:

$$F_{1,\text{macro}}^{(-\mathcal{S}_\tau)} = F_{1,\text{macro}}\big(\{(y_i, \hat{y}_i)\}_{i \notin \mathcal{S}_\tau}\big), \qquad \Delta = F_{1,\text{macro}} - F_{1,\text{macro}}^{(-\mathcal{S}_\tau)}.$$

Un $\Delta$ cercano a cero indica que las imágenes parecidas a entrenamiento no explican el desempeño. Como el modelo de referencia usa los mismos *embeddings* con los que se detectan las imágenes parecidas, esta comprobación es en parte circular y debe repetirse con las predicciones de las redes.

---

## Referencias (APA 7)

Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.

Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. En *Proceedings of the 32nd International Conference on Machine Learning* (Vol. 37, pp. 448–456). PMLR.

Liu, D. C., & Nocedal, J. (1989). On the limited memory BFGS method for large scale optimization. *Mathematical Programming, 45*(1–3), 503–528. https://doi.org/10.1007/BF01589116

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
