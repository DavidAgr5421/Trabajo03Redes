# Módulo 2 — Parte B: Fundamentación Matemática

*Integrante 4: Transfer Learning, Aumento de Datos, Métricas de Clasificación, Interpretabilidad (Grad-CAM) y Política de Alertas.*

---

## 1. Formulación del Ajuste Fino (*Transfer Learning*)

Sea $\mathcal{D}_S = \{(\mathbf{x}_i^{(S)}, y_i^{(S)})\}_{i=1}^{N_S}$ el dominio fuente (ImageNet-1K, $C_S = 1000$ clases, $\sim 1{,}28\times 10^6$ imágenes) y $\mathcal{D}_T = \{(\mathbf{x}_j^{(T)}, y_j^{(T)})\}_{j=1}^{N_T}$ el dominio objetivo (*Multi-Class Driver Behavior Image Dataset*, $C_T = 5$ clases).

Una red convolucional preentrenada se descompone en un extractor de características parametrizado por $\boldsymbol{\theta}_{\text{bb}}$ y una cabeza de clasificación reemplazada por una nueva cabeza MLP $\boldsymbol{\theta}_{\text{head}}$:

$$f(\mathbf{x}; \boldsymbol{\theta}_{\text{bb}}, \boldsymbol{\theta}_{\text{head}}) = g_{\boldsymbol{\theta}_{\text{head}}}\big(\phi_{\boldsymbol{\theta}_{\text{bb}}}(\mathbf{x})\big) \in \mathbb{R}^{C_T},$$

donde $\phi_{\boldsymbol{\theta}_{\text{bb}}}(\mathbf{x}) \in \mathbb{R}^{d}$ es el vector de características tras el *Global Average Pooling*.

### 1.1 Descongelamiento parcial y tasas de aprendizaje diferenciales

Los bloques iniciales del *backbone* capturan filtros de bajo nivel (bordes, texturas, gradientes de iluminación) altamente transferibles, mientras que los bloques profundos codifican semántica específica. Por ello, los parámetros del *backbone* se particionan en $\boldsymbol{\theta}_{\text{bb}} = [\boldsymbol{\theta}_{\text{bb}}^{\text{congelado}},\, \boldsymbol{\theta}_{\text{bb}}^{\text{activo}}]$ según el hiperparámetro `unfreeze_blocks`:

$$\boldsymbol{\theta}_{\text{bb}}^{\text{congelado}} \text{ permanece fijo } (\nabla_{\boldsymbol{\theta}_{\text{bb}}^{\text{congelado}}}\mathcal{L} = \mathbf{0}),$$

mientras que los parámetros activos se actualizan mediante **AdamW** (Loshchilov y Hutter, 2019) con **tasas de aprendizaje diferenciales** ($\eta_{\text{bb}} \ll \eta_{\text{head}}$) para evitar el olvido catastrófico de las representaciones preentrenadas:

$$\boldsymbol{\theta}_{\text{bb}}^{\text{activo}} \leftarrow (1 - \eta_{\text{bb}}\lambda_{\text{wd}})\,\boldsymbol{\theta}_{\text{bb}}^{\text{activo}} - \eta_{\text{bb}}\,\frac{\hat{\mathbf{m}}_{\text{bb}}}{\sqrt{\hat{\mathbf{v}}_{\text{bb}}} + \epsilon},$$

$$\boldsymbol{\theta}_{\text{head}} \leftarrow (1 - \eta_{\text{head}}\lambda_{\text{wd}})\,\boldsymbol{\theta}_{\text{head}} - \eta_{\text{head}}\,\frac{\hat{\mathbf{m}}_{\text{head}}}{\sqrt{\hat{\mathbf{v}}_{\text{head}}} + \epsilon}.$$

La tasa de aprendizaje sigue un decaimiento coseno hasta el final de las épocas $T_{\max}$:

$$\eta_t = \frac{1}{2}\eta_0\left(1 + \cos\left(\frac{\pi t}{T_{\max}}\right)\right).$$

### 1.2 Función de pérdida con *Label Smoothing*

Para evitar sobreconfianza en los *logits* y mejorar la calibración de probabilidades (útil para el umbral de alerta), se emplea entropía cruzada categórica con suavizado de etiquetas $\varepsilon \in [0, 0{,}1]$ (Szegedy et al., 2016):

$$y_c^{\text{LS}} = (1 - \varepsilon)\,\mathbb{I}\{c = y\} + \frac{\varepsilon}{C_T}, \qquad \mathcal{L}_{\text{CE-LS}}(\mathbf{z}, y) = -\sum_{c=1}^{C_T} y_c^{\text{LS}} \log\left(\frac{\exp(z_c)}{\sum_{k=1}^{C_T}\exp(z_k)}\right).$$

---

## 2. Transformaciones de Aumento de Datos

Sea $\mathbf{I} \in [0, 1]^{H \times W \times 3}$ una imagen de entrada. Durante el entrenamiento se aplica una composición estocástica $\mathcal{T}(\mathbf{I}) = (T_{\text{norm}} \circ T_{\text{color}} \circ T_{\text{rot}} \circ T_{\text{crop}})(\mathbf{I})$:

1. **Recorte aleatorio con reescalado (*RandomResizedCrop*)**: extrae una subregión de área $s \cdot H W$ con $s \sim \mathcal{U}(s_{\min}, 1{,}0)$ y razón de aspecto $r \sim \mathcal{U}(0{,}9, 1{,}1)$, interpolándola bilinealmente a $224 \times 224$ píxeles. Simula variaciones de distancia y encuadre de la cámara en cabina.
2. **Rotación afín (*RandomRotation*)**: rota la imagen alrededor de su centro un ángulo $\alpha \sim \mathcal{U}(-\alpha_{\max}, +\alpha_{\max})$ (con $\alpha_{\max} \in \{8^\circ, 12^\circ, 15^\circ\}$):
   $$\begin{bmatrix} u' \\ v' \end{bmatrix} = \begin{bmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{bmatrix} \begin{bmatrix} u - u_0 \\ v - v_0 \end{bmatrix} + \begin{bmatrix} u_0 \\ v_0 \end{bmatrix}.$$
3. **Volteo horizontal opcional (*RandomHorizontalFlip*)**: reflexión especular $\mathbf{I}'(u, v) = \mathbf{I}(u, W - 1 - v)$ con probabilidad $p$ (solo en el régimen `strong`, $p = 0{,}3$, dado que en cabina la posición del volante tiene asimetría derecha/izquierda).
4. **Perturbación fotométrica (*ColorJitter*)**: ajusta brillo $b \sim \mathcal{U}(1-\delta_b, 1+\delta_b)$, contraste $c \sim \mathcal{U}(1-\delta_c, 1+\delta_c)$ y saturación:
   $$\mathbf{I}_{\text{brillo}} = \mathrm{clip}(b\cdot \mathbf{I}, 0, 1), \qquad \mathbf{I}_{\text{contraste}} = \mathrm{clip}\big(c\cdot(\mathbf{I} - \bar{\mathbf{I}}) + \bar{\mathbf{I}}, 0, 1\big).$$
   Simula cambios de iluminación en carretera (sol directo, túneles, conducción nocturna).
5. **Normalización ImageNet**: estandariza cada canal $k \in \{R, G, B\}$ con $\mu_k = (0{,}485, 0{,}456, 0{,}406)$ y $\sigma_k = (0{,}229, 0{,}224, 0{,}225)$:
   $$\tilde{I}_k = \frac{I_k - \mu_k}{\sigma_k}.$$

En validación y prueba se aplica únicamente redimensionamiento determinista a $224 \times 224$ y normalización ImageNet.

---

## 3. Métricas de Clasificación y Política de Alertas

### 3.1 Métricas multiclase

Sea $\mathbf{M} \in \mathbb{N}_0^{C \times C}$ la **matriz de confusión**, donde $M_{ij}$ es el número de imágenes de clase real $i$ predichas como clase $j$. Para cada clase $c \in \{1, \dots, C\}$:

$$\mathrm{TP}_c = M_{cc}, \qquad \mathrm{FP}_c = \sum_{i \neq c} M_{ic}, \qquad \mathrm{FN}_c = \sum_{j \neq c} M_{cj}.$$

- **Exactitud (*Accuracy*)**:
  $$\mathrm{Acc} = \frac{\sum_{c=1}^{C} \mathrm{TP}_c}{\sum_{i=1}^{C}\sum_{j=1}^{C} M_{ij}}.$$
- **Precisión y Sensibilidad (*Recall*) por clase**:
  $$\mathrm{Prec}_c = \frac{\mathrm{TP}_c}{\mathrm{TP}_c + \mathrm{FP}_c}, \qquad \mathrm{Sens}_c = \frac{\mathrm{TP}_c}{\mathrm{TP}_c + \mathrm{FN}_c}.$$
- **Puntaje $F_1$ por clase y $F_1$ macro**:
  $$F_{1,c} = \frac{2\,\mathrm{Prec}_c\,\mathrm{Sens}_c}{\mathrm{Prec}_c + \mathrm{Sens}_c}, \qquad F_{1,\text{macro}} = \frac{1}{C}\sum_{c=1}^{C} F_{1,c}.$$

### 3.2 Métricas operativas de la política de alertas (Pregunta 1)

Sea $\mathcal{A} = \{\text{Texting on Phone},\, \text{Talking on the Phone},\, \text{Other}\}$ el subconjunto de clases **con alerta**, y $\mathcal{A}^c = \{\text{Safe Driving},\, \text{Turning}\}$ el subconjunto **sin alerta**. La probabilidad agregada de distracción es:

$$P(\text{alerta} \mid \mathbf{x}) = \sum_{c \in \mathcal{A}} P(y = c \mid \mathbf{x}),$$

y se emite alerta si $P(\text{alerta} \mid \mathbf{x}) \ge \theta$. Para un conjunto de $N$ imágenes de prueba, las tasas por cada 1.000 imágenes son:

$$\mathrm{FA}_{1000}(\theta) = 1000 \cdot \frac{\mathrm{FP}(\theta)}{N}, \qquad \mathrm{ND}_{1000}(\theta) = 1000 \cdot \frac{\mathrm{FN}(\theta)}{N},$$

donde $\mathrm{FP}(\theta)$ son las falsas alarmas (clase real $\in \mathcal{A}^c$, alerta emitida) y $\mathrm{FN}(\theta)$ son las distracciones no detectadas (clase real $\in \mathcal{A}$, sin alerta). El umbral óptimo $\theta^\ast$ minimiza el costo esperado por 1.000 imágenes dada la razón de costos $r = c_{\mathrm{FN}} / c_{\mathrm{FP}}$:

$$\theta^\ast(r) = \arg\min_{\theta} \Big[\mathrm{FA}_{1000}(\theta) + r\,\mathrm{ND}_{1000}(\theta)\Big].$$

---

## 4. Interpretabilidad mediante Grad-CAM

*Gradient-weighted Class Activation Mapping* (**Grad-CAM**; Selvaraju et al., 2017) explica las decisiones de cualquier red convolucional sin modificar su arquitectura ni reentrenarla. Sea $A^k \in \mathbb{R}^{u \times v}$ el $k$-ésimo mapa de activación de la última capa convolucional del *backbone* y $y^c$ el *logit* (antes de *softmax*) correspondiente a la clase $c$.

1. **Importancia de cada mapa de características**: se calcula el promedio espacial global del gradiente del *logit* $y^c$ respecto a las activaciones $A^k$:
   $$\alpha_k^c = \frac{1}{u \cdot v} \sum_{i=1}^{u} \sum_{j=1}^{v} \frac{\partial y^c}{\partial A_{ij}^k}.$$
2. **Combinación lineal rectificada**: se ponderan los mapas de activación por $\alpha_k^c$ y se aplica la función $\mathrm{ReLU}$ para conservar únicamente las regiones con contribución **positiva** hacia la clase $c$:
   $$L_{\text{Grad-CAM}}^c = \mathrm{ReLU}\!\left(\sum_{k} \alpha_k^c A^k\right) \in \mathbb{R}_{\ge 0}^{u \times v}.$$
3. **Sobremuestreo**: $L_{\text{Grad-CAM}}^c$ se interpola bilinealmente a la resolución de entrada ($224 \times 224$) y se normaliza en $[0, 1]$ para superponerlo sobre la imagen original.

---

## Referencias (APA 7)

Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. En *7th International Conference on Learning Representations (ICLR)*. https://doi.org/10.48550/arXiv.1711.05101

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. En *Proceedings of the IEEE International Conference on Computer Vision (ICCV)* (pp. 618–626). IEEE. https://doi.org/10.1109/ICCV.2017.74

Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., & Wojna, Z. (2016). Rethinking the inception architecture for computer vision. En *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 2818–2826). IEEE. https://doi.org/10.1109/CVPR.2016.308
