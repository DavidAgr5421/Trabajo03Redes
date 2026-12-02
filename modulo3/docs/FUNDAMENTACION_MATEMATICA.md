# Fundamentación matemática

## 1. Matriz de interacciones

Sea \(U\) el conjunto de 999 usuarios, \(I\) el conjunto de 1000 destinos y
\(R\in \mathbb{R}^{|U|\times|I|}\) la matriz donde cada entrada combina
una interacción review o historial. El universo evaluado contiene 1998 pares
usuario-destino únicos. Con `combined_pairs` se define:

\[
\rho = \frac{|U-D|}{|U||I|},
\]

donde \(U-D\) son pares únicos. El valor observado es 0.002 y la sparsity es
0.998.

Un positivo top-K es una pareja del test cuyo rating sea al menos 4.

## 2. Popularidad

Para el destino \(i\):

\[
p_i = 0.7 C_i + 0.3 \bar r_i,
\]

donde \(C_i\) es el número de interacciones de entrenamiento y
\(\bar r_i\) su rating medio de entrenamiento. El modelo implementado reordena
los destinos por \(p_i\).

## 3. Item-KNN

Cada destino se representa por el vector de ratings de interacción:

\[
\operatorname{sim}(i,j)=
\frac{x_i^\top x_j}{\|x_i\|\|x_j\|}.
\]

La predicción usa la media ponderada por vecinos observados por el usuario:

\[
\hat r_{u,i}
=
\frac{\sum_{j\in N_u(i)} |\operatorname{sim}(i,j)|r_{u,j}}
{\sum_{j\in N_u(i)}|\operatorname{sim}(i,j)|}.
\]

El parámetro \(k=30\) limita vecinos.

## 4. Factorización de matrices

Con \(M\) centrada por usuario:

\[
M \approx U_k \Sigma_k V_k^\top.
\]

El proyecto usa SVD truncada con 20 factores y devuelve:

\[
\hat r_{u,i}= \mu_u +(U_k\Sigma_kV_k^\top)_{u,i}.
\]

## 5. Content-NCF

El modelo utiliza:

\[
e_u=E_u(u),\quad e_i=E_i(i),
\]

\[
c_u=\operatorname{ReLU}(W_uc_u+b_u),\quad
c_i=\operatorname{ReLU}(W_ic_i+b_i).
\]

La entrada del MLP es:

\[
z=[e_u,c_u,e_i,c_i].
\]

El logit se obtiene con:

\[
s_{ui}= \operatorname{MLP}(z).
\]

La probabilidad observada es:

\[
p(y=1\mid u,i)=\sigma(s_{ui})
=\frac{1}{1+e^{-s_{ui}}}.
\]

## 6. Función de pérdida

Para \(y_{ui}\in\{0,1\}\), la verosimilitud se escribe:

\[
p(y_{ui}\mid u,i)=\sigma(s_{ui})^{y_{ui}}
(1-\sigma(s_{ui}))^{1-y_{ui}}.
\]

La entropía cruzada binaria es:

\[
\mathcal L
=-\frac{1}{|\mathcal D|}\sum_{(u,i)\in\mathcal D}\left[y_{ui}\log\sigma(s_{ui})
+(1-y_{ui})\log(1-\sigma(s_{ui}))\right],
\]

donde \(\mathcal D\) es el conjunto de ejemplos de entrenamiento (positivos y
negativos). `BCEWithLogitsLoss` usa por defecto la media sobre los ejemplos
(`reduction='mean'`), por eso aparece el factor \(1/|\mathcal D|\); la versión
con suma solo difiere en una constante.

`BCEWithLogitsLoss` aplica algebraicamente esta pérdida con el logit, evitando
la evaluación numéricamente inestable de una sigmoide separada.

## 7. Muestreo de negativos

Un positivo es una interacción de entrenamiento con rating >=4. Las interacciones
de entrenamiento con ratings menores se consideran ejemplos neutrales/negativos
para el etiquetado binario actual. Los negativos se muestrean sin reemplazo entre
destinos que no aparecen en el conjunto observado train, val ni test para el
usuario. Se usan 4 negativos por usuario siempre que existan candidatos.

La restricción test es crítica: una interacción positiva de test no puede ser
elegible como negativo.

## 8. Métricas

Para reales relevantes \(R_u\) y ranking \(\pi_u(K)\):

\[
\text{Precision}@K=
\frac{|R_u\cap\pi_u(K)|}{K},
\]

\[
\text{Recall}@K=
\frac{|R_u\cap\pi_u(K)|}{|R_u|},
\]

\[
\text{DCG}@K=\sum_{j=1}^{K}\frac{\mathbf 1[\pi_u(j)\in R_u]}{\log_2(j+1)},
\]

\[
\text{IDCG}@K=\sum_{j=1}^{\min(|R_u|,K)}\frac{1}{\log_2(j+1)},
\qquad
\text{NDCG}@K=\frac{\text{DCG}@K}{\text{IDCG}@K},
\]

con \(\text{NDCG}@K=0\) cuando \(\text{IDCG}@K=0\) (usuario sin relevantes). El
IDCG es el DCG del ranking ideal, que coloca los \(\min(|R_u|,K)\) elementos
relevantes en las primeras posiciones (Järvelin & Kekäläinen, 2002).

La implementación usa relevancia binaria.

La cobertura es:

\[
\text{Coverage}@K =
\frac{|\bigcup_u\pi_u(K)|}{|I|}.
\]

Fe de erratas: en la entropía cruzada binaria (Sección 6) faltaba el signo "+" entre los dos términos y se agregó el promedio \(1/|\mathcal D|\) que implementa `BCEWithLogitsLoss` (reducción por defecto `mean`); en la Sección 8 el denominador del NDCG estaba escrito de forma incompleta y se definió IDCG@K = suma de 1/log2(j+1) para j = 1..min(|R_u|,K), igual que en `src/evaluation.py` y que Järvelin y Kekäläinen (2002). Se eliminó además una fórmula de cobertura repetida.
