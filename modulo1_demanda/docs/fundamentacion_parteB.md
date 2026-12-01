# Módulo 1 — Parte B: fundamentación matemática

Notación: $y_{r,t}\in\{0,1,2,\dots\}$ es el número de pasajeros de la ruta $r$ el día $t$.
En el origen $T$ se pronostica $y_{r,T+h}$ para $h=1,\dots,H$ con $H=30$, usando solo la
información disponible en $T$: los $L$ días pasados $y_{r,T-L+1:T}$ y las variables de calendario
$\mathbf{c}_{T+h}$ (festivos, puentes, Semana Santa, día de la semana, vacaciones escolares), que se
conocen con antelación.

## 1. Arquitecturas

### 1.1 Perceptrón multicapa con ventana de rezagos

Entrada aplanada
$\mathbf{x}=\big[\tilde y_{T-L+1},\dots,\tilde y_{T},\ m_{T-L+1},\dots,m_T,\ \mathbf{c}_{T-L+1:T},\ \mathbf{c}_{T+1:T+H},\ \mathbf{e}_r\big]$,
con $\tilde y_t=\log(1+y_t/s_r)$ ($s_r$: media de entrenamiento de la ruta), $m_t$ bandera de dato
faltante imputado y $\mathbf{e}_r\in\mathbb{R}^{d_e}$ el *embedding* aprendido de la ruta.

$$\mathbf{h}^{(0)}=\mathbf{x},\qquad \mathbf{h}^{(\ell)}=\mathrm{Dropout}\big(\mathrm{ReLU}(\mathbf{W}^{(\ell)}\mathbf{h}^{(\ell-1)}+\mathbf{b}^{(\ell)})\big),\quad \ell=1,\dots,K$$
$$[\mathbf{a},\mathbf{c}]=\mathbf{W}^{(K+1)}\mathbf{h}^{(K)}+\mathbf{b}^{(K+1)}\in\mathbb{R}^{2H}.$$

### 1.2 LSTM (Hochreiter y Schmidhuber, 1997)

Para cada paso $t$ de la ventana, con entrada $\mathbf{x}_t=[\tilde y_t,m_t,\mathbf{c}_t]$:

$$
\begin{aligned}
\mathbf{f}_t&=\sigma(\mathbf{W}_f\mathbf{x}_t+\mathbf{U}_f\mathbf{h}_{t-1}+\mathbf{b}_f) &&\text{(olvido)}\\
\mathbf{i}_t&=\sigma(\mathbf{W}_i\mathbf{x}_t+\mathbf{U}_i\mathbf{h}_{t-1}+\mathbf{b}_i) &&\text{(entrada)}\\
\mathbf{o}_t&=\sigma(\mathbf{W}_o\mathbf{x}_t+\mathbf{U}_o\mathbf{h}_{t-1}+\mathbf{b}_o) &&\text{(salida)}\\
\tilde{\mathbf{c}}_t&=\tanh(\mathbf{W}_c\mathbf{x}_t+\mathbf{U}_c\mathbf{h}_{t-1}+\mathbf{b}_c)\\
\mathbf{c}_t&=\mathbf{f}_t\odot\mathbf{c}_{t-1}+\mathbf{i}_t\odot\tilde{\mathbf{c}}_t\\
\mathbf{h}_t&=\mathbf{o}_t\odot\tanh(\mathbf{c}_t)
\end{aligned}
$$

### 1.3 GRU (Cho et al., 2014)

$$
\begin{aligned}
\mathbf{z}_t&=\sigma(\mathbf{W}_z\mathbf{x}_t+\mathbf{U}_z\mathbf{h}_{t-1}+\mathbf{b}_z) &&\text{(actualización)}\\
\mathbf{r}_t&=\sigma(\mathbf{W}_r\mathbf{x}_t+\mathbf{U}_r\mathbf{h}_{t-1}+\mathbf{b}_r) &&\text{(reinicio)}\\
\tilde{\mathbf{h}}_t&=\tanh(\mathbf{W}_h\mathbf{x}_t+\mathbf{U}_h(\mathbf{r}_t\odot\mathbf{h}_{t-1})+\mathbf{b}_h)\\
\mathbf{h}_t&=(1-\mathbf{z}_t)\odot\mathbf{h}_{t-1}+\mathbf{z}_t\odot\tilde{\mathbf{h}}_t
\end{aligned}
$$

(Esta es la convención de PyTorch; en Cho et al. (2014) los papeles de $\mathbf{z}_t$ y $1-\mathbf{z}_t$ están intercambiados, lo que es equivalente.)

### 1.4 Cabeza de pronóstico directo multihorizonte

El último estado oculto $\mathbf{h}_T$ se concatena con el calendario futuro y el *embedding*:
$\mathbf{g}=[\mathbf{h}_T,\mathbf{c}_{T+1:T+H},\mathbf{e}_r]$ y pasa por un MLP que entrega
$[\mathbf{a},\mathbf{c}]\in\mathbb{R}^{2H}$. Se consideran dos parametrizaciones de salida:

- **Salida absoluta**:
  $$\mu_{r,T+h}=s_r\,\mathrm{softplus}(a_h)+10^{-3},\qquad q^{(\tau)}_{r,T+h}=\mu_{r,T+h}+s_r\,\mathrm{softplus}(c_h).$$
- **Salida relativa al ingenuo estacional** (seleccionada por la búsqueda de hiperparámetros en ambas familias):
  $$\mu_{r,T+h}=b_{r,T+h}\,\exp\!\big(3\tanh(a_h/3)\big)+10^{-3},\qquad q^{(\tau)}_{r,T+h}=\mu_{r,T+h}+b_{r,T+h}\,\mathrm{softplus}(c_h),$$
  donde $b_{r,T+h}=\max(\bar y^{\text{est}}_{r,T+h},\,0.05\,s_r)$ es la base estacional calculada únicamente con las observaciones imputadas pasadas ($\le T$) del mismo día de la semana que $T+h$ (media de las últimas 4 semanas o la más reciente).

Aquí $\mathrm{softplus}(u)=\log(1+e^u)$. En ambas variantes $\mu>0$ (requisito de una media de conteo) y
$q^{(0.9)}\ge\mu$, lo que evita el cruce entre el pronóstico puntual y el cuantil alto. La salida relativa parte de la referencia estacional cuando $a_h\approx 0$ y limita el factor multiplicativo a $[e^{-3},e^{3}]$. El
pronóstico es **directo**: las 30 salidas se producen a la vez, sin realimentar predicciones, lo
que evita la acumulación de error de la estrategia recursiva.

## 2. Pérdida para conteos

### 2.1 Por qué no el error cuadrático

$y$ es un conteo no negativo, entero, con varianza que crece con el nivel (una ruta de 3 000
pasajeros/día fluctúa en cientos; una de 80, en decenas). El error cuadrático medio equivale a la
verosimilitud gaussiana con varianza constante, supuesto que aquí no se cumple: las rutas grandes
dominarían el gradiente y la media predicha podría ser negativa.

### 2.2 Poisson

Si $y\mid\mu\sim\mathrm{Poisson}(\mu)$, $p(y\mid\mu)=\dfrac{\mu^{y}e^{-\mu}}{y!}$. La log-verosimilitud
negativa de $N$ observaciones independientes es

$$\mathcal{L}_{\text{Pois}}=\frac1N\sum_{i=1}^{N}\big(\mu_i-y_i\log\mu_i+\log y_i!\big).$$

El término $\log y_i!$ no depende de los parámetros y se omite. Su derivada respecto a $\mu_i$ es
$1-y_i/\mu_i$, que se anula en $\mu_i=y_i$: el estimador es la media condicional. Como
$\mathrm{Var}(y)=\mu$, el peso implícito de cada error se adapta al nivel de la ruta.

### 2.3 Binomial negativa (sobredispersión)

Los conteos de pasajeros presentan $\mathrm{Var}(y)>\mathbb{E}(y)$ (festivos, efectos de oferta). Siguiendo el enfoque probabilístico para pronóstico global de conteos con redes neuronales de Salinas et al. (2020), la binomial negativa surge de una mezcla Poisson–Gamma: $y\mid\lambda\sim\mathrm{Poisson}(\lambda)$,
$\lambda\sim\mathrm{Gamma}(k=1/\alpha,\ \theta=\alpha\mu)$. Integrando $\lambda$:

$$p(y\mid\mu,\alpha)=\frac{\Gamma(y+1/\alpha)}{\Gamma(1/\alpha)\,y!}\left(\frac{1}{1+\alpha\mu}\right)^{1/\alpha}\left(\frac{\alpha\mu}{1+\alpha\mu}\right)^{y},$$

con $\mathbb{E}(y)=\mu$ y $\mathrm{Var}(y)=\mu+\alpha\mu^2$. La pérdida es

$$\mathcal{L}_{\text{NB}}=-\frac1N\sum_i\Big[\log\Gamma(y_i+\tfrac1\alpha)-\log\Gamma(\tfrac1\alpha)-\log\Gamma(y_i+1)-\tfrac1\alpha\log(1+\alpha\mu_i)+y_i\log\frac{\alpha\mu_i}{1+\alpha\mu_i}\Big].$$

Cuando $\alpha\to0$ se recupera la Poisson. En el código $\alpha_r=\exp(\log\alpha_r)$ se aprende
por ruta.

## 3. Pérdida cuantílica (pinball)

### 3.1 Definición

Para el nivel $\tau\in(0,1)$ y el cuantil predicho $q$:

$$\rho_\tau(y-q)=\begin{cases}\tau\,(y-q) & y\ge q\\ (1-\tau)\,(q-y) & y<q\end{cases}\;=\;\max\{\tau(y-q),\,(\tau-1)(y-q)\}.$$

### 3.2 Por qué su minimizador es el cuantil

Para $Y$ con función de distribución $F$, el riesgo esperado es
$R(q)=\tau\int_q^\infty(y-q)\,dF(y)+(1-\tau)\int_{-\infty}^{q}(q-y)\,dF(y)$. Derivando,

$$R'(q)=-\tau\,(1-F(q))+(1-\tau)\,F(q)=F(q)-\tau,$$

que se anula en $F(q^\ast)=\tau$, es decir $q^\ast=F^{-1}(\tau)$ (Koenker y Bassett, 1978).

### 3.3 Modelo probabilístico asociado

Minimizar $\sum_i\rho_\tau(y_i-q_i)$ equivale a maximizar la verosimilitud de la distribución de
Laplace asimétrica $p(y\mid q,\sigma,\tau)=\frac{\tau(1-\tau)}{\sigma}\exp\!\big(-\rho_\tau(y-q)/\sigma\big)$
(Yu y Moyeed, 2001): su log-verosimilitud negativa es $\frac1\sigma\sum_i\rho_\tau(y_i-q_i)$ más una
constante.

### 3.4 Pérdida total entrenada

$$\mathcal{L}=\frac{1}{N}\sum_{i=1}^{N}\frac{\ell_{\text{conteo}}(y_i,\mu_i)}{s_{r(i)}}+\lambda\,\frac{1}{N}\sum_{i=1}^{N}\frac{\rho_{0.9}(y_i-q_i)}{s_{r(i)}},$$

donde tanto la NLL de conteo ($\ell_{\text{Pois}}$ o $\ell_{\text{NB}}$) como la pérdida *pinball* se dividen por la escala de entrenamiento $s_{r(i)}$ de la ruta correspondiente para mantener gradientes $O(1)$ y hacer que todas las rutas pesen de forma comparable (ver Hallazgo B-2 en `resultados_parteB.md`). Las
posiciones sin dato confiable (huecos de reporte) se excluyen con una máscara.

## 4. Métricas

Para la ruta $r$, el conjunto de evaluación $\mathcal{E}_r$ (todos los pares origen–horizonte con
objetivo observado) y $n_r=|\mathcal{E}_r|$:

- $\mathrm{MAE}_r=\frac1{n_r}\sum|y-\hat y|$, $\ \mathrm{RMSE}_r=\sqrt{\frac1{n_r}\sum(y-\hat y)^2}$.
- **MASE** (Hyndman y Koehler, 2006), con estacionalidad $m=7$ y $n$ días de entrenamiento:
  $\mathrm{MASE}_r=\dfrac{\mathrm{MAE}_r}{\frac{1}{n-m}\sum_{t=m+1}^{n}|y_{r,t}-y_{r,t-m}|}$. Valores
  $<1$ indican que el modelo supera al naive estacional *dentro de muestra*.
- **Pérdida cuantílica media**: $\mathrm{QL}_\tau=\frac1{n_r}\sum\rho_\tau(y-q^{(\tau)})$.
- **Cobertura** del cuantil $\tau$: $\mathrm{Cob}_\tau=\frac1{n_r}\sum\mathbb{1}\{y\le q^{(\tau)}\}$. Un
  cuantil bien calibrado tiene $\mathrm{Cob}_{0.9}\approx0.9$; por debajo, el P90 subestima.
- **Error por horizonte**: las métricas anteriores restringidas a $h\in\{1..7\},\{8..14\},\{15..30\}$
  y, para la figura, a cada $h=1,\dots,30$.

## 5. Del cuantil a la decisión (Pregunta 3)

Si dimensionar con un pronóstico $d$ cuesta $c_u$ por pasajero no atendido y $c_o$ por pasajero de
capacidad sobrante, el costo esperado $c_u\,\mathbb{E}(Y-d)^+ + c_o\,\mathbb{E}(d-Y)^+$ es, salvo una
constante multiplicativa, la pinball con $\tau=c_u/(c_u+c_o)$; por §3.2 el óptimo es el cuantil
$F^{-1}\!\big(c_u/(c_u+c_o)\big)$ (problema del vendedor de periódicos). Dimensionar con el P90 es
óptimo cuando quedarse corto cuesta 9 veces más que sobrar.

## Referencias (APA 7)

Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. En *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)* (pp. 1724–1734). Association for Computational Linguistics. https://doi.org/10.3115/v1/D14-1179

Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735

Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting, 22*(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001

Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica, 46*(1), 33–50. https://doi.org/10.2307/1913643

Salinas, D., Flunkert, V., Gasthaus, J., & Januschowski, T. (2020). DeepAR: Probabilistic forecasting with autoregressive recurrent networks. *International Journal of Forecasting, 36*(3), 1181–1191. https://doi.org/10.1016/j.ijforecast.2019.07.001

Yu, K., & Moyeed, R. A. (2001). Bayesian quantile regression. *Statistics & Probability Letters, 54*(4), 437–447. https://doi.org/10.1016/S0167-7152(01)00124-9

> Verificar cada DOI antes de la entrega final (requisito del enunciado: toda referencia debe existir y estar citada).
