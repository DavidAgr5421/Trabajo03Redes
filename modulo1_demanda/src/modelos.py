"""Redes: MLPRezagos y RNNSecuencial (LSTM/GRU). Ambas son globales (embedding de ruta).

forward(xp, xf, ruta, escala) -> (mu, q, alpha | None), con xp (B,L,Fp), xf (B,H,Fc), H=30.
Para perdida=negbin hay ademas dispersion por ruta alpha = exp(log_alpha[ruta]).

Dos parametrizaciones de salida (cfg["salida"]):
  absoluta: mu_h = softplus(a_h) * escala + 1e-3         q_h = mu_h + softplus(b_h) * escala
  (base: cfg["base"] = "media4" (media de los 4 ultimos, defecto) | "semana" (solo el valor mas reciente
   del mismo dia de la semana = naive estacional exacto: la red parte de la referencia ingenua))
  relativa (defecto): residual multiplicativo sobre el naive estacional calculado SOLO con las entradas
      base_h = max( media de los 4 ultimos valores imputados del mismo dia de la semana que T+h ,
                    0.05 * escala )                      (en escala real; valores de la ventana <= T)
      mu_h   = base_h * exp(3 tanh(a_h / 3)) + 1e-3      (correccion multiplicativa en [e^-3, e^3])
      q_h    = mu_h + base_h * softplus(b_h)             (>= mu_h)
  La capa de salida se inicializa con pesos pequenos (a_h ~ 0): la red parte del naive estacional
  y aprende solo correcciones. (Con L < 28 se usan solo los rezagos del mismo dia que caben.)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _inv_softplus(v):
    """b tal que softplus(b) = v (inicializaciones de la capa de salida; v en config/redes.yaml)."""
    return math.log(math.exp(v) - 1.0)


ACTIVACIONES = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}


class _Base(nn.Module):
    def __init__(self, cfg, n_rutas, dims):
        super().__init__()
        self.H = dims["H"]
        self.relativa = cfg.get("salida", "relativa") == "relativa"
        self.cfg = cfg
        self.piso_base = float(cfg.get("piso_base", 0.05))
        self.rango = float(cfg.get("rango_residual", 3.0))
        self.eps_mu = float(cfg.get("epsilon_mu", 1e-3))
        if self.relativa:
            # posiciones (en la ventana de L dias, ultima = T) de los 4 ultimos mismos-dia-de-semana de T+h
            L, H = cfg["L"], dims["H"]
            pos, val = [], []
            for h in range(1, H + 1):
                k0 = -(-h // 7)  # ceil(h/7)
                ps = [L - 1 + h - 7 * k for k in range(k0, k0 + 4)]
                pos.append([max(p_, 0) for p_ in ps])
                v_ = [float(0 <= p_ <= L - 1) for p_ in ps]
                if cfg.get("base", "media4") == "semana":  # solo el valor del mismo dia mas reciente
                    v_ = [1.0, 0.0, 0.0, 0.0]
                val.append(v_)
            self.register_buffer("pos_base", torch.tensor(pos))
            self.register_buffer("val_base", torch.tensor(val))
        self.emb = nn.Embedding(n_rutas, cfg["dim_embedding_ruta"])
        self.log_alpha = nn.Embedding(n_rutas, 1) if cfg["perdida"] == "negbin" else None
        if self.log_alpha is not None:
            nn.init.constant_(self.log_alpha.weight, math.log(float(cfg.get("alpha_inicial", 0.2))))

    def _cabeza(self, d_in, capas, unidades, dropout):
        mods, d = [], d_in
        for _ in range(capas):
            mods += [nn.Linear(d, unidades), ACTIVACIONES[self.cfg.get("activacion", "relu")](), nn.Dropout(dropout)]
            d = unidades
        self.mlp = nn.Sequential(*mods)
        self.salida = nn.Linear(d, 2 * self.H)
        with torch.no_grad():
            if self.relativa:
                self.salida.weight.mul_(float(self.cfg.get("escala_init_salida", 0.1)))
                self.salida.bias[:self.H] = 0.0
                self.salida.bias[self.H:] = _inv_softplus(float(self.cfg.get("q_inicial_rel", 0.3)))
            else:
                self.salida.bias[:self.H] = _inv_softplus(float(self.cfg.get("mu_inicial_abs", 1.0)))
                self.salida.bias[self.H:] = _inv_softplus(float(self.cfg.get("q_inicial_abs", 0.5)))

    def _base(self, xp, escala):
        """Naive estacional (B,H) en escala real a partir de la ventana de entrada."""
        v = torch.expm1(xp[:, :, 0])[:, self.pos_base]            # (B,H,4)
        m = (v * self.val_base).sum(-1) / self.val_base.sum(-1)
        return torch.maximum(m * escala, self.piso_base * escala)

    def _salidas(self, h, ruta, escala, xp):
        o = self.salida(self.mlp(h))
        if self.relativa:
            base = self._base(xp, escala)
            mu = base * torch.exp(self.rango * torch.tanh(o[:, :self.H] / self.rango)) + self.eps_mu
            q = mu + base * F.softplus(o[:, self.H:])
        else:
            mu = F.softplus(o[:, :self.H]) * escala + self.eps_mu
            q = mu + F.softplus(o[:, self.H:]) * escala
        alpha = torch.exp(self.log_alpha(ruta)) if self.log_alpha is not None else None
        return mu, q, alpha


class MLPRezagos(_Base):
    """Aplana pasado + futuro + embedding -> capas densas ReLU con dropout -> 2H salidas."""

    def __init__(self, cfg, n_rutas, dims):
        super().__init__(cfg, n_rutas, dims)
        d_in = cfg["L"] * dims["Fp"] + dims["H"] * dims["Fc"] + cfg["dim_embedding_ruta"]
        self._cabeza(d_in, cfg["capas"], cfg["unidades"], cfg["dropout"])

    def forward(self, xp, xf, ruta, escala):
        h = torch.cat([xp.flatten(1), xf.flatten(1), self.emb(ruta)], dim=1)
        return self._salidas(h, ruta, escala, xp)


class RNNSecuencial(_Base):
    """LSTM/GRU sobre el pasado; último estado + futuro aplanado + embedding -> MLP -> 2H salidas."""

    def __init__(self, cfg, n_rutas, dims):
        super().__init__(cfg, n_rutas, dims)
        Rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[cfg["cell"]]
        self.rnn = Rnn(dims["Fp"], cfg["unidades"], num_layers=cfg["capas"], batch_first=True,
                       dropout=cfg["dropout"] if cfg["capas"] > 1 else 0.0)
        d_in = cfg["unidades"] + dims["H"] * dims["Fc"] + cfg["dim_embedding_ruta"]
        self._cabeza(d_in, cfg["capas_densas"], cfg["unidades_densas"], cfg["dropout"])

    def forward(self, xp, xf, ruta, escala):
        out, _ = self.rnn(xp)
        h = torch.cat([out[:, -1], xf.flatten(1), self.emb(ruta)], dim=1)
        return self._salidas(h, ruta, escala, xp)


def contar_parametros(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def crear_modelo(cfg, n_rutas, dims):
    """cfg['tipo'] in {'mlp','rnn'}; dims = {'Fp','Fc','H'} (ver Panel.dims)."""
    cls = {"mlp": MLPRezagos, "rnn": RNNSecuencial}[cfg["tipo"]]
    return cls(cfg, n_rutas, dims)
