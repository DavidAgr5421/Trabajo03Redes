"""Pérdidas de las redes: NLL Poisson, NLL Binomial Negativa y pinball.

Todas reciben una máscara `mask` (1 = objetivo válido, 0 = NaN/ignorar). Los objetivos NaN se
reemplazan por 0 antes de operar para que ni el valor ni el gradiente se contaminen con NaN.
`reduccion`: "media" (suma / nº de válidos, por defecto), "suma" o "ninguna" (tensor elemento a elemento).
"""
import torch


def _reducir(x, mask, reduccion):
    x = x * mask
    if reduccion == "ninguna":
        return x
    s = x.sum()
    if reduccion == "suma":
        return s
    return s / mask.sum().clamp_min(1.0)


def _limpiar(y, mask):
    mask = mask.to(y.dtype)
    return torch.where(mask > 0, y, torch.zeros_like(y)), mask


def nll_poisson(y, mu, mask, reduccion="media"):
    """-log Poisson(y | mu) = mu - y log mu + lgamma(y+1)."""
    y, mask = _limpiar(y, mask)
    mu = mu.clamp_min(1e-6)
    nll = mu - y * torch.log(mu) + torch.lgamma(y + 1.0)
    return _reducir(nll, mask, reduccion)


def nll_negbin(y, mu, alpha, mask, reduccion="media"):
    """-log NB(y | mu, alpha), media-dispersión: Var = mu + alpha mu^2 (r = 1/alpha).

    log p = lgamma(y+r) - lgamma(r) - lgamma(y+1) + r log(r/(r+mu)) + y log(mu/(r+mu)).
    `alpha` (>0) se transmite (broadcast) contra `mu`; se acota a [1e-3, 1e3] por estabilidad.
    """
    y, mask = _limpiar(y, mask)
    mu = mu.clamp_min(1e-6)
    alpha = alpha.clamp(1e-3, 1e3)
    r = 1.0 / alpha
    log_r = -torch.log(alpha)
    log_mu = torch.log(mu)
    log_rmu = torch.logaddexp(log_r, log_mu)  # log(r + mu) estable
    logp = (torch.lgamma(y + r) - torch.lgamma(r) - torch.lgamma(y + 1.0)
            + r * (log_r - log_rmu) + y * (log_mu - log_rmu))
    return _reducir(-logp, mask, reduccion)


def pinball(y, q, tau, mask, reduccion="media"):
    """Pérdida de cuantil: max(tau (y-q), (tau-1)(y-q))."""
    y, mask = _limpiar(y, mask)
    d = y - q
    l = torch.maximum(tau * d, (tau - 1.0) * d)
    return _reducir(l, mask, reduccion)


if __name__ == "__main__":
    torch.manual_seed(0)
    # gradientes finitos con máscara y NaN en y
    y = torch.tensor([[3., float("nan"), 0., 10.]])
    mask = (~torch.isnan(y)).float()
    mu = torch.tensor([[2., 2., 0.5, 8.]], requires_grad=True)
    al = torch.tensor([[0.3]], requires_grad=True)
    q = torch.tensor([[4., 4., 1., 12.]], requires_grad=True)
    tot = nll_poisson(y, mu, mask) + nll_negbin(y, mu, al, mask) + pinball(y, q, 0.9, mask)
    tot.backward()
    assert torch.isfinite(tot)
    for g in (mu.grad, al.grad, q.grad):
        assert torch.isfinite(g).all()
    assert q.grad[0, 1] == 0 and mu.grad[0, 1] == 0  # la posición enmascarada no aporta
    # NB -> Poisson cuando alpha -> 0
    yy = torch.tensor([0., 1., 5., 20.]); m1 = torch.ones(4); mm = torch.tensor([1., 3., 5., 18.])
    d = (nll_negbin(yy, mm, torch.tensor(1e-3), m1) - nll_poisson(yy, mm, m1)).abs()
    assert d < 1e-2, d
    # pinball mínimo en el cuantil empírico
    ys = torch.distributions.Gamma(2.0, 0.5).sample((5000,))
    cand = torch.linspace(0, 20, 801)
    l = torch.stack([pinball(ys, c, 0.9, torch.ones_like(ys)) for c in cand])
    print("argmin pinball:", float(cand[l.argmin()]), " cuantil .9 empírico:", float(ys.quantile(0.9)))
    assert abs(float(cand[l.argmin()]) - float(ys.quantile(0.9))) < 0.1
    print("perdidas OK")
