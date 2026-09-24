"""Evasion attacks operating in the constrained raw-feature space (see constraints.Schema).

All attacks minimise the same hinge objective, so standard / adaptive / AE-only variants differ ONLY in
which terms are present and never in optimiser budget:

    L(x) = use_clf * relu(m_clf(x) + kc)  +  beta * relu(m_ae(x) + ka)

m_clf > 0  <=> flagged by the classifier;  m_ae > 0  <=> flagged by the autoencoder.
White-box: FGSM, PGD (need torch-differentiable classifiers).  Score-based black-box: GA, GCS (query counts reported).
"""
import numpy as np, torch
from .models import DEV

KC, KA = 0.5, 0.1


def layer_margin(layer, prep, x, grad=False):
    """Attack margin (>0 = flagged) of a defence layer on raw features x."""
    if grad or layer.differentiable:
        if grad:
            return layer.torch_margin(prep.torch(x))
        with torch.no_grad():
            return layer.torch_margin(prep.torch(x))
    return torch.as_tensor(layer.margin(prep.np(x.detach().cpu().numpy())), device=DEV)


class Objective:
    def __init__(self, schema, prep, src, layer2=None, beta=0.0, use_clf=True):
        self.schema, self.prep, self.src, self.layer2 = schema, prep, src, layer2
        self.beta, self.use_clf = float(beta), use_clf
        assert use_clf or (beta > 0 and layer2 is not None)

    @property
    def differentiable(self):
        return (not self.use_clf or self.src.differentiable) and (self.beta == 0 or self.layer2.differentiable)

    def _margins(self, x, grad):
        m_c = layer_margin(self.src, self.prep, x, grad) if self.use_clf else None
        m_2 = layer_margin(self.layer2, self.prep, x, grad) if self.beta > 0 else None
        return m_c, m_2

    def loss_from(self, m_c, m_2):
        L = torch.zeros_like(m_c if m_c is not None else m_2)
        if m_c is not None:
            L = L + torch.relu(m_c + KC)
        if m_2 is not None:
            L = L + self.beta * torch.relu(m_2 + KA)
        return L

    def __call__(self, x):
        return self.loss_from(*self._margins(x, False))

    def diff_loss(self, x):
        assert self.differentiable
        return self.loss_from(*self._margins(x, True))


def _gen(seed):
    g = torch.Generator(device=DEV); g.manual_seed(int(seed)); return g


def fgsm(schema, obj, x0, seed=0):
    u = torch.zeros(len(x0), schema.k, dtype=torch.float64, device=DEV, requires_grad=True)
    loss = obj.diff_loss(schema.apply(x0, u, finalize=False)).sum()
    g, = torch.autograd.grad(loss, u)
    u1 = schema.project_u(-torch.sign(g))
    return schema.apply(x0, u1, finalize=True), 1


def pgd(schema, obj, x0, K=40, seed=0, restarts=1):
    n = len(x0); alpha = 2.5 / K
    best_x, best_l = x0.clone(), obj(x0)
    g = _gen(seed)
    for r in range(restarts):
        u = schema.project_u(schema.sample_u(n, g) * (0.1 if r == 0 else 1.0))
        for _ in range(K):
            u = u.detach().requires_grad_(True)
            loss = obj.diff_loss(schema.apply(x0, u, finalize=False)).sum()
            gr, = torch.autograd.grad(loss, u)
            u = schema.project_u(u.detach() - alpha * torch.sign(gr))
        xf = schema.apply(x0, u, finalize=True); lf = obj(xf)
        better = lf < best_l
        best_x[better], best_l[better] = xf[better], lf[better]
    return best_x, K * restarts


def ga(schema, obj, x0, P=30, G=30, pm=0.25, sigma=0.3, seed=0):
    n, k = len(x0), schema.k
    g = _gen(seed)
    x_rep = x0.repeat_interleave(P, 0)
    pop = schema.sample_u(n * P, g).view(n, P, k)
    pop[:, 0] = torch.where(torch.rand(n, k, device=DEV, generator=g) > 0.5, schema.u_hi, schema.u_lo)
    pop[:, 1] = torch.where(torch.rand(n, k, device=DEV, generator=g) > 0.5, schema.u_hi, schema.u_lo)
    best_l = obj(x0); best_u = torch.zeros(n, k, dtype=torch.float64, device=DEV)
    ar = torch.arange(n, device=DEV)[:, None]
    for _ in range(G):
        loss = obj(schema.apply(x_rep, pop.view(-1, k), finalize=True)).view(n, P)
        lm, li = loss.min(1)
        imp = lm < best_l
        best_l = torch.where(imp, lm, best_l)
        best_u[imp] = pop[torch.arange(n, device=DEV)[imp], li[imp]]
        elite = loss.argsort(1)[:, :2]
        tour = torch.randint(0, P, (n, P, 3), device=DEV, generator=g)
        win = tour.gather(2, loss.gather(1, tour.view(n, -1)).view(n, P, 3).argmin(2, keepdim=True)).squeeze(2)
        par = pop[ar, win]
        mate = par.roll(1, dims=1)
        child = torch.where(torch.rand(n, P, k, device=DEV, generator=g) > 0.5, par, mate)
        mut = torch.rand(n, P, k, device=DEV, generator=g) < pm
        child = child + mut * torch.randn(n, P, k, device=DEV, generator=g, dtype=torch.float64) * sigma
        child = schema.project_u(child)
        child[:, :2] = pop[ar.squeeze(1)[:, None], elite]
        pop = child
    return schema.apply(x0, best_u, finalize=True), P * G


def gcs(schema, obj, x0, rounds=3, levels=(-1.0, -0.5, -0.2, 0.2, 0.5, 1.0), seed=0):
    n, k = len(x0), schema.k
    g = _gen(seed)
    u = torch.zeros(n, k, dtype=torch.float64, device=DEV)
    cur = obj(schema.apply(x0, u, finalize=True))
    lv = torch.tensor(levels, dtype=torch.float64, device=DEV)
    q = 1
    for _ in range(rounds):
        for j in torch.randperm(k, device=DEV, generator=g).tolist():
            cand = torch.minimum(torch.maximum(lv, schema.u_lo[j]), schema.u_hi[j])
            K = len(cand)
            ut = u.unsqueeze(0).repeat(K, 1, 1)
            ut[:, :, j] = cand[:, None]
            loss = obj(schema.apply(x0.repeat(K, 1), ut.view(-1, k), finalize=True)).view(K, n)
            lm, li = loss.min(0)
            imp = lm < cur
            u[imp, j] = cand[li[imp]]
            cur = torch.where(imp, lm, cur)
            q += K
    return schema.apply(x0, u, finalize=True), q


ATTACKS = {"FGSM": fgsm, "PGD": pgd, "GA": ga, "GCS": gcs}
WHITEBOX = ("FGSM", "PGD")
