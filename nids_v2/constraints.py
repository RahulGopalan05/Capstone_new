"""Attacker model and feasibility constraints for CICFlowMeter flow features.

Threat model ("constrained"): the attacker only controls its OWN (forward-direction) traffic and can
pad payloads, insert dummy packets and delay packets. Backward-direction features, TCP flags, window
sizes, ports and protocol are frozen. Every modifiable ("free") feature has a direction (up-only /
down-only / both) and a relative budget rho * max(|x|, median_j). Features that CICFlowMeter derives
from the free ones are recomputed, and ordering constraints (min <= mean <= max, IAT <= duration, ...)
are enforced. Un-perturbed samples map to themselves exactly (identity property), because derived
features are updated by the *change* in their defining quantity and repairs allow the original slack.

Mode "loose" reproduces the usual unconstrained feature-space threat model (every feature free, no
derived-feature or integrality handling) and is used only as an ablation.
"""
import numpy as np
import torch

FREE = {
    "up": ["Tot Fwd Pkts", "TotLen Fwd Pkts", "Flow Duration", "Fwd Pkt Len Max", "Fwd IAT Tot",
           "Fwd IAT Max", "Flow IAT Max"],
    "down": ["Fwd Pkt Len Min", "Fwd IAT Min", "Flow IAT Min"],
    "both": ["Fwd Pkt Len Std", "Fwd IAT Std", "Flow IAT Std", "Pkt Len Std"],
}
INT_FREE = ["Tot Fwd Pkts", "TotLen Fwd Pkts", "Flow Duration", "Fwd Pkt Len Max", "Fwd Pkt Len Min",
            "Fwd IAT Tot", "Fwd IAT Max", "Fwd IAT Min", "Flow IAT Max", "Flow IAT Min"]
INT_DERIVED = ["Subflow Fwd Pkts", "Subflow Fwd Byts", "Fwd Header Len", "Fwd Act Data Pkts", "Down/Up Ratio",
               "Pkt Len Max", "Pkt Len Min"]


def _sdiv(a, b):
    return a / torch.where(b == 0, torch.ones_like(b), b)


class Schema:
    def __init__(self, feats, X_ref, rho=0.3, mode="constrained", device="cpu"):
        """feats: model-input feature names; X_ref: raw (n,d) array used for bounds/medians (label-free)."""
        assert mode in ("constrained", "loose")
        self.feats, self.mode, self.rho, self.device = list(feats), mode, float(rho), device
        self.ix = {f: i for i, f in enumerate(self.feats)}
        self.d = len(self.feats)
        X_ref = np.asarray(X_ref, dtype=np.float64)
        T = lambda a: torch.tensor(a, dtype=torch.float64, device=device)
        self.lo, self.hi = T(X_ref.min(0)), T(X_ref.max(0))
        self.med = T(np.median(np.abs(X_ref), axis=0))
        if mode == "loose":
            self.free_idx = list(range(self.d))
            self.dirs = ["both"] * self.d
        else:
            self.free_idx, self.dirs = [], []
            for dr, names in FREE.items():
                for n in names:
                    if n in self.ix:
                        self.free_idx.append(self.ix[n]); self.dirs.append(dr)
        self.k = len(self.free_idx)
        self.fi = torch.tensor(self.free_idx, dtype=torch.long, device=device)
        self.u_lo = T([0.0 if d_ == "up" else -1.0 for d_ in self.dirs])
        self.u_hi = T([0.0 if d_ == "down" else 1.0 for d_ in self.dirs])
        self.free_names = [self.feats[i] for i in self.free_idx]
        self.int_free = torch.tensor([self.feats[i] in INT_FREE for i in self.free_idx], device=device) \
            if mode == "constrained" else torch.zeros(self.k, dtype=torch.bool, device=device)

    # ---------------------------------------------------------------- helpers
    def _c(self, name):
        return self.ix.get(name)

    def budget(self, x0):
        return self.rho * torch.maximum(x0[:, self.fi].abs(), self.med[self.fi])

    def sample_u(self, n, gen=None, dtype=torch.float64):
        r = torch.rand((n, self.k), dtype=dtype, device=self.device, generator=gen)
        return self.u_lo + r * (self.u_hi - self.u_lo)

    def project_u(self, u):
        return torch.minimum(torch.maximum(u, self.u_lo), self.u_hi)

    # ------------------------------------------------------------------ apply
    def apply(self, x0, u, finalize=True):
        """x0: (n,d) float64 raw features; u: (n,k) normalised perturbation in [u_lo,u_hi]. Functional (autograd-safe)."""
        x0 = x0.to(self.device, torch.float64)
        u = u.to(torch.float64)
        if self.mode == "loose":
            x = x0 + u * self.budget(x0)
            return torch.minimum(torch.maximum(x, self.lo), self.hi)
        g = self._c
        C = list(x0.unbind(1))
        R = lambda n: C[g(n)]
        O = lambda n: x0[:, g(n)]
        def W(n, v):
            C[g(n)] = v
        has = lambda n: g(n) is not None
        zero = torch.zeros((), dtype=torch.float64, device=self.device)

        xf = x0[:, self.fi] + u * self.budget(x0)
        x0f = x0[:, self.fi]
        lo_i = torch.minimum(self.lo[self.fi], x0f)
        hi_i = torch.maximum(self.hi[self.fi], x0f)
        xf = torch.minimum(torch.maximum(xf, lo_i), hi_i)
        if finalize:
            xf = torch.where(self.int_free, torch.round(xf), xf)
        for j, i in enumerate(self.free_idx):
            C[i] = xf[:, j]

        def slack(a_name, b_name):
            return torch.clamp(O(a_name) - O(b_name), min=0.0)

        # R1: IAT statistics cannot exceed flow duration -> raise duration (physical side effect of a long gap)
        for nm in ("Fwd IAT Tot", "Flow IAT Max", "Fwd IAT Max"):
            if has(nm):
                W("Flow Duration", torch.maximum(R("Flow Duration"), R(nm) - slack(nm, "Flow Duration")))
        nf0, nf1 = O("Tot Fwd Pkts"), R("Tot Fwd Pkts")
        Lf0 = O("TotLen Fwd Pkts")
        D0, D1 = O("Flow Duration"), R("Flow Duration")
        nb, Lb = O("Tot Bwd Pkts"), O("TotLen Bwd Pkts")
        # R2: total forward bytes >= largest forward packet
        Lf1 = torch.maximum(R("TotLen Fwd Pkts"), R("Fwd Pkt Len Max") - slack("Fwd Pkt Len Max", "TotLen Fwd Pkts"))
        W("TotLen Fwd Pkts", Lf1)
        # forward packet-length mean (= Lf/nf) and its ordering with min/max
        m0 = O("Fwd Pkt Len Mean")
        m1 = m0 + (_sdiv(Lf1, nf1) - _sdiv(Lf0, nf0))
        W("Fwd Pkt Len Mean", m1)
        if has("Fwd Seg Size Avg"):
            W("Fwd Seg Size Avg", O("Fwd Seg Size Avg") + (m1 - m0))
        fmax = torch.maximum(R("Fwd Pkt Len Max"), m1 - torch.clamp(m0 - O("Fwd Pkt Len Max"), min=0.0))
        fmin = torch.minimum(R("Fwd Pkt Len Min"), m1 + torch.clamp(O("Fwd Pkt Len Min") - m0, min=0.0))
        if finalize:
            fmax = torch.ceil(fmax - 1e-9); fmin = torch.floor(fmin + 1e-9)
        W("Fwd Pkt Len Max", fmax); W("Fwd Pkt Len Min", fmin)
        if has("Fwd Pkt Len Std"):
            cap = torch.clamp(fmax - fmin, min=0.0) + torch.clamp(O("Fwd Pkt Len Std") - (O("Fwd Pkt Len Max") - O("Fwd Pkt Len Min")), min=0.0)
            W("Fwd Pkt Len Std", torch.minimum(R("Fwd Pkt Len Std"), cap))
        # flow IAT mean (~ D/(nf+nb-1)) and ordering with IAT min/max
        if has("Flow IAT Mean"):
            den0, den1 = torch.clamp(nf0 + nb - 1, min=1), torch.clamp(nf1 + nb - 1, min=1)
            fm0 = O("Flow IAT Mean"); fm1 = fm0 + (D1 / den1 - D0 / den0)
            W("Flow IAT Mean", fm1)
            mx = torch.maximum(R("Flow IAT Max"), fm1 - torch.clamp(fm0 - O("Flow IAT Max"), min=0.0))
            mn = torch.minimum(R("Flow IAT Min"), fm1 + torch.clamp(O("Flow IAT Min") - fm0, min=0.0))
            if finalize:
                mx = torch.ceil(mx - 1e-9); mn = torch.floor(mn + 1e-9)
            W("Flow IAT Max", mx); W("Flow IAT Min", mn)
        if has("Fwd IAT Mean"):
            t0, t1 = O("Fwd IAT Tot"), R("Fwd IAT Tot")
            d0_, d1_ = torch.clamp(nf0 - 1, min=1), torch.clamp(nf1 - 1, min=1)
            im0 = O("Fwd IAT Mean"); im1 = im0 + (t1 / d1_ - t0 / d0_)
            W("Fwd IAT Mean", im1)
            mx = torch.maximum(R("Fwd IAT Max"), im1 - torch.clamp(im0 - O("Fwd IAT Max"), min=0.0))
            mn = torch.minimum(R("Fwd IAT Min"), im1 + torch.clamp(O("Fwd IAT Min") - im0, min=0.0))
            if finalize:
                mx = torch.ceil(mx - 1e-9); mn = torch.floor(mn + 1e-9)
            W("Fwd IAT Max", mx); W("Fwd IAT Min", mn)
        for nm, val in (("Subflow Fwd Pkts", nf1), ("Subflow Fwd Byts", Lf1)):
            if has(nm):
                W(nm, val)
        # overall packet-length extrema (max/min of the two directions)
        if has("Pkt Len Max") and has("Bwd Pkt Len Max"):
            bmax = O("Bwd Pkt Len Max")
            W("Pkt Len Max", O("Pkt Len Max") + (torch.maximum(fmax, bmax) - torch.maximum(O("Fwd Pkt Len Max"), bmax)))
        if has("Pkt Len Min") and has("Bwd Pkt Len Min"):
            bmin = O("Bwd Pkt Len Min")
            W("Pkt Len Min", O("Pkt Len Min") + (torch.minimum(fmin, bmin) - torch.minimum(O("Fwd Pkt Len Min"), bmin)))
        if has("Pkt Len Std") and has("Pkt Len Max"):
            cap = torch.clamp(R("Pkt Len Max") - R("Pkt Len Min"), min=0.0) + torch.clamp(
                O("Pkt Len Std") - (O("Pkt Len Max") - O("Pkt Len Min")), min=0.0)
            W("Pkt Len Std", torch.minimum(R("Pkt Len Std"), cap))
        if has("Pkt Len Var") and has("Pkt Len Std"):
            W("Pkt Len Var", O("Pkt Len Var") + (R("Pkt Len Std") ** 2 - O("Pkt Len Std") ** 2))
        # rate-like features: multiplicative update, preserving CICFlowMeter quirks
        def mult(name, phi0, phi1):
            if not has(name):
                return
            d0 = O(name)
            ok = phi0.abs() > 1e-12
            W(name, torch.where(ok, d0 * phi1 / torch.where(ok, phi0, torch.ones_like(phi0)), d0 + (phi1 - phi0)))
        Dz0, Dz1 = torch.clamp(D0, min=1.0), torch.clamp(R("Flow Duration"), min=1.0)
        mult("Fwd Pkts/s", nf0 / Dz0 * 1e6, nf1 / Dz1 * 1e6)
        mult("Flow Pkts/s", (nf0 + nb) / Dz0 * 1e6, (nf1 + nb) / Dz1 * 1e6)
        mult("Flow Byts/s", (Lf0 + Lb) / Dz0 * 1e6, (Lf1 + Lb) / Dz1 * 1e6)
        mult("Pkt Len Mean", (Lf0 + Lb) / (nf0 + nb + 1), (Lf1 + Lb) / (nf1 + nb + 1))
        mult("Pkt Size Avg", (Lf0 + Lb) / (nf0 + nb + 1), (Lf1 + Lb) / (nf1 + nb + 1))
        if has("Fwd Header Len"):
            W("Fwd Header Len", O("Fwd Header Len") + 20.0 * (nf1 - nf0))
        if has("Fwd Act Data Pkts"):
            a0 = O("Fwd Act Data Pkts")
            a1 = torch.round(a0 * _sdiv(nf1, nf0)) if finalize else a0 * _sdiv(nf1, nf0)
            W("Fwd Act Data Pkts", torch.maximum(torch.minimum(a1, nf1), a0))
        if has("Down/Up Ratio"):
            W("Down/Up Ratio", O("Down/Up Ratio") + (torch.floor(_sdiv(nb, nf1)) - torch.floor(_sdiv(nb, nf0))))
        return torch.maximum(torch.stack(C, 1), self.lo)

    # -------------------------------------------------------------- validation
    @torch.no_grad()
    def validate(self, x0, x1, tol=1e-6):
        """Fraction of samples violating each feasibility rule (0 = perfectly valid)."""
        x0 = x0.to(self.device, torch.float64); x1 = x1.to(self.device, torch.float64)
        g = self._c; out = {}
        changed = (x1 - x0).abs() > tol
        free_set = set(self.free_idx)
        derived = {n for n in ["Fwd Pkt Len Mean", "Fwd Seg Size Avg", "Flow IAT Mean", "Fwd IAT Mean", "Subflow Fwd Pkts",
                               "Subflow Fwd Byts", "Pkt Len Max", "Pkt Len Min", "Pkt Len Var", "Fwd Pkts/s", "Flow Pkts/s",
                               "Flow Byts/s", "Pkt Len Mean", "Pkt Size Avg", "Fwd Header Len", "Fwd Act Data Pkts",
                               "Down/Up Ratio"] if n in self.ix}
        mutable = free_set | {self.ix[n] for n in derived}
        frozen = [i for i in range(self.d) if i not in mutable]
        out["frozen feature modified"] = changed[:, frozen].any(1).float().mean().item()
        cnt = 0
        # budget / direction on free features (integer rounding may add < 0.5 units)
        b = self.budget(x0); dlt = x1[:, self.fi] - x0[:, self.fi]
        slack = 0.5 + 1e-6
        over = dlt.abs() > (b + slack)
        out["free feature over budget"] = over.any(1).float().mean().item()
        rel = (dlt.abs() / torch.maximum(x0[:, self.fi].abs(), self.med[self.fi]).clamp(min=1e-12)).max(1).values
        out["_realised max relative change (median)"] = rel.median().item()
        out["_realised max relative change (95th pct)"] = torch.quantile(rel, 0.95).item()
        wrong = torch.zeros_like(over)
        for j, d_ in enumerate(self.dirs):
            if d_ == "up": wrong[:, j] = dlt[:, j] < -tol
            if d_ == "down": wrong[:, j] = dlt[:, j] > tol
        out["free feature wrong direction"] = wrong.any(1).float().mean().item()
        names = [n for n in ("Tot Fwd Pkts", "TotLen Fwd Pkts", "Flow Duration", "Fwd Pkt Len Max", "Fwd Pkt Len Min", "Fwd IAT Tot",
                             "Fwd IAT Max", "Fwd IAT Min", "Flow IAT Max", "Flow IAT Min", "Subflow Fwd Pkts", "Subflow Fwd Byts",
                             "Fwd Header Len", "Fwd Act Data Pkts", "Down/Up Ratio", "Pkt Len Max", "Pkt Len Min") if n in self.ix]
        ii = [self.ix[n] for n in names]
        out["integer field non-integer"] = ((x1[:, ii] - torch.round(x1[:, ii])).abs() > 1e-4).any(1).float().mean().item()
        neg = [i for i in range(self.d) if self.lo[i] >= 0]
        out["negative in non-negative field"] = (x1[:, neg] < -1e-9).any(1).float().mean().item()
        def rule(a, op, bn):
            if g(a) is None or g(bn) is None: return 0.0
            s0 = (x0[:, g(a)] - x0[:, g(bn)])
            s1 = (x1[:, g(a)] - x1[:, g(bn)])
            allowed = torch.clamp(s0, min=0.0) if op == "le" else torch.clamp(-s0, min=0.0)
            viol = (s1 > allowed + 1e-3 + 1e-6 * x1[:, g(bn)].abs()) if op == "le" else (-s1 > allowed + 1e-3 + 1e-6 * x1[:, g(bn)].abs())
            return viol
        checks = {"Fwd Pkt Len Max >= Fwd Pkt Len Mean": rule("Fwd Pkt Len Mean", "le", "Fwd Pkt Len Max"),
                  "Fwd Pkt Len Min <= Fwd Pkt Len Mean": rule("Fwd Pkt Len Min", "le", "Fwd Pkt Len Mean"),
                  "TotLen Fwd Pkts >= Fwd Pkt Len Max": rule("Fwd Pkt Len Max", "le", "TotLen Fwd Pkts"),
                  "Flow Duration >= Fwd IAT Tot": rule("Fwd IAT Tot", "le", "Flow Duration"),
                  "Flow Duration >= Flow IAT Max": rule("Flow IAT Max", "le", "Flow Duration"),
                  "Flow IAT Max >= Flow IAT Mean": rule("Flow IAT Mean", "le", "Flow IAT Max"),
                  "Flow IAT Min <= Flow IAT Mean": rule("Flow IAT Min", "le", "Flow IAT Mean"),
                  "Fwd IAT Max >= Fwd IAT Mean": rule("Fwd IAT Mean", "le", "Fwd IAT Max"),
                  "Pkt Len Max >= Pkt Len Min": rule("Pkt Len Min", "le", "Pkt Len Max"),
                  "Fwd Act Data Pkts <= Tot Fwd Pkts": rule("Fwd Act Data Pkts", "le", "Tot Fwd Pkts")}
        flags = []
        for k, v in checks.items():
            if torch.is_tensor(v):
                out[k] = float(v.float().mean().item()); flags.append(v)
            else:
                out[k] = 0.0
        flags += [over.any(1), wrong.any(1), changed[:, frozen].any(1), (x1[:, ii] - torch.round(x1[:, ii])).abs().gt(1e-4).any(1),
                  (x1[:, neg] < -1e-9).any(1)]
        out["ANY violation"] = torch.stack(flags, 0).any(0).float().mean().item()
        return out
