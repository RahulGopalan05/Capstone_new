"""Independent check (outside constraints.Schema) that adversarial flows satisfy the same exact CICFlowMeter
feature identities as real flows, and that a zero perturbation maps a flow to itself. Run as:
    python -m nids_v2.verify_identities [seed]
Writes results/tables/identity_verification.csv; the paper's feasibility claims cite this file."""
import sys
import numpy as np, pandas as pd, torch

from . import experiments as E
from .constraints import Schema
from .config import RESULTS

IDENTITIES = {
    "Fwd Pkt Len Mean = TotLen Fwd Pkts / Tot Fwd Pkts": lambda g: g("Fwd Pkt Len Mean") - g("TotLen Fwd Pkts") / g("Tot Fwd Pkts"),
    "Subflow Fwd Pkts = Tot Fwd Pkts": lambda g: g("Subflow Fwd Pkts") - g("Tot Fwd Pkts"),
    "Subflow Fwd Byts = TotLen Fwd Pkts": lambda g: g("Subflow Fwd Byts") - g("TotLen Fwd Pkts"),
    "Down/Up Ratio = floor(Tot Bwd Pkts / Tot Fwd Pkts)": lambda g: g("Down/Up Ratio") - np.floor(g("Tot Bwd Pkts") / g("Tot Fwd Pkts")),
    "Pkt Len Var = Pkt Len Std^2": lambda g: g("Pkt Len Var") - g("Pkt Len Std") ** 2,
    "Pkt Len Max = max(Fwd Pkt Len Max, Bwd Pkt Len Max)": lambda g: g("Pkt Len Max") - np.maximum(g("Fwd Pkt Len Max"), g("Bwd Pkt Len Max")),
    "Pkt Len Min = min(Fwd Pkt Len Min, Bwd Pkt Len Min)": lambda g: g("Pkt Len Min") - np.minimum(g("Fwd Pkt Len Min"), g("Bwd Pkt Len Min")),
    "Flow IAT Mean ~ Flow Duration / (Tot Fwd + Tot Bwd Pkts - 1)": lambda g: g("Flow IAT Mean") - g("Flow Duration") / np.maximum(g("Tot Fwd Pkts") + g("Tot Bwd Pkts") - 1, 1),
    "Fwd Pkts/s = Tot Fwd Pkts / Flow Duration * 1e6": lambda g: g("Fwd Pkts/s") - g("Tot Fwd Pkts") / np.maximum(g("Flow Duration"), 1) * 1e6,
    "Fwd IAT Mean = Fwd IAT Tot / (Tot Fwd Pkts - 1)": lambda g: g("Fwd IAT Mean") - g("Fwd IAT Tot") / np.maximum(g("Tot Fwd Pkts") - 1, 1),
}
TOL_REL = 1e-3


def check(X, feats, rel_tol=TOL_REL):
    """Returns {identity_name: fraction of flows satisfying it within tolerance}. Skips an identity if one of
    its features isn't in this feature set (e.g. a shortcut feature excluded from the robust set)."""
    idx = {f: i for i, f in enumerate(feats)}
    def g(name):
        return X[:, idx[name]]
    out = {}
    for name, fn in IDENTITIES.items():
        lhs = name.split(" = ")[0].split(" ~ ")[0].strip()
        if lhs not in idx:
            continue
        try:
            with np.errstate(all="ignore"):
                diff = np.asarray(fn(g))
        except KeyError:
            continue
        scale = np.maximum(np.abs(g(lhs)), 1.0)
        out[name] = float((np.abs(diff) / scale <= rel_tol).mean())
    return out


def run(seed=42, n=2000, rho=0.3):
    S = E.setup(seed, n_adv=n)
    cols = S["ctx"]["cols"]
    schema = E.schema_for(S, rho)
    x0 = S["x0"]
    clean = x0.cpu().numpy()
    clean_rates = check(clean, cols)

    g = torch.Generator(device=x0.device); g.manual_seed(seed)
    identity_zero = schema.apply(x0, torch.zeros(len(x0), schema.k, dtype=torch.float64, device=x0.device))
    identity_match = float((identity_zero - x0).abs().max().item())

    rows = [dict(check="zero-perturbation maps a flow to itself (max abs diff)", clean_rate=np.nan, adversarial_rate=identity_match)]
    obj = None
    from . import attacks as A
    for name, atk in (("PGD", A.pgd), ("GCS", A.gcs)):
        src = "MLP-A" if name == "PGD" else "XGB"
        if not S["clfs"][src].differentiable and name == "PGD":
            continue
        obj = A.Objective(schema, S["ctx"]["prep"], S["clfs"][src], None, beta=0.0)
        x_adv, _ = atk(schema, obj, x0, seed=seed)
        adv_rates = check(x_adv.cpu().numpy(), cols)
        for k in clean_rates:
            rows.append(dict(check=k, clean_rate=clean_rates[k], adversarial_rate=adv_rates.get(k, np.nan), attack=f"{name} on {src}"))

    df = pd.DataFrame(rows)
    (RESULTS / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / "tables" / "identity_verification.csv", index=False)
    print(df.to_string(index=False))
    bad = df[(df.check != rows[0]["check"]) & ((df.clean_rate < 1 - 1e-9) | (df.adversarial_rate < 1 - 1e-9))]
    print(f"\nidentities checked: {len(clean_rates)} | rows failing (<100%): {len(bad)}")
    print(f"identity-mapping max |delta| at zero perturbation: {identity_match:.3e} (should be ~0)")
    return df


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 42)
