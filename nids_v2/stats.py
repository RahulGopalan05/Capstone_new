"""Statistical analysis: transfer matrices with hierarchical bootstrap CIs, the exact model-label permutation test for
within- vs cross-family transfer (RQ2), and multi-layer / epsilon summaries."""
import itertools, pickle
import numpy as np, pandas as pd
from .models import NAMES, FAMILY
from .config import MODELS, RESULTS, RUNS, OUTCOMES

FAMS = [FAMILY[n] for n in NAMES]


def load_transfer(seeds, dataset="cic2018", which="robust"):
    """Per-seed transfer outcomes {'raw': {'ATTACK|source': bool (n_flows x 9 targets)}, 'idx', 'labels'}.
    Reads the compact results/outcomes/*.npz; falls back to the full pickles in models/ if only those exist."""
    out = {}
    for s in seeds:
        f = OUTCOMES / f"transfer_{dataset}_{which}_s{s}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=True)
            out[s] = dict(raw={k[5:].replace("__", "|"): z[k] for k in z.files if k.startswith("raw__")}, idx=z["idx"], labels=z["labels"])
            continue
        f = MODELS / f"transfer_{dataset}_{which}_s{s}.pkl"
        if f.exists():
            out[s] = pickle.load(open(f, "rb"))
    return out


def random_baseline(key="robust"):
    """Per-target evasion caused by random feasible perturbations (max of uniform/corner), in NAMES order."""
    import glob
    fs = sorted(glob.glob(str(RUNS / f"random_{key}_s*.csv")))
    if not fs:
        return np.zeros(len(NAMES))
    r = pd.concat([pd.read_csv(f) for f in fs])
    m = r[r.target.isin(NAMES)].groupby(["kind", "target"]).rate.mean().unstack(0)
    return m.max(1).reindex(NAMES).values


def matrices(tr, attack, base=None):
    """{seed: (9 sources x 9 targets) array with NaN for sources the attack cannot use}. base: per-target baseline to subtract."""
    res = {}
    for s, d in tr.items():
        M = np.full((len(NAMES), len(NAMES)), np.nan)
        for i, src in enumerate(NAMES):
            k = f"{attack}|{src}"
            if k in d["raw"]:
                M[i] = d["raw"][k].mean(0)
        if base is not None:
            M = np.clip(M - base[None, :], 0.0, None)
        res[s] = M
    return res


def boot_matrix(tr, attack, B=500, seed=0, base=None):
    """Hierarchical bootstrap (seeds, then samples within seed) of the mean transfer matrix -> (mean, lo, hi)."""
    rng = np.random.RandomState(seed)
    seeds = list(tr)
    means = []
    for _ in range(B):
        ss = rng.choice(seeds, len(seeds))
        Ms = []
        for s in ss:
            d = tr[s]["raw"]; n = next(iter(d.values())).shape[0]
            ii = rng.randint(0, n, n)
            M = np.full((len(NAMES), len(NAMES)), np.nan)
            for i, src in enumerate(NAMES):
                k = f"{attack}|{src}"
                if k in d:
                    M[i] = d[k][ii].mean(0)
            Ms.append(M)
        Mm = np.nanmean(np.stack(Ms), 0)
        means.append(np.clip(Mm - base[None, :], 0.0, None) if base is not None else Mm)
    means = np.stack(means)
    pt = np.nanmean(np.stack(list(matrices(tr, attack, base).values())), 0)
    return pt, np.nanpercentile(means, 2.5, 0), np.nanpercentile(means, 97.5, 0)


def relative_transfer(M, min_direct=0.10):
    """R[s,t] = T[s,t]/T[s,s]; rows whose direct success < min_direct are dropped (NaN)."""
    R = M.copy()
    for i in range(len(NAMES)):
        d = M[i, i]
        if not np.isfinite(d) or d < min_direct:
            R[i] = np.nan
        else:
            R[i] = M[i] / d
    return R


def _delta(R, fam):
    w, c = [], []
    for i in range(len(NAMES)):
        for j in range(len(NAMES)):
            if i == j or not np.isfinite(R[i, j]):
                continue
            (w if fam[i] == fam[j] else c).append(R[i, j])
    if not w or not c:
        return np.nan, len(w), len(c)
    return float(np.mean(w) - np.mean(c)), len(w), len(c)


def family_permutation_test(M, min_direct=0.10):
    """Exact test: how extreme is (within - cross) relative transfer under all 1,680 assignments of models to three families of 3?"""
    R = relative_transfer(M, min_direct)
    obs, nw, nc = _delta(R, FAMS)
    labels = np.array(FAMS)
    seen, stats = set(), []
    idx = range(len(NAMES))
    for a in itertools.combinations(idx, 3):
        rest = [i for i in idx if i not in a]
        for b in itertools.combinations(rest, 3):
            c = tuple(i for i in rest if i not in b)
            key = frozenset([frozenset(a), frozenset(b), frozenset(c)])
            if key in seen:
                continue
            seen.add(key)
            fam = np.empty(len(NAMES), dtype=object)
            fam[list(a)], fam[list(b)], fam[list(c)] = "x", "y", "z"
            stats.append(_delta(R, fam)[0])
    stats = np.array([s for s in stats if np.isfinite(s)])
    p = float((np.sum(stats >= obs - 1e-12)) / len(stats))
    return dict(delta=obs, p_perm=p, n_within=nw, n_cross=nc, n_assignments=len(stats), within_mean=None)


def family_bootstrap_ci(tr, attack, B=500, seed=1, min_direct=0.10, base=None):
    rng = np.random.RandomState(seed)
    seeds = list(tr); ds = []
    for _ in range(B):
        ss = rng.choice(seeds, len(seeds))
        Ms = []
        for s in ss:
            d = tr[s]["raw"]; n = next(iter(d.values())).shape[0]; ii = rng.randint(0, n, n)
            M = np.full((len(NAMES), len(NAMES)), np.nan)
            for i, src in enumerate(NAMES):
                k = f"{attack}|{src}"
                if k in d:
                    M[i] = d[k][ii].mean(0)
            Ms.append(M)
        Mm = np.nanmean(np.stack(Ms), 0)
        if base is not None:
            Mm = np.clip(Mm - base[None, :], 0.0, None)
        ds.append(_delta(relative_transfer(Mm, min_direct), FAMS)[0])
    ds = np.array([x for x in ds if np.isfinite(x)])
    return float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def min_rho(curve, target):
    """Smallest rho (linear interpolation on the mean evasion curve) reaching `target`; NaN if never reached."""
    xs, ys = curve.index.values.astype(float), curve.values
    for i in range(len(xs)):
        if ys[i] >= target:
            if i == 0:
                return float(xs[0])
            return float(xs[i - 1] + (target - ys[i - 1]) * (xs[i] - xs[i - 1]) / max(ys[i] - ys[i - 1], 1e-12))
    return float("nan")
