import numpy as np, pandas as pd, torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score
from .config import RESULTS
from .data import load_dataset, feature_set
from .models import Prep, train_all, AEDetector, ae_err, NAMES, FAMILY

_CACHE = {}


def prepare(seed, which="robust", dataset="cic2018"):
    key = (seed, which, dataset)
    if key in _CACHE:
        return _CACHE[key]
    X, lab, feats = load_dataset(dataset)
    cols, _ = feature_set(feats, X, which)
    Xr = X[:, [feats.index(c) for c in cols]]
    y = (lab != "Benign").astype(np.int64)
    idx = np.arange(len(y))
    itr, irest = train_test_split(idx, test_size=0.4, random_state=seed, stratify=lab)
    iva, ite = train_test_split(irest, test_size=0.5, random_state=seed, stratify=lab[irest])
    prep = Prep().fit(Xr[itr])
    Z = prep.np(Xr)
    ctx = dict(seed=seed, which=which, dataset=dataset, cols=cols, X=Xr, y=y, lab=lab, itr=itr, iva=iva, ite=ite, prep=prep, Z=Z)
    _CACHE[key] = ctx
    return ctx


def get_models(ctx):
    Z, y = ctx["Z"], ctx["y"]
    tag = f"{ctx['dataset']}_{ctx['which']}"
    clfs, ae, times = train_all(Z[ctx["itr"]], y[ctx["itr"]], Z[ctx["iva"]], y[ctx["iva"]], ctx["seed"], tag)
    ben_va = Z[ctx["iva"]][y[ctx["iva"]] == 0]
    dets = {q: AEDetector(ae, ben_va, q) for q in (95.0, 99.0)}
    return clfs, ae, dets, times


def baseline_tables(ctx, clfs, dets, times):
    Z, y, lab, ite = ctx["Z"], ctx["y"], ctx["lab"], ctx["ite"]
    Zt, yt, lt = Z[ite], y[ite], lab[ite]
    rows, cls_rows = [], []
    for n in NAMES:
        m = clfs[n].margin(Zt); p = (m > 0).astype(int)
        tp = ((p == 1) & (yt == 1)).sum(); fp = ((p == 1) & (yt == 0)).sum(); fn = ((p == 0) & (yt == 1)).sum(); tn = ((p == 0) & (yt == 0)).sum()
        rec, fpr = tp / (tp + fn), fp / (fp + tn)
        ppv1 = rec * 0.01 / (rec * 0.01 + fpr * 0.99) if rec + fpr > 0 else 0
        rows.append(dict(seed=ctx["seed"], dataset=ctx["dataset"], features=ctx["which"], model=n, family=FAMILY[n], acc=(p == yt).mean(), precision=tp / max(tp + fp, 1),
                         recall=rec, f1=f1_score(yt, p), auc=roc_auc_score(yt, m), fpr=fpr, ppv_at_1pct_prevalence=ppv1, train_s=times.get(n, np.nan)))
        for l in sorted(set(lt)):
            mk = lt == l
            cls_rows.append(dict(seed=ctx["seed"], dataset=ctx["dataset"], features=ctx["which"], model=n, cls=l, n=int(mk.sum()),
                                 rate=float((p[mk] == 0).mean() if l == "Benign" else p[mk].mean())))
    e = ae_err(dets[99.0].ae, Zt)
    ae_rows = [dict(seed=ctx["seed"], features=ctx["which"], layer="AE", auc=roc_auc_score(yt, e), quantile=q,
                    recall=float(d.flag(Zt)[yt == 1].mean()), fpr=float(d.flag(Zt)[yt == 0].mean())) for q, d in dets.items()]
    return pd.DataFrame(rows), pd.DataFrame(cls_rows), pd.DataFrame(ae_rows)
