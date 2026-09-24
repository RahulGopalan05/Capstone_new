"""Defence evaluation: constraint-aware adversarial training (MLP-A) and adversarial-example retraining (XGB)."""
import pickle, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.optim as optim
import xgboost as xgb
from sklearn.metrics import f1_score
from . import attacks as A, experiments as E
from .models import Clf, _mlp, DEV, NAMES
from .config import RUNS, MODELS


def _eval(S, clf, schema, tag, S_ref=None, extra_layer2=None):
    """Clean quality + evasion under white-box (PGD-strong), black-box (GCS, GA) attacks at the training budget and at larger budgets,
    plus a control: FPR on benign flows that receive the same kind of perturbation (guards against 'flag anything that looks modified')."""
    ctx, prep = S["ctx"], S["ctx"]["prep"]
    Zt, yt = ctx["Z"][ctx["ite"]], ctx["y"][ctx["ite"]]
    p = clf.predict(Zt)
    row = dict(seed=S["seed"], model=tag, f1=f1_score(yt, p), fpr=float(((p == 1) & (yt == 0)).sum() / (yt == 0).sum()),
               recall=float(((p == 1) & (yt == 1)).sum() / (yt == 1).sum()))
    x0 = S["x0"]
    Z0 = prep.np(x0.cpu().numpy())
    row["clean_evasion"] = float((clf.margin(Z0) <= 0).mean())
    ev = lambda x: float((clf.margin(prep.np(x.cpu().numpy())) <= 0).mean())
    obj = A.Objective(schema, prep, clf, None, beta=0.0)
    if clf.differentiable:
        row["PGD40"] = ev(A.pgd(schema, obj, x0, K=40, seed=1)[0])
        row["PGD100x5"] = ev(A.pgd(schema, obj, x0, K=100, seed=2, restarts=5)[0])
    row["GCS"] = ev(A.gcs(schema, obj, x0, seed=3)[0])
    row["GA"] = ev(A.ga(schema, obj, x0, seed=4)[0])
    for rho in (0.5, 1.0):
        sch = E.schema_for(S, rho)
        o = A.Objective(sch, prep, clf, None, beta=0.0)
        row[f"GCS_rho{rho}"] = ev(A.gcs(sch, o, x0, seed=5)[0])
        if clf.differentiable:
            row[f"PGD100x5_rho{rho}"] = ev(A.pgd(sch, o, x0, K=100, seed=6, restarts=5)[0])
    # benign-perturbation control
    ben = ctx["ite"][yt == 0]
    xb = torch.tensor(ctx["X"][np.random.RandomState(S["seed"]).choice(ben, 5000, replace=False)], dtype=torch.float64, device=DEV)
    g = torch.Generator(device=DEV); g.manual_seed(S["seed"])
    ub = torch.where(torch.rand(len(xb), schema.k, device=DEV, generator=g) > 0.5, schema.u_hi, schema.u_lo).double()
    row["benign_fpr_clean"] = float((clf.margin(prep.np(xb.cpu().numpy())) > 0).mean())
    row["benign_fpr_perturbed"] = float((clf.margin(prep.np(schema.apply(xb, ub, finalize=True).cpu().numpy())) > 0).mean())
    return row


def adv_train_mlp(S, seed, epochs=15, K=10, rhos=(0.1, 0.2, 0.3), bs=1024, benign_aug=False):
    ctx, prep = S["ctx"], S["ctx"]["prep"]
    torch.manual_seed(seed)
    Xtr = torch.tensor(ctx["X"][ctx["itr"]], dtype=torch.float64, device=DEV)
    ytr = torch.tensor(ctx["y"][ctx["itr"]], dtype=torch.float32, device=DEV)
    d = Xtr.shape[1]
    net = _mlp(d, "A").to(DEV)
    clf = Clf("MLP-A", net, "torch")
    opt = optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    schemas = {r: E.schema_for(S, r) for r in rhos}
    lossf = nn.BCEWithLogitsLoss()
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(len(Xtr), device=DEV, generator=g)
        tot = 0.0; t0 = time.time()
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            xb, yb = Xtr[idx], ytr[idx]
            att = yb == 1
            rho = rhos[int(torch.randint(len(rhos), (1,), generator=g, device=DEV))]
            net.eval()
            for p_ in net.parameters(): p_.requires_grad_(False)
            obj = A.Objective(schemas[rho], prep, clf, None, beta=0.0)
            xadv, _ = A.pgd(schemas[rho], obj, xb[att], K=K, seed=int(idx[0]))
            for p_ in net.parameters(): p_.requires_grad_(True)
            net.train()
            parts, labs = [prep.torch(xb), prep.torch(xadv)], [yb, torch.ones(len(xadv), device=DEV)]
            if benign_aug:
                xben = xb[~att]
                sch = schemas[rho]
                ub = torch.where(torch.rand(len(xben), sch.k, device=DEV, generator=g) > 0.5, sch.u_hi, sch.u_lo).double()
                parts.append(prep.torch(sch.apply(xben, ub, finalize=True))); labs.append(torch.zeros(len(xben), device=DEV))
            xin, yin = torch.cat(parts, 0), torch.cat(labs, 0)
            opt.zero_grad(); loss = lossf(net(xin).squeeze(1), yin); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        print(f"  [AT-MLP s{seed}] epoch {ep+1}/{epochs} loss={tot/len(Xtr):.4f} {time.time()-t0:.0f}s", flush=True)
    net.eval()
    for p_ in net.parameters(): p_.requires_grad_(False)
    return clf


def adv_retrain_tree(S, seed, base_clf, rounds=2, n_aug=6000, rho=0.3, benign_aug=False):
    ctx, prep = S["ctx"], S["ctx"]["prep"]
    itr, y, X, Z = ctx["itr"], ctx["y"], ctx["X"], ctx["Z"]
    rng = np.random.RandomState(seed)
    att_rows = itr[y[itr] == 1]
    schema = E.schema_for(S, rho)
    Zaug, yaug, cur = [], [], base_clf
    hp = dict(n_estimators=300, max_depth=10, learning_rate=0.1, tree_method="hist", n_jobs=12, verbosity=0)
    for r in range(rounds):
        pick = rng.choice(att_rows, n_aug, replace=False)
        x0 = torch.tensor(X[pick], dtype=torch.float64, device=DEV)
        obj = A.Objective(schema, prep, cur, None, beta=0.0)
        xadv, _ = A.gcs(schema, obj, x0, seed=seed + r)
        Zaug.append(prep.np(xadv.cpu().numpy())); yaug.append(np.ones(len(xadv), dtype=np.int64))
        if benign_aug:
            ben_rows = rng.choice(itr[y[itr] == 0], n_aug, replace=False)
            xb = torch.tensor(X[ben_rows], dtype=torch.float64, device=DEV)
            gg = torch.Generator(device=DEV); gg.manual_seed(seed + 100 + r)
            ub = torch.where(torch.rand(len(xb), schema.k, device=DEV, generator=gg) > 0.5, schema.u_hi, schema.u_lo).double()
            Zaug.append(prep.np(schema.apply(xb, ub, finalize=True).cpu().numpy())); yaug.append(np.zeros(len(xb), dtype=np.int64))
        Ztr = np.concatenate([Z[itr]] + Zaug); ytr = np.concatenate([y[itr]] + yaug)
        m = xgb.XGBClassifier(random_state=seed, **hp).fit(Ztr, ytr)
        cur = Clf(f"XGB-adv{r+1}", m, "sk")
        print(f"  [AT-XGB s{seed}] round {r+1} done", flush=True)
    return cur


def run(seed):
    out = RUNS / f"defense_robust_s{seed}.csv"
    if out.exists():
        return
    S = E.setup(seed)
    schema = E.schema_for(S, 0.3)
    rows = []
    base = S["clfs"]["MLP-A"]
    rows.append(_eval(S, base, schema, "MLP-A (standard)"))
    at = adv_train_mlp(S, seed)
    rows.append(_eval(S, at, schema, "MLP-A (adv. trained)"))
    at2 = adv_train_mlp(S, seed, benign_aug=True)
    rows.append(_eval(S, at2, schema, "MLP-A (adv. trained + benign aug.)"))
    xg = S["clfs"]["XGB"]
    rows.append(_eval(S, xg, schema, "XGB (standard)"))
    rows.append(_eval(S, adv_retrain_tree(S, seed, xg), schema, "XGB (adv. retrained)"))
    rows.append(_eval(S, adv_retrain_tree(S, seed, xg, benign_aug=True), schema, "XGB (adv. retrained + benign aug.)"))
    # transfer of stored adversarial examples onto the defended models
    tr = pickle.load(open(MODELS / f"transfer_cic2018_robust_s{seed}.pkl", "rb"))
    prep = S["ctx"]["prep"]
    d = pd.DataFrame(rows)
    d.to_csv(out, index=False)
    # transfer table: standard vs defended MLP-A as *targets* of PGD/GCS/GA examples crafted on other sources
    tt = []
    for key, adv in tr["adv"].items():
        atk, src = key.split("|")
        Z = prep.np(adv)
        tt.append(dict(seed=seed, attack=atk, source=src, MLP_std=float((base.margin(Z) <= 0).mean()), MLP_at=float((at.margin(Z) <= 0).mean()), MLP_at_benign_aug=float((at2.margin(Z) <= 0).mean())))
    pd.DataFrame(tt).to_csv(RUNS / f"defense_transfer_robust_s{seed}.csv", index=False)
    print(d.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    for s in [int(x) for x in sys.argv[1].split(",")]:
        run(s)
