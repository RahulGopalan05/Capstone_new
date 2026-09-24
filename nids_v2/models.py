"""Preprocessing, the 9-classifier zoo (3 linear / 3 tree / 3 neural) and the autoencoder second layer."""
import json, pickle, time
import numpy as np, torch, torch.nn as nn, torch.optim as optim
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, roc_auc_score
import xgboost as xgb
from .config import MODELS

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FAMILY = {"LR": "Linear", "SVM": "Linear", "LR-L1": "Linear",
          "RF": "Tree", "XGB": "Tree", "ET": "Tree",
          "MLP-A": "Neural", "MLP-B": "Neural", "MLP-C": "Neural"}
NAMES = list(FAMILY)
GRAD_MODELS = ["LR", "SVM", "LR-L1", "MLP-A", "MLP-B", "MLP-C"]


class Prep:
    """signed log1p followed by z-scoring (fit on the training split only); differentiable in torch."""

    def fit(self, X):
        T = np.sign(X) * np.log1p(np.abs(X))
        self.mu, self.sd = T.mean(0), T.std(0) + 1e-8
        self.mu_t = torch.tensor(self.mu, dtype=torch.float64, device=DEV)
        self.sd_t = torch.tensor(self.sd, dtype=torch.float64, device=DEV)
        return self

    def np(self, X):
        return ((np.sign(X) * np.log1p(np.abs(X)) - self.mu) / self.sd).astype(np.float32)

    def torch(self, x):
        z = (torch.sign(x) * torch.log1p(x.abs()) - self.mu_t) / self.sd_t
        return z.float()


def _mlp(d, kind):
    if kind == "A":
        layers, p = [], d
        for h in (256, 128, 64, 32):
            layers += [nn.Linear(p, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.3)]; p = h
    elif kind == "B":
        layers, p = [], d
        for h in (512, 256):
            layers += [nn.Linear(p, h), nn.LayerNorm(h), nn.LeakyReLU(0.1), nn.Dropout(0.2)]; p = h
    else:
        layers, p = [], d
        for h in (64, 32):
            layers += [nn.Linear(p, h), nn.ELU(), nn.Dropout(0.1)]; p = h
    layers.append(nn.Linear(p, 1))
    return nn.Sequential(*layers)


class Autoencoder(nn.Module):
    def __init__(self, d, latent=16):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, latent), nn.ReLU())
        self.dec = nn.Sequential(nn.Linear(latent, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, d))

    def forward(self, z):
        return self.dec(self.enc(z))

    def err(self, z):
        return ((z - self.forward(z)) ** 2).mean(1)


def _train_torch(net, Ztr, ytr, Zva, yva, seed, epochs=60, bs=1024, lr=1e-3, patience=8, ae=False):
    torch.manual_seed(seed)
    net = net.to(DEV)
    opt = optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    Zt, Zv = torch.tensor(Ztr, device=DEV), torch.tensor(Zva, device=DEV)
    yt = None if ae else torch.tensor(ytr, dtype=torch.float32, device=DEV)
    yv = None if ae else torch.tensor(yva, dtype=torch.float32, device=DEV)
    lossf = nn.BCEWithLogitsLoss()
    best, wait, state = 1e18, 0, None
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Zt), device=DEV, generator=g)
        for i in range(0, len(Zt), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = ((net(Zt[idx]) - Zt[idx]) ** 2).mean() if ae else lossf(net(Zt[idx]).squeeze(1), yt[idx])
            loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = ((net(Zv) - Zv) ** 2).mean().item() if ae else lossf(net(Zv).squeeze(1), yv).item()
        sched.step(vl)
        if vl < best - 1e-5:
            best, wait, state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience: break
    net.load_state_dict(state)
    return net.eval()


class Clf:
    """Uniform wrapper. margin(Z): attack margin (>0 => flagged as attack). torch_margin available for differentiable models."""

    def __init__(self, name, obj, kind):
        self.name, self.obj, self.kind, self.family = name, obj, kind, FAMILY.get(name, "Other")

    def margin(self, Z):
        if self.kind == "torch":
            with torch.no_grad():
                out = []
                for i in range(0, len(Z), 65536):
                    out.append(self.obj(torch.as_tensor(Z[i:i + 65536], device=DEV)).squeeze(1).cpu().numpy())
            return np.concatenate(out)
        if self.kind == "linear":
            return Z @ self.obj["w"] + self.obj["b"]
        p = np.clip(self.obj.predict_proba(Z)[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def predict(self, Z):
        return (self.margin(Z) > 0).astype(np.int64)

    flag = predict

    def torch_margin(self, Zt):
        if self.kind == "torch":
            return self.obj(Zt).squeeze(1)
        if self.kind == "linear":
            return Zt @ self.obj["w_t"] + self.obj["b_t"]
        raise ValueError(f"{self.name} is not differentiable")

    @property
    def differentiable(self):
        return self.kind in ("torch", "linear")


def _linear(w, b):
    w, b = np.asarray(w, dtype=np.float32).ravel(), float(np.asarray(b).ravel()[0])
    return {"w": w, "b": b, "w_t": torch.tensor(w, device=DEV), "b_t": torch.tensor(b, device=DEV)}


HP_FILE = MODELS / "hyperparams.json"


def _select_hp(Ztr, ytr, Zva, yva):
    """Small validation-set grid, run once (seed 42) and cached."""
    if HP_FILE.exists():
        return json.loads(HP_FILE.read_text())
    hp = {}
    def best(fit, grid, key):
        sc = {c: f1_score(yva, fit(c).predict(Zva)) for c in grid}
        hp[key] = max(sc, key=sc.get); print(f"  hp {key}: {sc} -> {hp[key]}", flush=True)
    best(lambda c: LogisticRegression(C=c, max_iter=3000).fit(Ztr, ytr), [0.1, 1.0, 10.0], "LR_C")
    best(lambda c: LinearSVC(C=c, max_iter=20000).fit(Ztr, ytr), [0.01, 0.1, 1.0], "SVM_C")
    best(lambda a: SGDClassifier(loss="log_loss", penalty="l1", alpha=a, max_iter=300, tol=1e-4, random_state=0).fit(Ztr, ytr), [1e-6, 1e-5, 1e-4], "LR1_alpha")
    best(lambda d: xgb.XGBClassifier(n_estimators=300, max_depth=d, learning_rate=0.1, tree_method="hist", n_jobs=12, verbosity=0).fit(Ztr, ytr),
         [4, 6, 8, 10], "XGB_depth")
    best(lambda d: RandomForestClassifier(n_estimators=150, max_depth=d, n_jobs=12, random_state=0).fit(Ztr, ytr), [12, 20, None], "RF_depth")
    HP_FILE.write_text(json.dumps(hp))
    return hp


def train_all(Ztr, ytr, Zva, yva, seed, tag):
    """Train (or load) the 9 classifiers + AE for one seed. Returns dict name->Clf and the AE."""
    path = MODELS / f"zoo_{tag}_s{seed}.pkl"
    d = Ztr.shape[1]
    hp = _select_hp(Ztr, ytr, Zva, yva)
    if path.exists():
        blob = pickle.load(open(path, "rb"))
    else:
        blob, times = {}, {}
        def timed(k, f):
            t = time.time(); r = f(); times[k] = round(time.time() - t, 1); print(f"  [{tag} s{seed}] {k} {times[k]}s", flush=True); return r
        lr = timed("LR", lambda: LogisticRegression(C=hp["LR_C"], max_iter=3000, random_state=seed).fit(Ztr, ytr))
        blob["LR"] = (lr.coef_, lr.intercept_)
        sv = timed("SVM", lambda: LinearSVC(C=hp["SVM_C"], max_iter=20000, random_state=seed).fit(Ztr, ytr))
        blob["SVM"] = (sv.coef_, sv.intercept_)
        l1 = timed("LR-L1", lambda: SGDClassifier(loss="log_loss", penalty="l1", alpha=hp["LR1_alpha"], max_iter=300, tol=1e-4, random_state=seed).fit(Ztr, ytr))
        blob["LR-L1"] = (l1.coef_, l1.intercept_)
        blob["RF"] = timed("RF", lambda: RandomForestClassifier(n_estimators=200, max_depth=hp["RF_depth"], n_jobs=12, random_state=seed).fit(Ztr, ytr))
        blob["XGB"] = timed("XGB", lambda: xgb.XGBClassifier(n_estimators=300, max_depth=hp["XGB_depth"], learning_rate=0.1, tree_method="hist",
                                                             n_jobs=12, verbosity=0, random_state=seed).fit(Ztr, ytr))
        blob["ET"] = timed("ET", lambda: ExtraTreesClassifier(n_estimators=200, max_depth=None, min_samples_leaf=2, n_jobs=12, random_state=seed).fit(Ztr, ytr))
        for nm, kind in (("MLP-A", "A"), ("MLP-B", "B"), ("MLP-C", "C")):
            net = timed(nm, lambda: _train_torch(_mlp(d, kind), Ztr, ytr, Zva, yva, seed))
            blob[nm] = {k: v.cpu() for k, v in net.state_dict().items()}
        ae = timed("AE", lambda: _train_torch(Autoencoder(d), Ztr[ytr == 0], None, Zva[yva == 0], None, seed, ae=True))
        blob["AE"] = {k: v.cpu() for k, v in ae.state_dict().items()}
        blob["_times"] = times
        pickle.dump(blob, open(path, "wb"))
    clfs = {}
    for nm in ("LR", "SVM", "LR-L1"):
        clfs[nm] = Clf(nm, _linear(*blob[nm]), "linear")
    for nm in ("RF", "XGB", "ET"):
        clfs[nm] = Clf(nm, blob[nm], "sk")
    for nm, kind in (("MLP-A", "A"), ("MLP-B", "B"), ("MLP-C", "C")):
        net = _mlp(d, kind); net.load_state_dict(blob[nm]); clfs[nm] = Clf(nm, net.to(DEV).eval(), "torch")
    ae = Autoencoder(d); ae.load_state_dict(blob["AE"]); ae = ae.to(DEV).eval()
    for p in ae.parameters(): p.requires_grad_(False)
    for nm in ("MLP-A", "MLP-B", "MLP-C"):
        for p in clfs[nm].obj.parameters(): p.requires_grad_(False)
    return clfs, ae, blob.get("_times", {})


@torch.no_grad()
def ae_err(ae, Z):
    out = []
    for i in range(0, len(Z), 65536):
        out.append(ae.err(torch.as_tensor(Z[i:i + 65536], device=DEV)).cpu().numpy())
    return np.concatenate(out)


class AEDetector:
    """Anomaly layer: flags a flow when reconstruction error exceeds the benign-validation quantile."""

    differentiable = True

    def __init__(self, ae, Zva_benign, q=99.0):
        self.ae, self.q = ae, q
        self.thr = float(np.percentile(ae_err(ae, Zva_benign), q))

    def flag(self, Z):
        return (ae_err(self.ae, Z) > self.thr).astype(np.int64)

    def margin(self, Z):
        return ae_err(self.ae, Z) / self.thr - 1.0

    def torch_margin(self, Zt):
        return self.ae.err(Zt) / self.thr - 1.0
