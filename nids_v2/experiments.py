"""Per-seed experiments. Every attack is evaluated only on test-set attack flows that ALL nine classifiers
detect on clean input, so clean evasion is 0 by construction and every reported rate is attack-induced."""
import sys, time, pickle, zlib
import numpy as np, pandas as pd, torch
from . import pipeline as P, attacks as A
from .constraints import Schema
from .models import NAMES, FAMILY, GRAD_MODELS, DEV
from .config import RUNS, MODELS, OUTCOMES

RHOS = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]


def setup(seed, which="robust", n_adv=1000, dataset="cic2018"):
    ctx = P.prepare(seed, which, dataset)
    clfs, ae, dets, times = P.get_models(ctx)
    Zt, yt = ctx["Z"][ctx["ite"]], ctx["y"][ctx["ite"]]
    att = np.where(yt == 1)[0]
    ok = np.all([clfs[n].predict(Zt[att]) == 1 for n in NAMES], axis=0)
    cand = ctx["ite"][att[ok]]
    chosen = np.random.RandomState(seed).choice(cand, min(n_adv, len(cand)), replace=False)
    x0 = torch.tensor(ctx["X"][chosen], dtype=torch.float64, device=DEV)
    return dict(seed=seed, ctx=ctx, clfs=clfs, dets=dets, det=dets[95.0], x0=x0, idx=chosen, labels=ctx["lab"][chosen],
                n_candidates=int(ok.sum()), n_attack_test=int(len(att)))


def schema_for(S, rho, mode="constrained"):
    c = S["ctx"]
    return Schema(c["cols"], c["X"][c["itr"]], rho=rho, mode=mode, device=DEV)


def outcomes(S, x_adv):
    Z = S["ctx"]["prep"].np(x_adv.cpu().numpy())
    ev = np.stack([S["clfs"][n].margin(Z) <= 0 for n in NAMES], 1)
    return ev, S["det"].flag(Z)


def craft(S, schema, atk, src, beta=0.0, use_clf=True, tag=0, layer2=None):
    obj = A.Objective(schema, S["ctx"]["prep"], S["clfs"][src], layer2 if layer2 is not None else S["det"], beta=beta, use_clf=use_clf)
    seed = S["seed"] * 100003 + zlib.crc32(repr((atk, src, tag)).encode()) % 9973
    t = time.time()
    x_adv, q = A.ATTACKS[atk](schema, obj, S["x0"], seed=seed)
    return x_adv, q, time.time() - t


def exp_transfer(S, rho=0.3):
    schema = schema_for(S, rho)
    rows, raw, advs = [], {}, {}
    for atk in ("FGSM", "PGD", "GA", "GCS"):
        for src in NAMES:
            if atk in A.WHITEBOX and not S["clfs"][src].differentiable:
                continue
            x_adv, q, dt = craft(S, schema, atk, src)
            ev, aef = outcomes(S, x_adv)
            viol = schema.validate(S["x0"], x_adv)
            raw[f"{atk}|{src}"] = ev; advs[f"{atk}|{src}"] = x_adv.cpu().numpy()
            for j, tgt in enumerate(NAMES):
                rows.append(dict(seed=S["seed"], attack=atk, source=src, target=tgt, src_family=FAMILY[src], tgt_family=FAMILY[tgt],
                                 rate=float(ev[:, j].mean()), queries=q, secs=dt, invalid=viol["ANY violation"],
                                 realised_rel_med=viol["_realised max relative change (median)"]))
            print(f"  [s{S['seed']}] transfer {atk:5s} {src:5s} direct={ev[:, NAMES.index(src)].mean():.3f} q={q} {dt:.1f}s invalid={viol['ANY violation']:.3f}", flush=True)
    pickle.dump(dict(raw=raw, adv=advs, idx=S["idx"], labels=S["labels"]), open(MODELS / f"transfer_{S['ctx']['dataset']}_{S['ctx']['which']}_s{S['seed']}.pkl", "wb"))
    np.savez_compressed(OUTCOMES / f"transfer_{S['ctx']['dataset']}_{S['ctx']['which']}_s{S['seed']}.npz", idx=S["idx"], labels=S["labels"],
                        **{"raw__" + k.replace("|", "__"): v for k, v in raw.items()})
    return pd.DataFrame(rows)


def exp_random(S, rho=0.3, reps=5):
    """Control: random feasible perturbations at the same budget (no optimisation). Transfer must be judged net of this."""
    schema = schema_for(S, rho)
    g = torch.Generator(device=DEV); g.manual_seed(S["seed"])
    n, rows = len(S["x0"]), []
    for kind in ("uniform", "corner"):
        for rep in range(reps):
            u = schema.sample_u(n, g) if kind == "uniform" else torch.where(torch.rand(n, schema.k, device=DEV, generator=g) > 0.5, schema.u_hi, schema.u_lo).double()
            ev, aef = outcomes(S, schema.apply(S["x0"], u, finalize=True))
            for j, tgt in enumerate(NAMES):
                rows.append(dict(seed=S["seed"], kind=kind, rep=rep, target=tgt, rate=float(ev[:, j].mean())))
            rows.append(dict(seed=S["seed"], kind=kind, rep=rep, target="AE95", rate=float((aef == 0).mean())))
    return pd.DataFrame(rows)


def exp_strength(S, rho=0.3):
    """Convergence check: evasion of the attacked model as the attack budget grows."""
    schema = schema_for(S, rho)
    prep = S["ctx"]["prep"]
    rows = []
    def ev_of(src, x):
        return float((S["clfs"][src].margin(prep.np(x.cpu().numpy())) <= 0).mean())
    for src in ("LR", "MLP-A", "XGB", "RF", "ET"):
        obj = A.Objective(schema, prep, S["clfs"][src], None, beta=0.0)
        if S["clfs"][src].differentiable:
            for K, r in ((5, 1), (10, 1), (20, 1), (40, 1), (100, 1), (200, 1), (100, 5), (100, 20)):
                x, q = A.pgd(schema, obj, S["x0"], K=K, restarts=r, seed=S["seed"])
                rows.append(dict(seed=S["seed"], source=src, attack="PGD", setting=f"K={K},r={r}", budget=K * r, evasion=ev_of(src, x)))
        for rd in (1, 2, 3, 5, 8):
            x, q = A.gcs(schema, obj, S["x0"], rounds=rd, seed=S["seed"])
            rows.append(dict(seed=S["seed"], source=src, attack="GCS", setting=f"rounds={rd}", budget=q, evasion=ev_of(src, x)))
        for P_, G_ in ((10, 10), (20, 20), (30, 30), (60, 60), (100, 100)):
            x, q = A.ga(schema, obj, S["x0"], P=P_, G=G_, seed=S["seed"])
            rows.append(dict(seed=S["seed"], source=src, attack="GA", setting=f"P={P_},G={G_}", budget=q, evasion=ev_of(src, x)))
        print(f"  [s{S['seed']}] strength {src} done", flush=True)
    return pd.DataFrame(rows)


def exp_multilayer(S, rho=0.3):
    """Equal-budget comparison of standard / adaptive / second-layer-only attacks against two-layer defences."""
    schema = schema_for(S, rho)
    prep = S["ctx"]["prep"]
    Z0 = prep.np(S["x0"].cpu().numpy())
    variants = [("std", dict(beta=0.0, use_clf=True)), ("adaptive_b1", dict(beta=1.0, use_clf=True)),
                ("adaptive_b3", dict(beta=3.0, use_clf=True)), ("layer2_only", dict(beta=1.0, use_clf=False))]
    configs = [(src, "AE95", S["dets"][95.0]) for src in NAMES]
    configs += [(src, "AE99", S["dets"][99.0]) for src in ("LR", "MLP-A", "XGB")]
    configs += [(a, f"CLF:{b}", S["clfs"][b]) for a, b in (("MLP-A", "XGB"), ("XGB", "MLP-A"), ("LR", "RF"), ("RF", "LR"), ("MLP-B", "ET"))]
    rows = []
    for src, l2name, layer2 in configs:
        l2_clean = 1.0 - float(layer2.flag(Z0).mean())
        both_diff = S["clfs"][src].differentiable and layer2.differentiable
        for atk in (("PGD", "GCS") if both_diff else ("GCS",)):
            for vname, kw in variants:
                if vname == "layer2_only" and atk == "PGD" and not layer2.differentiable:
                    continue
                x_adv, q, dt = craft(S, schema, atk, src, tag=(vname, l2name), layer2=layer2, **kw)
                Z = prep.np(x_adv.cpu().numpy())
                c_ev = S["clfs"][src].margin(Z) <= 0
                l2_ev = layer2.flag(Z) == 0
                rows.append(dict(seed=S["seed"], first=src, layer2=l2name, attack=atk, variant=vname, first_evade=c_ev.mean(), layer2_evade=l2_ev.mean(),
                                 both_evade=(c_ev & l2_ev).mean(), layer2_evade_clean=l2_clean, queries=q, secs=dt,
                                 invalid=schema.validate(S["x0"], x_adv)["ANY violation"]))
                print(f"  [s{S['seed']}] ML {src:5s}+{l2name:8s} {atk:3s} {vname:11s} first={c_ev.mean():.3f} l2={l2_ev.mean():.3f} both={(c_ev & l2_ev).mean():.3f}", flush=True)
    return pd.DataFrame(rows)


def exp_epsilon(S):
    rows = []
    for rho in RHOS:
        schema = schema_for(S, rho)
        g = torch.Generator(device=DEV); g.manual_seed(S["seed"] * 7 + int(rho * 100))
        n = len(S["x0"])
        for kind in ("uniform", "corner"):
            ev_r = []
            for rep in range(3):
                u = schema.sample_u(n, g) if kind == "uniform" else torch.where(torch.rand(n, schema.k, device=DEV, generator=g) > 0.5, schema.u_hi, schema.u_lo).double()
                ev_r.append(outcomes(S, schema.apply(S["x0"], u, finalize=True))[0].mean(0))
            for j, src in enumerate(NAMES):
                rows.append(dict(seed=S["seed"], rho=rho, source=src, attack=f"RAND-{kind}", evasion=float(np.mean([e[j] for e in ev_r])), queries=1))
        for src in NAMES:
            for atk in (("PGD", "GCS") if S["clfs"][src].differentiable else ("GCS",)):
                x_adv, q, dt = craft(S, schema, atk, src, tag=rho)
                ev, _ = outcomes(S, x_adv)
                rows.append(dict(seed=S["seed"], rho=rho, source=src, attack=atk, evasion=float(ev[:, NAMES.index(src)].mean()), queries=q))
        print(f"  [s{S['seed']}] epsilon sweep rho={rho} done", flush=True)
    return pd.DataFrame(rows)


def exp_loose(S, rho=0.3):
    """Ablation: the usual unconstrained feature-space threat model (all features free, no derived-feature handling),
    against our feasible attacker. Both variants' output is validated against the CONSTRAINED schema's capability
    model (free/frozen features, directions, budget) rather than whichever schema produced the sample - otherwise
    the loose schema trivially has no frozen features to violate (everything is free by its own definition), which
    silently hides most of what "unconstrained" actually violates."""
    rows = []
    ref_schema = schema_for(S, rho, "constrained")
    for mode in ("loose", "constrained"):
        schema = schema_for(S, rho, mode)
        for src in NAMES:
            for atk in (("PGD", "GCS") if S["clfs"][src].differentiable else ("GCS",)):
                x_adv, q, dt = craft(S, schema, atk, src, tag=mode)
                ev, _ = outcomes(S, x_adv)
                v = ref_schema.validate(S["x0"], x_adv)
                row = dict(seed=S["seed"], mode=mode, source=src, attack=atk, evasion=float(ev[:, NAMES.index(src)].mean()), queries=q)
                row.update({k: val for k, val in v.items() if not k.startswith("_")})
                rows.append(row)
        print(f"  [s{S['seed']}] loose-vs-constrained {mode} done", flush=True)
    return pd.DataFrame(rows)


def main(seeds, which="robust", parts=("transfer", "random", "multilayer", "epsilon", "loose", "strength"), dataset="cic2018"):
    key = which if dataset == "cic2018" else f"{dataset}_{which}"
    for s in seeds:
        t0 = time.time()
        S = setup(s, which, dataset=dataset)
        print(f"seed {s}: {len(S['idx'])} attack samples ({S['n_candidates']} candidates of {S['n_attack_test']} test attacks)", flush=True)
        fns = dict(transfer=exp_transfer, multilayer=exp_multilayer, epsilon=exp_epsilon, loose=exp_loose, random=exp_random, strength=exp_strength)
        for p in parts:
            out = RUNS / f"{p}_{key}_s{s}.csv"
            if out.exists():
                continue
            fns[p](S).to_csv(out, index=False)
        print(f"seed {s} finished in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    seeds = [int(x) for x in sys.argv[1].split(",")]
    parts = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 and sys.argv[2] != "all" else ("transfer", "random", "multilayer", "epsilon", "loose", "strength")
    main(seeds, parts=parts, dataset=sys.argv[3] if len(sys.argv) > 3 else "cic2018")
