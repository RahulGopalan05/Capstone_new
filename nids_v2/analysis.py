"""Aggregate per-seed results into paper tables (CSV + LaTeX) and figures (PDF + PNG)."""
import glob, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, FixedLocator
from . import stats as ST
from .config import RESULTS, RUNS, FIGS
from .models import NAMES, FAMILY, GRAD_MODELS

TAB = RESULTS / "tables"; TAB.mkdir(exist_ok=True)
FAMCOL = {"Linear": "#2a78d6", "Tree": "#eb6834", "Neural": "#1baf7a"}
FAMMARK = {"Linear": "o", "Tree": "s", "Neural": "^"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dcdcd6"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                     "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42})


def savefig(fig, name):
    fig.savefig(FIGS / f"{name}.pdf"); fig.savefig(FIGS / f"{name}.png", dpi=300); plt.close(fig)


def save_table(df, name, float_format="%.3f"):
    df.to_csv(TAB / f"{name}.csv", index=False)
    (TAB / f"{name}.tex").write_text(df.to_latex(index=False, float_format=lambda v: float_format % v, escape=True))
    return df


def load(prefix, key="robust"):
    fs = sorted(glob.glob(str(RUNS / f"{prefix}_{key}_s*.csv")))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def ms(x):
    return f"{np.mean(x):.3f} ± {np.std(x, ddof=1) if len(x) > 1 else 0:.3f}"


# ------------------------------------------------------------------ tables
def t_dataset():
    from .data import selection_table
    out = []
    for name in ("cic2018", "cic2017"):
        try:
            t = selection_table(name).reset_index().rename(columns={"label": "class"}); t.insert(0, "dataset", name); out.append(t)
        except Exception as e:
            print("dataset audit skipped for", name, e)
    df = pd.concat(out); save_table(df, "dataset_audit")
    return df


def t_baseline(key="robust"):
    b = load("baseline", key)
    if b.empty: return b
    g = b.groupby(["model", "family"], sort=False)
    df = pd.DataFrame({m: g[m].apply(ms) for m in ("f1", "auc", "recall", "fpr", "ppv_at_1pct_prevalence")}).reset_index()
    df["n_seeds"] = b.seed.nunique()
    return save_table(df, f"baseline_{key}")


def t_perclass(key="robust"):
    c = load("baseline_perclass", key)
    if c.empty: return c
    p = c.groupby(["cls", "model"]).rate.mean().unstack()[NAMES].reset_index()
    return save_table(p, f"perclass_{key}", "%.2f")


def transfer_data(key="robust"):
    ds, which = ("cic2018", key) if not key.startswith("cic2017") else ("cic2017", key.split("_", 1)[1])
    return ST.load_transfer(list(range(40, 60)), ds, which)


def t_transfer(key="robust"):
    tr = transfer_data(key)
    if not tr: return None
    base = ST.random_baseline(key)
    pd.DataFrame({"target": NAMES, "random_perturbation_evasion": base}).to_csv(TAB / f"random_baseline_{key}.csv", index=False)
    fam_rows, direct_rows, mats = [], [], {}
    for basis, b in (("net_of_random", base), ("raw", None)):
        for atk in ("FGSM", "PGD", "GA", "GCS"):
            pt, lo, hi = ST.boot_matrix(tr, atk, base=b)
            if basis == "net_of_random":
                mats[atk] = (pt, lo, hi)
            pd.DataFrame(pt, index=NAMES, columns=NAMES).to_csv(TAB / f"transfer_{atk}_{basis}_{key}.csv")
            for i, s_ in enumerate(NAMES):
                if np.isfinite(pt[i, i]):
                    direct_rows.append(dict(basis=basis, attack=atk, model=s_, family=FAMILY[s_], direct_evasion=pt[i, i], ci_lo=lo[i, i], ci_hi=hi[i, i]))
            M = np.nanmean(np.stack(list(ST.matrices(tr, atk, b).values())), 0)
            r = ST.family_permutation_test(M)
            if np.isfinite(r["delta"]):
                lo_, hi_ = ST.family_bootstrap_ci(tr, atk, base=b)
                R = ST.relative_transfer(M)
                w = np.nanmean([R[i, j] for i in range(9) for j in range(9) if i != j and FAMILY[NAMES[i]] == FAMILY[NAMES[j]]])
                c = np.nanmean([R[i, j] for i in range(9) for j in range(9) if i != j and FAMILY[NAMES[i]] != FAMILY[NAMES[j]]])
                fam_rows.append(dict(basis=basis, attack=atk, within_rel=w, cross_rel=c, delta=r["delta"], ci_lo=lo_, ci_hi=hi_, p_perm=r["p_perm"],
                                     n_within=r["n_within"], n_cross=r["n_cross"], partitions=r["n_assignments"], n_seeds=len(tr)))
    save_table(pd.DataFrame(direct_rows), f"direct_evasion_{key}")
    save_table(pd.DataFrame(fam_rows), f"family_test_{key}")
    return mats, tr


def t_multilayer(key="robust"):
    d = load("multilayer", key)
    if d.empty: return d
    piv = d.pivot_table(index=["first", "layer2", "attack", "seed"], columns="variant", values="both_evade").reset_index()
    rows = []
    for (f, l2, atk), g in piv.groupby(["first", "layer2", "attack"], sort=False):
        r = dict(first=f, layer2=l2, attack=atk, n_seeds=len(g))
        for v in ("std", "adaptive_b1", "adaptive_b3", "layer2_only"):
            if v in g: r[v] = ms(g[v].dropna())
        for v in ("adaptive_b1", "adaptive_b3"):
            if v in g and "std" in g:
                gain = (g[v] - g["std"]).values
                rng = np.random.RandomState(0); bs = [rng.choice(gain, len(gain)).mean() for _ in range(2000)]
                r[f"gain_{v}"] = f"{gain.mean()*100:+.1f}pp [{np.percentile(bs,2.5)*100:+.1f},{np.percentile(bs,97.5)*100:+.1f}]"
        rows.append(r)
    return save_table(pd.DataFrame(rows), f"multilayer_{key}")


def t_epsilon(key="robust"):
    """Attack-induced evasion = (evasion - random-perturbation baseline) / (1 - baseline), i.e. the share of the headroom that remains."""
    e = load("epsilon", key)
    if e.empty: return e
    isr = e.attack.str.startswith("RAND")
    rand = e[isr].groupby(["seed", "rho", "source"]).evasion.max()
    att = e[~isr].groupby(["seed", "rho", "source"]).evasion.max()
    net = ((att - rand) / (1 - rand)).clip(lower=0).rename("net").reset_index()
    raw = att.rename("raw").reset_index()
    curve = net.groupby(["source", "rho"]).net.mean().unstack(0)[NAMES]
    rawc = raw.groupby(["source", "rho"]).raw.mean().unstack(0)[NAMES]
    randc = rand.groupby(["source", "rho"]).mean().unstack(0)[NAMES]
    rows = []
    for m in NAMES:
        rows.append(dict(model=m, family=FAMILY[m], rho_50=ST.min_rho(curve[m], 0.5), rho_90=ST.min_rho(curve[m], 0.9),
                         **{f"net@{r}": curve[m].loc[r] for r in curve.index}, **{f"rand@{r}": randc[m].loc[r] for r in curve.index}))
    save_table(pd.DataFrame(rows), f"epsilon_{key}")
    return curve, net


def t_strength(key="robust"):
    d = load("strength", key)
    if d.empty: return d
    g = d.groupby(["source", "attack", "setting", "budget"], sort=False).evasion.agg(["mean", "std"]).reset_index()
    return save_table(g, f"attack_strength_{key}")


def t_class_attack(key="robust"):
    tr = transfer_data(key)
    if not tr: return None
    rows = []
    for s_, d in tr.items():
        labs = np.asarray(d["labels"])
        for j, m in enumerate(NAMES):
            k = f"GCS|{m}"
            if k not in d["raw"]: continue
            ev = d["raw"][k][:, j]
            for c in sorted(set(labs)):
                rows.append(dict(seed=s_, model=m, cls=c, evasion=float(ev[labs == c].mean()), n=int((labs == c).sum())))
    g = pd.DataFrame(rows).groupby(["cls", "model"]).evasion.mean().unstack()[NAMES].reset_index()
    return save_table(g, f"gcs_evasion_by_class_{key}", "%.2f")


def t_loose(key="robust"):
    """For each (mode, source, seed), keep only the strongest attack (by evasion) and its own validity rate - not an
    average across attacks, which would understate "strongest available attack" and mix unrelated validity rates."""
    l = load("loose", key)
    if l.empty: return l
    best = l.loc[l.groupby(["mode", "source", "seed"]).evasion.idxmax()]
    g = best.groupby(["mode", "source"]).agg(evasion=("evasion", "mean"), invalid=("ANY violation", "mean")).reset_index()
    return save_table(g, f"loose_vs_constrained_{key}")


def t_defense(key="robust"):
    d = load("defense", key)
    if d.empty: return d
    cols = [c for c in ("f1", "fpr", "clean_evasion", "PGD40", "PGD100x5", "GCS", "GA") if c in d]
    g = d.groupby("model", sort=False)[cols].agg(["mean", "std"])
    out = pd.DataFrame({"model": g.index})
    for c in cols:
        out[c] = [f"{a:.3f} ± {0 if np.isnan(b) else b:.3f}" for a, b in zip(g[c]["mean"], g[c]["std"])]
    return save_table(out, f"defense_{key}")


# ----------------------------------------------------------------- figures
def f_audit():
    from .data import selection_table
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.45), gridspec_kw={"wspace": 1.05})
    for ax, name, title in zip(axes, ("cic2018", "cic2017"), ("CSE-CIC-IDS2018", "CIC-IDS-2017")):
        try:
            t = selection_table(name)
        except Exception:
            ax.set_visible(False); continue
        t = t[t.index != "Benign"].sort_values("raw")
        unique_kept = t.unique_clean; conf = t.in_conflict; dup = (t.raw - t.in_conflict - t.unique_clean).clip(lower=0)
        tot = t.raw.replace(0, np.nan)
        y = np.arange(len(t))
        ax.barh(y, unique_kept / tot, color="#2a78d6", label="unique, unambiguous", edgecolor="white", linewidth=0.8)
        ax.barh(y, dup / tot, left=unique_kept / tot, color="#dcdcd6", label="exact duplicates", edgecolor="white", linewidth=0.8, hatch="///")
        ax.barh(y, conf / tot, left=(unique_kept + dup) / tot, color="#eb6834", label="identical to another class", edgecolor="white", linewidth=0.8, hatch="xx")
        ax.set_yticks(y); ax.set_yticklabels([f"{str(i).replace('Web Attack - ', 'Web ')} ({r:,})" for i, r in zip(t.index, t.raw)], fontsize=5.8)
        ax.set_xlim(0, 1); ax.set_xlabel("share of raw flows"); ax.set_title(title); ax.grid(axis="y", visible=False)
    axes[0].legend(loc="lower center", bbox_to_anchor=(1.32, -0.5), ncol=3, frameon=False)
    savefig(fig, "fig1_dataset_audit")


def f_heat(mats, key="robust"):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.5), gridspec_kw={"wspace": 0.12})
    for ax, atk in zip(axes, ("PGD", "GCS")):
        pt = mats[atk][0]
        im = ax.imshow(pt, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        for i in range(9):
            for j in range(9):
                if np.isfinite(pt[i, j]):
                    ax.text(j, i, f"{100*pt[i,j]:.0f}", ha="center", va="center", fontsize=5.5, color="white" if pt[i, j] > 0.55 else INK,
                            fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(9)); ax.set_yticks(range(9)); ax.set_xticklabels(NAMES, rotation=60, ha="right"); ax.set_yticklabels(NAMES)
        for b in (2.5, 5.5):
            ax.axhline(b, color=INK, lw=0.8); ax.axvline(b, color=INK, lw=0.8)
        ax.grid(False); ax.set_xlabel("target model"); ax.set_title({"PGD": "PGD (white-box source)", "GCS": "GCS (score-based source)"}[atk])
    axes[0].set_ylabel("source model"); axes[1].set_yticklabels([])
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02); cb.set_label("evasion rate"); cb.outline.set_visible(False)
    savefig(fig, f"fig2_transfer_heatmaps_{key}")


def f_family(key="robust"):
    f = pd.read_csv(TAB / f"family_test_{key}.csv"); f = f[f.basis == "net_of_random"].reset_index(drop=True)
    if f.empty: return
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for k, r in f.iterrows():
        ax.errorbar([k], [r.delta], yerr=[[r.delta - r.ci_lo], [r.ci_hi - r.delta]], fmt="o", color="#2a78d6", capsize=3, ms=5)
        ax.text(k, r.ci_hi + 0.03, f"p={r.p_perm:.3f}", ha="center", fontsize=6.5, color=INK2)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(len(f))); ax.set_xticklabels(f.attack); ax.set_ylabel("within − cross relative transfer")
    ax.set_title("Family effect on transferability"); ax.grid(axis="x", visible=False)
    savefig(fig, f"fig3_family_effect_{key}")


def f_multilayer(key="robust"):
    d = load("multilayer", key)
    d = d[(d.layer2 == "AE95") & d.variant.isin(["std", "adaptive_b1", "adaptive_b3"])]
    if d.empty: return
    cols = {"std": "#b7c4d6", "adaptive_b1": "#2a78d6", "adaptive_b3": "#12417c"}
    lab = {"std": "standard (first layer only)", "adaptive_b1": "adaptive, β=1", "adaptive_b3": "adaptive, β=3"}
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.7), sharey=True)
    for ax, atk in zip(axes, ("PGD", "GCS")):
        sub = d[d.attack == atk]; names = [n for n in NAMES if n in set(sub["first"])]
        for k, v in enumerate(["std", "adaptive_b1", "adaptive_b3"]):
            g = sub[sub.variant == v].groupby("first").both_evade
            m = g.mean().reindex(names); s = g.std().reindex(names).fillna(0)
            ax.bar(np.arange(len(names)) + (k - 1) * 0.27, m, 0.25, yerr=s, color=cols[v], capsize=1.5, error_kw=dict(lw=0.7, ecolor=INK2),
                   label=lab[v], hatch=["", "", "///"][k], edgecolor="white", linewidth=0.8)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=40, ha="right"); ax.grid(axis="x", visible=False)
        ax.set_title({"PGD": "PGD-family (white-box, differentiable models)", "GCS": "GCS (score-based, all models)"}[atk])
    axes[0].set_ylabel("evades BOTH layers"); axes[0].set_ylim(0, 0.68)
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    savefig(fig, f"fig4_multilayer_{key}")


def f_epsilon(key="robust"):
    r = t_epsilon(key)
    if r is None or isinstance(r, pd.DataFrame): return
    curve, best = r
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.4), sharey=True)
    for ax, fam in zip(axes, ("Linear", "Tree", "Neural")):
        for k, m in enumerate([n for n in NAMES if FAMILY[n] == fam]):
            ax.plot(curve.index, curve[m], color=FAMCOL[fam], marker=FAMMARK[fam], ls=["-", "--", ":"][k], lw=1.3, ms=3.5, markeredgecolor="white", markeredgewidth=0.4, label=m)
        ax.set_xscale("log"); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1.0]); ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1.0"]); ax.set_ylim(0, 1.02)
        ax.set_xlabel("relative budget ρ"); ax.set_title(fam); ax.legend(frameon=False, loc="upper left", fontsize=6.5)
    axes[0].set_ylabel("attack-induced evasion\n(beyond random)")
    savefig(fig, f"fig5_epsilon_{key}")


def f_loose(key="robust"):
    g = pd.read_csv(TAB / f"loose_vs_constrained_{key}.csv") if (TAB / f"loose_vs_constrained_{key}.csv").exists() else None
    if g is None: return
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5), gridspec_kw={"width_ratios": [2.2, 1]})
    names = [n for n in NAMES if n in set(g.source)]
    for k, (mode, c, h) in enumerate((("constrained", "#2a78d6", ""), ("loose", "#eb6834", "//"))):
        s = g[g["mode"] == mode].set_index("source").reindex(names)
        axes[0].bar(np.arange(len(names)) + (k - 0.5) * 0.38, s.evasion, 0.36, color=c, hatch=h, edgecolor="white", linewidth=0.8,
                    label={"constrained": "feasible (ours)", "loose": "unconstrained"}[mode])
        axes[1].bar(k, s.invalid.mean(), 0.6, color=c, hatch=h, edgecolor="white", linewidth=0.8)
        axes[1].text(k, s.invalid.mean() + 0.02, f"{100*s.invalid.mean():.0f}%", ha="center", fontsize=7)
    axes[0].set_xticks(range(len(names))); axes[0].set_xticklabels(names, rotation=40, ha="right"); axes[0].set_ylabel("evasion (ρ=0.3)"); axes[0].set_ylim(0, 1.28); axes[0].legend(frameon=False, loc="upper left", ncol=2)
    axes[0].grid(axis="x", visible=False); axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(["constrained", "unconstrained"]); axes[1].set_ylim(0, 1.1)
    axes[1].set_ylabel("adversarial flows violating ≥1 rule"); axes[1].grid(axis="x", visible=False)
    savefig(fig, f"fig6_constraints_ablation_{key}")


def f_defense(key="robust"):
    d = load("defense", key)
    if d.empty: return
    m = d.groupby("model", sort=False).mean(numeric_only=True); sd = d.groupby("model", sort=False).std(numeric_only=True)
    mlp = ["MLP-A (standard)", "MLP-A (adv. trained)", "MLP-A (adv. trained + benign aug.)"]
    xg = ["XGB (standard)", "XGB (adv. retrained)", "XGB (adv. retrained + benign aug.)"]
    cols = ["#b7c4d6", "#2a78d6", "#12417c"]; hat = ["", "", "///"]; lab = ["standard", "adversarial training only", "adversarial + benign augmentation"]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.7), gridspec_kw={"width_ratios": [1.2, 0.9, 1.3]})
    for ax, names, atks, tt in ((axes[0], mlp, ["PGD100x5", "GCS", "GA"], "MLP-A: evasion at ρ=0.3"), (axes[1], xg, ["GCS", "GA"], "XGBoost: evasion at ρ=0.3")):
        for k, nm in enumerate(names):
            ax.bar(np.arange(len(atks)) + (k - 1) * 0.27, [m.loc[nm, a_] for a_ in atks], 0.25, yerr=[sd.loc[nm, a_] for a_ in atks], color=cols[k], hatch=hat[k],
                   edgecolor="white", linewidth=0.8, capsize=1.5, error_kw=dict(lw=0.7, ecolor=INK2), label=lab[k])
        ax.set_xticks(range(len(atks))); ax.set_xticklabels([{"PGD100x5": "PGD", "GCS": "GCS", "GA": "GA"}[a_] for a_ in atks]); ax.set_title(tt); ax.grid(axis="x", visible=False); ax.set_ylim(0, 0.62)
    axes[0].set_ylabel("evasion"); h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.36, 1.06))
    order = mlp + xg; short = ["MLP\nstd", "MLP\nadv", "MLP\n+benign", "XGB\nstd", "XGB\nretrain", "XGB\n+benign"]
    x = np.arange(len(order))
    axes[2].bar(x - 0.2, [m.loc[n, "benign_fpr_clean"] for n in order], 0.38, color="#b7c4d6", edgecolor="white", linewidth=0.8, label="benign flows, clean")
    axes[2].bar(x + 0.2, [m.loc[n, "benign_fpr_perturbed"] for n in order], 0.38, yerr=[sd.loc[n, "benign_fpr_perturbed"] for n in order], color="#eb6834", hatch="//", edgecolor="white", linewidth=0.8,
                capsize=1.5, error_kw=dict(lw=0.7, ecolor=INK2), label="benign flows, perturbed")
    axes[2].set_xticks(x); axes[2].set_xticklabels(short, fontsize=6); axes[2].set_title("Control: false positives"); axes[2].set_ylabel("false-positive rate"); axes[2].legend(frameon=False, loc="upper left", fontsize=6); axes[2].grid(axis="x", visible=False)
    savefig(fig, f"fig7_defense_{key}")


def f_strength(key="robust"):
    g = t_strength(key)
    if g is None or len(g) == 0: return
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.6), sharey=True)
    seen = {}
    for ax, atk in zip(axes, ("PGD", "GCS", "GA")):
        sub = g[g.attack == atk]
        for src, r in sub.groupby("source", sort=False):
            r = r.sort_values("budget"); fam = FAMILY[src]
            ln, = ax.plot(r.budget, r["mean"], color=FAMCOL[fam], marker=FAMMARK[fam], ms=3, lw=1.1, markeredgecolor="white", markeredgewidth=0.3, ls={"LR": "-", "MLP-A": "-", "XGB": "-", "RF": "--", "ET": ":"}[src])
            seen[src] = ln
        ax.set_xscale("log"); ax.xaxis.set_minor_formatter(NullFormatter())
        xt = {"PGD": [10, 100, 1000], "GCS": [100, 250, 500], "GA": [100, 1000, 10000]}[atk]
        ax.set_xticks(xt); ax.set_xticklabels([f"{v:,}" for v in xt])
        ax.set_xlabel({"PGD": "gradient steps × restarts", "GCS": "queries per flow", "GA": "queries per flow"}[atk]); ax.set_title(atk)
    axes[0].set_ylabel("evasion of attacked model")
    fig.legend(list(seen.values()), list(seen), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.17))
    savefig(fig, f"fig8_attack_strength_{key}")


def run_all(key="robust"):
    t_baseline(key); t_perclass(key)
    r = t_transfer(key)
    if r:
        f_heat(r[0], key); f_family(key)
    t_multilayer(key); f_multilayer(key)
    if t_epsilon(key) is not None and not isinstance(t_epsilon(key), pd.DataFrame): f_epsilon(key)
    t_loose(key); f_loose(key)
    t_defense(key); f_defense(key)
    f_strength(key); t_class_attack(key)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "audit":
        t_dataset(); f_audit()
    run_all(sys.argv[1] if len(sys.argv) > 1 else "robust")
