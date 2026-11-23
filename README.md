# Adversarial evasion of ML-based Network Intrusion Detection — controlled evaluation

Capstone project (PES University, Dept. of CSE) by Rahul Gopalan, Prarthana Senthil Pandian, R. Jeevith, Purujit Suresh; guide: V. R. Badri Prasad.

This repository studies how machine-learning NIDS can be evaded by adversarial perturbations of network-flow features, and — more importantly — **how much the reported conclusions depend on how the evaluation is built**. It contains

* `nids_v2/` — the audited, reproducible pipeline (data audit, feasible-attacker model, 9 classifiers + autoencoder, 4 attacks, statistics, defenses);
* `results/`, `figures/` — every table and figure of the paper, plus the per-seed raw results they are computed from;
* `paper/` — the manuscript (IEEE Access template);
* `old/` — the **earlier versions** of the project (v0 scripts, v1 notebooks and results, planning documents). It is kept for history only: several of its headline results turned out to be artifacts (see [What was wrong with v1](#what-was-wrong-with-v1-and-what-changed)).

---

## Repository structure

```
.
├── README.md                     this file
├── requirements.txt              pinned Python dependencies
├── .gitignore                    data/, models/, generated files are not tracked
│
├── nids_v2/                      the pipeline (run as `python -m nids_v2.<module>`)
│   ├── config.py                   paths, seeds, constants, the list of "shortcut" features
│   ├── data.py                     audit + balanced subsets of CSE-CIC-IDS2018 and CIC-IDS-2017
│   ├── constraints.py              attacker model: free features, derived-feature recomputation, feasibility checks
│   ├── models.py                   preprocessing, 9 classifiers (3 linear / 3 tree / 3 neural), autoencoder layer
│   ├── attacks.py                  FGSM, PGD, genetic algorithm, greedy coordinate search; one shared hinge objective
│   ├── pipeline.py                 splits, training, baseline tables
│   ├── run_baseline.py             train the zoo per seed + baseline metrics
│   ├── experiments.py              transfer, random control, multi-layer, epsilon sweep, constraint ablation, attack strength
│   ├── defense.py                  adversarial training / retraining (with the benign-perturbation control)
│   ├── stats.py                    bootstrap CIs, exact model-label permutation test
│   └── analysis.py                 builds results/tables/* and figures/*
│
├── results/
│   ├── per_seed/                   raw per-seed CSVs (one file per experiment x seed)
│   ├── outcomes/                   compact per-flow evasion outcomes (input of the transfer statistics)
│   └── tables/                     aggregated tables (.csv and .tex) used in the paper
│
├── figures/                      paper figures (.pdf vector + .png 300 dpi)
│
├── paper/
│   └── manuscript_IEEE_Access.docx / .pdf   the manuscript (the PDF is a preview rendering)
│
├── data/README.md                where to put the datasets (not tracked)
│
└── old/                          EARLIER VERSIONS AND PROJECT DOCUMENTS - superseded, kept for history
    ├── README.md                   index of everything below
    ├── docs/                       capstone_proposal.pdf, implementation_plan.pdf (original planning documents)
    ├── v0_scripts/                 first script-based pipeline (src/01..08_*.py, figures, howtorun.txt)
    ├── notebooks/                  v1 notebooks: adversarial_nids.ipynb (2017, not executed), adversarial_nids_executed.ipynb (2017, SMOTE), adversarial_nids_2018.ipynb (2018)
    ├── results/, figures/          outputs of the v1 notebooks
    └── PROBLEM_STATEMENT.md        original research questions and claimed contributions
```

---

## Headline findings of the rebuilt study

Everything below is computed from `results/` (10 seeds on CSE-CIC-IDS2018, 5 on CIC-IDS-2017, 8 for the defense study).

| Question | Finding |
|---|---|
| Does the data support the claims? | 423,127 of 9,625,148 flows (4.4%) have a feature vector that also occurs under another label; two attack classes (SlowHTTPTest, FTP-BruteForce) collapse to ~40 unique flows each and are excluded. |
| Are unconstrained attacks realistic? | Unconstrained feature-space attacks evade 98–100% but **89–100% of their flows violate a feasibility rule**; feasible attackers evade 28–76% (0% violations). |
| How much is just noise? | Random *feasible* perturbations at the same budget already evade **10–40%** of flows, so all transfer results are reported net of this control. |
| Does transfer depend on model family? | Yes, within-family > cross-family (exact permutation test, p = 0.004–0.011), but the effect is carried mainly by the **linear** family. |
| Do adaptive multi-layer attacks help? | At **equal budget** the gain over a standard attack is 4–25 pp (1–4 pp on CIC-IDS-2017), not +51 pp; layered defenses stay materially harder to evade. |
| Does it hold on a second dataset? | Mostly: the validity and transfer findings replicate on CIC-IDS-2017; the adaptive-attack gain (1–4 pp) and the tree-model vulnerability do not carry over in size (see [Datasets](#datasets-which-ones-why-and-what-changed)). |
| Does adversarial training work? | Attack-only training looks near-perfect but learns a **perturbation signature** (false positives on perturbed benign flows: 5% -> 21% MLP, 3% -> 41% XGB). Adding perturbed benign flows removes the artifact. |

Details, tables and figures: `paper/manuscript_IEEE_Access.pdf`, `results/tables/`, `figures/`. The manuscript covers the CSE-CIC-IDS2018 study (Sections III–VI-G) and the CIC-IDS-2017 replication (Section VI-H).

---

## Datasets: which ones, why, and what changed

| Version | Dataset(s) | Why |
|---|---|---|
| v0 scripts and first v1 notebooks (`old/`) | CIC-IDS-2017 only (parquet release; the v0 scripts point to the Kaggle `dhoogla/cicids2017` mirror); SMOTE is used in `adversarial_nids_executed.ipynb` | starting point of the project |
| v1 second notebook (`old/`) | **CSE-CIC-IDS2018 only** (2017 dropped) | SMOTE was dropped because synthetic flows distort real feature distributions, so the data was rebuilt from real flows with class-stratified under-sampling on the larger, more varied 2018 release |
| **v2 (this repo), main study** | **CSE-CIC-IDS2018**, audited and de-duplicated: 443,276 flows, 9 attack classes, 50:50 benign/attack | 2018 stays the main dataset because it has more attack families and far more flows |
| **v2, replication** | **CIC-IDS-2017**, same audit rules and the same pipeline unchanged: 189,558 flows, 10 attack classes | see below |

**Why 2017 was added back as a replication.** v1 drew every conclusion from a single dataset, and a single-dataset study cannot say whether its findings are properties of attacks and models or just of one benchmark. Rather than re-tune anything, the identical pipeline (same audit, features, models, attacks, budgets, statistics) was run on CIC-IDS-2017 (5 seeds; 10 seeds on 2018) purely to check which conclusions generalise. It is reported in the paper as a separate section (Section VI-H, Table IX) and not mixed into the 2018 numbers.

**What replicated and what did not** (`results/tables/*_cic2017_robust.csv`, `figures/*_cic2017_robust.*`):

| Result | CSE-CIC-IDS2018 | CIC-IDS-2017 | Verdict |
|---|---|---|---|
| Unconstrained attacks produce invalid flows | 89–100% of flows violate a rule | 90–100% | replicates |
| Feasible-attacker evasion | 28–76% | 8–44% | same pattern, lower (this data is easier: clean F1 0.954–0.995 vs 0.863–0.939) |
| Random feasible perturbations already evade | 10–40% | 2–15% | replicates (smaller) |
| Within-family transfer > cross-family, carried by the linear family | p = 0.004–0.011 | p = 0.036–0.039 (5 seeds) | replicates |
| Adaptive attack gain over standard at equal budget (classifier + autoencoder) | 4–25 pp | 1–4 pp | **does not carry over in size**: the autoencoder is a much stronger detector on 2017 |
| Tree models reach 50% attack-induced evasion within the budget range | yes (rho 0.44–0.80) | **never** | **does not carry over** |

The data audit was applied to both: the 2017 release we use (Kaggle `dhoogla/cicids2017`) has only 566 conflicting rows (0.024%) versus 423,127 (4.4%) in 2018, which is one more reason the audit mattered for 2018 in particular.

---

## What was wrong with v1 and what changed

The first version (`old/`) trained six models on a SMOTE-free CICIDS2018 subset and reported a transferability matrix, a multi-layer attack and an epsilon sweep. A line-by-line audit of the notebook, backed by experiments on the reconstructed data, found the problems below. Numbers are measured, not estimated.

### A. Data and preprocessing

| # | Problem in v1 (evidence) | Fix in v2 |
|---|---|---|
| 1 | **Duplicate leakage.** Only benign flows were de-duplicated. 42.8% of attack test flows had an exact copy in the training set (100% for SlowHTTPTest and FTP-BruteForce, which have only ~47 unique vectors in 30,000 rows; benign: 0.9%). Accuracy was 99.0% on duplicated rows vs 94.9% on unseen ones. | `data.py`: every flow is hashed on its feature vector; exact duplicates are collapsed **per class** before sampling. |
| 2 | **Contradictory labels.** 4.4% of flows share a feature vector with a flow of another label (77,277 of 139,890 SlowHTTPTest and 175,191 of 193,360 FTP-BruteForce flows are identical to benign flows). | Such flows are removed entirely; classes need >= 1,000 *unique unambiguous* flows to be kept. |
| 3 | **Shortcut features / trivial task.** 10 of 11 attack classes had ~100% recall; only Infiltration was hard (XGB 34%). One feature (`Init Fwd/Bwd Win Byts`) alone gave F1 0.943, destination port alone 0.889; `Fwd Seg Size Min` held 61% of XGBoost importance and is class-deterministic (an attacker-host artifact). | Five host/service-identifying features are dropped (`config.SHORTCUT_FEATURES`); per-class recall is reported; Infiltration difficulty is stated. |
| 4 | **Odd scaling.** RobustScaler left 24 of 70 features unscaled (IQR = 0) and clipped 6.3% of all cells at +-10. | Differentiable signed-log + z-score transform fitted on the training split only. |
| 5 | **Dead / leaky steps.** The NaN/Inf drop removed 0 rows (data already clean); the near-zero-variance filter ran before the split. | Documented as a safeguard; constant columns are removed by exact equality. |
| 6 | **Metrics only at 50:50 prevalence**, AE threshold gave 5% FPR by construction. | FPR, precision at 1% attack prevalence (9–41%), AE operating points at 95th and 99th percentile are all reported. |
| 7 | **Single random split, no tuning, warnings globally suppressed** (`warnings.filterwarnings('ignore')` hid solver non-convergence). | 10 seeds (split, init, attacked flows, attack randomness), small validation-set grid, warnings enabled and iteration limits raised until every solver converges. |

### B. Attacks and threat model

| # | Problem in v1 (evidence) | Fix in v2 |
|---|---|---|
| 8 | **"Domain-valid" claim was false.** The code only enforced an L-inf ball in RobustScaler space. eps = 0.3 meant Dst Port +-1001, non-integer packet counts (99–100% of adversarial flows), `TotLen Fwd Pkts < Fwd Pkt Len Max` in 89% (LR/SVM); it changed 45 of 70 features per flow. | `constraints.py`: attacker controls only its own forward-direction traffic (14 features, up/down/both directions, relative budget); derived CICFlowMeter features are recomputed; integrality and ordering constraints are enforced; 0% violations; independently verified against exact CICFlowMeter identities. |
| 9 | **Attacks on tree models silently failed.** Finite-difference gradients of `predict_proba` were exactly 0 for 93–96% of XGBoost entries (63–71% RF) -> `sign(0)` -> no perturbation. Trees looked "robust" (XGB PGD moved only 5.8 of 70 features). | Trees are attacked with score-based, gradient-free methods (GA and greedy coordinate search) with query counts reported; convergence study shows all optimisers reach the same ceiling. |
| 10 | **No clean baseline.** 7.7–8.5% of "attacks" already evaded the classifiers with zero perturbation and 74.8% evaded the AE; `get_attack_samples` claimed "correctly classified" but only checked the label. | Attacks run only on flows **all nine classifiers detect**; a **random-perturbation control** is subtracted from all transfer/evasion results. |
| 11 | **Reinforcement-learning attack was a no-op** (8–9% direct evasion = the clean baseline; 50 training samples, 15 episodes). | Removed from the study and stated as such; replaced by two well-understood score-based attacks. |
| 12 | **No threat model.** White-box (MLP), finite-difference (LR/SVM/trees) and query-based (GA/RL) attacks were mixed; query counts not reported. | Threat model documented (white-box / score-based / transfer); query budgets reported. |

### C. Claims and statistics

| # | Problem in v1 (evidence) | Fix in v2 |
|---|---|---|
| 13 | **"+51.4 pp adaptive gain" was a budget confound.** Standard PGD used 10 iterations x step 0.01, the adaptive attack 60 x 0.03. At equal budget the MLP gain was ~17 pp; for trees the "adaptive" attack was effectively an autoencoder-only attack. | One shared hinge objective; standard / adaptive / second-layer-only differ **only in loss terms**, never in budget. Gains are 4–25 pp with bootstrap CIs. |
| 14 | **Within- vs cross-family test was pseudo-replicated.** n = 16 vs 64 points from the same 1,000 flows, only 4 distinct within-family pairs, MLP a family of one, near-zero tree-source rows driving the result; p = 0.038. | 9 models (3 per family), relative transfer, **exact permutation test over the 280 model-to-family assignments**, hierarchical bootstrap CIs; result reported net of the random control. |
| 15 | **Overclaimed novelty.** "First systematic study" / "novel adaptive attack" (a sum-of-losses PGD); AE was not in the matrix (5x5, not 6x6); RQ4/RQ5 had no analysis. | Claims re-scoped against verified related work (constrained attacks, transferability and ensemble evaluation already exist); RQ4 answered with a defined "minimum budget"; RQ5 answered with a defense study. |
| 16 | **No defense evaluation, single dataset.** | Adversarial training / retraining with a benign-perturbation control; CIC-IDS-2017 replication. |

### D. Documentation and hygiene

* Notebook text disagreed with code (PGD "40 steps" vs 10; "tournament" selection that is fitness-proportional; SVM "trained on full set" vs a 200k subsample; `PROBLEM_STATEMENT.md` claims not implemented). -> v2 has one source of truth: the code, plus a paper whose numbers are generated from `results/`.
* Results were only printed, never saved (2018 average transfer matrix, direct-evasion table, adversarial samples); 2017 and 2018 outputs were mixed in the same folders. -> Every experiment writes CSVs per seed; datasets are kept in separate namespaces.
* Attack randomness was unseeded and process-dependent (`hash()` of strings). -> deterministic seeds (`zlib.crc32`).

### E. Corrections found by an independent post-hoc review (v2.1)

An independent review of the manuscript, cross-checked against this code and `results/`, found three real bugs in the feasibility ablation (Section VI-B of the paper):

* `exp_loose` validated each attacker's output against *its own* schema's notion of "frozen". For the unconstrained attacker every feature is free by that schema's own definition, so the "frozen feature modified" check was always 0% for it — the unconstrained attacker's true capability violations were underreported. Fixed: both variants are now validated against the constrained schema's real capability model (`nids_v2/constraints.py`, `nids_v2/experiments.py: exp_loose`). The honest "unconstrained attacker violates >=1 rule" rate rose from 89-100% to 97-100%.
* `Schema.validate`'s per-feature budget-overshoot flag was computed but never assigned (dead code), so "exceeds its perturbation budget" was never actually checked. Fixed in `constraints.py`; this is now the only rule the constrained attacker does not satisfy perfectly (1.8-13.6% of flows, matching the repair-driven budget overshoot the paper already reports in Section IV).
* `analysis.py: t_loose` averaged evasion across both attack methods (PGD and GCS) instead of taking the stronger one per seed, understating the "strongest available attack" figure reported for the constrained attacker (28-76% instead of the correct 28-79%).

`nids_v2/verify_identities.py` is new: an independently-coded check (outside `constraints.py`) that adversarial flows satisfy the same CICFlowMeter feature identities as real flows, and that a zero perturbation maps a flow to itself exactly. The paper previously asserted this without a runnable check backing it.

### F. Second-round verification (v2.2)

Running `verify_identities.py` across all ten seeds (previously only checked on two) surfaced one more real bug:

* `Schema`'s feasibility bounds (`self.lo`/`self.hi`) are fit from the training split (`schema_for`) but applied to test-split attack flows. One flow out of 10,000 checked at the real experiment sample size (seed 48, forward-packet count exceeding the training set's observed maximum) was silently clipped by this bound even under **zero perturbation**, violating the "unperturbed flows map to themselves exactly" invariant the module's docstring claims. Confirmed prevalence: 1/10,000 flows — this did not move any reported percentage, which are all whole numbers. Fixed in `constraints.py: Schema.apply()` by widening the clamp per-sample to never clip a flow below/above its own starting value. Re-verified identity-exact-match at zero perturbation across all 10 seeds (~1e-10, floating-point noise) after the fix.
* With the fix, the identity-verification sample was expanded from 2 seeds to all 10; the honest aggregate range is **96%-100%** (previously reported as 97%-100% from the smaller sample).

`nids_v2/packet_feasibility.py` is new: an independent packet-level proof-of-concept. For a sample of feasible-attacker adversarial flows, it synthesizes an actual packet sequence with `scapy` and re-extracts flow features with `nfstream` — a tool sharing no code with `constraints.py` or the original CICFlowMeter-labelled dataset — to check whether gross flow statistics (packet counts, byte totals, flow duration) survive independent re-extraction. Result: 10/12 sampled flows (83%) matched within 5% on all five checked quantities; see `results/tables/packet_feasibility.csv`. This is a small-sample feasibility check, not a claim that full packet-level fidelity or preservation of malicious function holds in general.

---

## Reproducing the results

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # a CUDA-enabled PyTorch is recommended for the attacks/defenses
# put the datasets under data/ as described in data/README.md

# 1. train 9 classifiers + autoencoder per seed and write baseline tables (~2-3 min per seed)
python -W default -m nids_v2.run_baseline robust 42,43,44,45,46,47,48,49,50,51
# 2. transfer, random control, multi-layer, epsilon sweep, constraint ablation, attack strength (~4 min per seed)
python -m nids_v2.experiments 42,43,44,45,46,47,48,49,50,51 all
# 3. defenses (~20 min per seed; the paper uses 8 seeds)
python -m nids_v2.defense 42,43,44,45,46,47,48,49
# 4. CIC-IDS-2017 replication
python -W default -m nids_v2.run_baseline robust 42,43,44,45,46 cic2017
python -m nids_v2.experiments 42,43,44,45,46 all cic2017
# 5. aggregate tables and figures
python -m nids_v2.analysis robust audit
python -m nids_v2.analysis cic2017_robust
# 6. independent identity check (optional, ~1 min per seed)
python -m nids_v2.verify_identities 42
# 7. independent packet-level feasibility check (optional, requires scapy + nfstream, ~2 min)
python -m nids_v2.packet_feasibility 42
```

Regenerating only the tables/figures from the committed results (no data or GPU needed):

```bash
python -m nids_v2.analysis robust
python -m nids_v2.analysis cic2017_robust
```

Notes: seeds control the split, model initialisation, the attacked-flow sample and attack randomness; the dataset subsample itself is fixed (seed 42). Trained models and the audited datasets are cached in `models/` and `data/processed/` (git-ignored).

## Known limitations

* The attacker model is feature-space with recomputed dependencies, **not** a packet-level attack by construction; preservation of malicious function is not verified. A packet-level proof-of-concept (`nids_v2/packet_feasibility.py`) confirms gross flow statistics are independently reproducible for 10/12 (83%) of a small sample of adversarial flows — this is a feasibility check, not a general claim.
* Two related CIC datasets only; CSE-CIC-IDS2018 has labeling/flow-construction issues beyond exact duplicates, and near-duplicates / temporal leakage cannot be ruled out because flow timestamps are not in the released files.
* The second layer is one autoencoder type plus classifier pairs; the defense study covers one MLP and one tree ensemble.

## Authors and contact

Rahul Gopalan, Prarthana Senthil Pandian, R. Jeevith, Purujit Suresh, V. R. Badri Prasad — PES University, Bengaluru.
