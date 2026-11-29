# Rethinking Evasion Evaluation for ML-Based Network Intrusion Detection

Code, results and figures for the paper *"Rethinking Evasion Evaluation for ML-Based Network Intrusion Detection: Data Audits, Feasible Perturbations and Equal-Budget Multi-Layer Attacks"* (R. Gopalan, P. Senthil Pandian, R. Jeevith, P. Suresh, V. R. Badri Prasad; PES University, Bengaluru).

The study measures how much reported adversarial-evasion results for ML-based NIDS depend on how the evaluation is built. It covers data auditing, a feasible attacker model, a random-perturbation control, equal-budget adaptive attacks against two-layer defenses, and adversarial training. The main dataset is CSE-CIC-IDS2018, with a replication on CIC-IDS-2017.

## Repository structure

```
nids_v2/                  the pipeline (run as `python -m nids_v2.<module>`)
  config.py                 paths, seeds, constants, excluded host/service features
  data.py                   audit (dedup, conflicting-label removal) + balanced subsets
  constraints.py            attacker model: free features, derived-feature recomputation, feasibility checks
  models.py                 preprocessing, 9 classifiers (3 linear / 3 tree / 3 neural), autoencoder layer
  attacks.py                FGSM, PGD, genetic algorithm, greedy coordinate search (one shared objective)
  pipeline.py, run_baseline.py   splits, training, clean-detection tables
  experiments.py            transfer, random control, multi-layer, budget sweep, constraint ablation, attack strength
  defense.py                adversarial training / retraining with the benign-perturbation control
  stats.py                  hierarchical bootstrap CIs, exact model-label permutation test
  analysis.py               builds results/tables/* and figures/*
  verify_identities.py      independent check of CICFlowMeter feature identities on adversarial flows
  packet_feasibility.py     small packet-level sanity check (scapy + NFStream re-extraction)
results/
  per_seed/                 raw per-seed CSVs (one file per experiment and seed)
  outcomes/                 per-flow evasion outcomes (input of the transfer statistics)
  tables/                   aggregated tables (.csv and .tex) used in the paper
figures/                  paper figures (.pdf and .png)
data/README.md            where to put the datasets (not tracked)
```

## Main findings

Computed from `results/` (CSE-CIC-IDS2018: 10 seeds; defense study: 8 seeds; CIC-IDS-2017: 5 seeds).

| Question | CSE-CIC-IDS2018 | CIC-IDS-2017 |
|---|---|---|
| Flows whose feature vector also occurs under another label | 423,127 (4.4%); SlowHTTPTest and FTP-BruteForce collapse to ~40 unique flows and are excluded | 566 (0.024%) |
| Unconstrained feature-space attack: evasion / flows violating a feasibility rule | 99–100% / 97–100% | 49–100% / 100% |
| Feasible attacker (strongest attack per model): evasion | 28–79% | 9–49% |
| Feasible attacker: flows exceeding the nominal budget after repairs (all other rules: 0%) | 3–14% | 4–10% |
| Random feasible perturbations already evade | 10–40% | 2–15% |
| Within- vs cross-family transfer, net of the random control (exact permutation test) | within > cross, p = 0.004–0.011, carried mainly by the linear family | p = 0.036–0.039 |
| Adaptive vs standard attack on classifier + autoencoder, equal budget | +4 to +25 pp | +1 to +4 pp |
| Adversarial training: false-positive rate on randomly perturbed benign flows | MLP 5% → 21%, XGBoost 3% → 41% (a learned perturbation signature); symmetric augmentation removes it | – |

See the paper for details, confidence intervals and limitations.

## Data

The datasets are public and are not stored here. See `data/README.md` for where to place them:

- **CSE-CIC-IDS2018**: pre-processed per-scenario CSV release (Mendeley Data). Original: Sharafaldin, Habibi Lashkari and Ghorbani, ICISSP 2018.
- **CIC-IDS-2017**: per-day parquet release, Kaggle `dhoogla/cicids2017`.

## Reproducing the results

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # a CUDA-enabled PyTorch is recommended

# CSE-CIC-IDS2018 (main study)
python -W default -m nids_v2.run_baseline robust 42,43,44,45,46,47,48,49,50,51   # train models, baseline tables
python -m nids_v2.experiments 42,43,44,45,46,47,48,49,50,51 all                  # attack experiments
python -m nids_v2.defense 42,43,44,45,46,47,48,49                                # defenses (8 seeds)

# CIC-IDS-2017 replication
python -W default -m nids_v2.run_baseline robust 42,43,44,45,46 cic2017
python -m nids_v2.experiments 42,43,44,45,46 all cic2017

# tables and figures
python -m nids_v2.analysis robust audit
python -m nids_v2.analysis cic2017_robust

# optional independent checks
python -m nids_v2.verify_identities 42
python -m nids_v2.packet_feasibility 42      # needs scapy + nfstream
```

To rebuild only the tables and figures from the committed results (no data or GPU needed):

```bash
python -m nids_v2.analysis robust
python -m nids_v2.analysis cic2017_robust
```

Seeds control the train/validation/test split, model initialisation, the attacked-flow sample and attack randomness. The dataset subsample itself is fixed (seed 42). Trained models and audited datasets are cached in `models/` and `data/processed/`, which git ignores.

## Scope and limitations

- The attacker is a feature-space model with recomputed dependencies, not a packet-level attack. Preservation of malicious function is not verified. The packet-level check covers 12 flows from one attack and model (10/12 match within 5%) and is a sanity check only.
- Only two related CIC datasets are used. Near-duplicates and temporal leakage cannot be ruled out because the released files have no flow timestamps.
- The second layer is one autoencoder type plus classifier pairs. The defense study covers one MLP and one tree ensemble.

## License

MIT (see `LICENSE`).
