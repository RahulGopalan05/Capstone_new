# old/ — earlier versions of the project (superseded)

Everything in this folder is the **original** work (v0 scripts and v1 notebooks) plus the planning documents. It is kept for history and provenance only. **Do not cite its numbers**: the audit documented in the [top-level README](../README.md#what-was-wrong-with-v1-and-what-changed) showed that its headline results were artifacts of duplicate leakage, attacks that silently failed on tree models, unequal attack budgets, missing controls and pseudo-replicated statistics.

| Path | What it is | Status |
|---|---|---|
| `docs/capstone_proposal.pdf` | original capstone proposal (problem statement, objectives) | historical |
| `docs/implementation_plan.pdf` | analysis and implementation plan (adds the anomaly-detector layer idea) | historical |
| `v0_scripts/` | first script-based pipeline (`src/01_download_data.py` ... `08_visualize_results.py`, `howtorun.txt`) | superseded by v1, then v2 |
| `notebooks/adversarial_nids.ipynb` | first CICIDS2017 notebook (not executed) | superseded |
| `notebooks/adversarial_nids_executed.ipynb` | CICIDS2017 version with SMOTE, executed | superseded (SMOTE was dropped after the panel review) |
| `notebooks/adversarial_nids_2018.ipynb` | CICIDS2018 balanced-subset notebook (six models, FGSM/PGD/GA/RL/adaptive attacks) | superseded by `nids_v2/` |
| `results/`, `figures/` | tables and figures produced by those notebooks (files with the `_2018` suffix belong to the 2018 notebook, the rest to the 2017 one) | do not reuse |
| `PROBLEM_STATEMENT.md` | original research questions and claimed contributions | RQs were re-scoped, see the paper |

The notebooks expect the datasets in `data/` and write models to `models/` relative to their own folder; they are not meant to be re-run. Where each v1 component went in v2:

| v1 component | v2 replacement |
|---|---|
| cells 4–10 (loading, balancing, preprocessing) | `nids_v2/data.py` (audit, dedup, conflict removal), `models.Prep` |
| six-model zoo | `nids_v2/models.py` (nine classifiers + autoencoder layer) |
| FGSM/PGD/GA/RL/adaptive attack cells | `nids_v2/attacks.py` + `nids_v2/constraints.py` |
| transferability + t-test cells | `nids_v2/experiments.py`, `nids_v2/stats.py` (permutation test) |
| multi-layer + epsilon cells | `nids_v2/experiments.py` (`exp_multilayer`, `exp_epsilon`) |
