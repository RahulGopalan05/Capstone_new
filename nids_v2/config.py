from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_2018 = ROOT / "data" / "CSE-CIC-IDS2018"
DATA_2017 = ROOT / "data" / "CIC-IDS2017"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"
MODELS = ROOT / "models"
RUNS = RESULTS / "per_seed"          # per-seed CSVs written by run_baseline / experiments / defense
OUTCOMES = RESULTS / "outcomes"      # compact per-flow evasion outcomes (input of the transfer statistics)
for _d in (PROC, RESULTS, FIGS, MODELS, RUNS, OUTCOMES):
    _d.mkdir(parents=True, exist_ok=True)

DS_SEED = 42
MIN_CLASS_SIZE = 1000
SAMPLE_PER_CLASS = 30000
SEEDS = list(range(42, 52))

# Features that identify the attacker's host/TCP stack or service rather than attack behaviour.
SHORTCUT_FEATURES = ["Dst Port", "Protocol", "Fwd Seg Size Min", "Init Fwd Win Byts", "Init Bwd Win Byts"]
