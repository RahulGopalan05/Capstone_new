import sys, time
import pandas as pd
from . import pipeline as P
from .config import RUNS


def main(seeds, which, dataset="cic2018"):
    key = which if dataset == "cic2018" else f"{dataset}_{which}"
    for s in seeds:
        out = RUNS / f"baseline_{key}_s{s}.csv"
        if out.exists():
            continue
        t = time.time(); ctx = P.prepare(s, which, dataset); clfs, ae, dets, times = P.get_models(ctx)
        x, y, z = P.baseline_tables(ctx, clfs, dets, times)
        y.to_csv(RUNS / f"baseline_perclass_{key}_s{s}.csv", index=False); z.to_csv(RUNS / f"baseline_ae_{key}_s{s}.csv", index=False); x.to_csv(out, index=False)
        print(f"seed {s} ({key}) done in {time.time()-t:.0f}s"); print(x[["model", "f1", "auc", "fpr", "ppv_at_1pct_prevalence"]].round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main([int(s) for s in sys.argv[2].split(",")], sys.argv[1], sys.argv[3] if len(sys.argv) > 3 else "cic2018")
