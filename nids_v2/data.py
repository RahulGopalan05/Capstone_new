"""Build the de-duplicated, conflict-free, balanced subsets of CSE-CIC-IDS2018 and CIC-IDS2017 (same rules for both)."""
import numpy as np, pandas as pd
from .config import DATA_2018, DATA_2017, PROC, DS_SEED, MIN_CLASS_SIZE, SAMPLE_PER_CLASS, SHORTCUT_FEATURES

# CIC-IDS2017 (parquet) column names -> CSE-CIC-IDS2018 names
MAP_2017 = {
    "Total Fwd Packets": "Tot Fwd Pkts", "Total Backward Packets": "Tot Bwd Pkts", "Fwd Packets Length Total": "TotLen Fwd Pkts",
    "Bwd Packets Length Total": "TotLen Bwd Pkts", "Fwd Packet Length Max": "Fwd Pkt Len Max", "Fwd Packet Length Min": "Fwd Pkt Len Min",
    "Fwd Packet Length Mean": "Fwd Pkt Len Mean", "Fwd Packet Length Std": "Fwd Pkt Len Std", "Bwd Packet Length Max": "Bwd Pkt Len Max",
    "Bwd Packet Length Min": "Bwd Pkt Len Min", "Bwd Packet Length Mean": "Bwd Pkt Len Mean", "Bwd Packet Length Std": "Bwd Pkt Len Std",
    "Flow Bytes/s": "Flow Byts/s", "Flow Packets/s": "Flow Pkts/s", "Fwd IAT Total": "Fwd IAT Tot", "Bwd IAT Total": "Bwd IAT Tot",
    "Fwd Header Length": "Fwd Header Len", "Bwd Header Length": "Bwd Header Len", "Fwd Packets/s": "Fwd Pkts/s", "Bwd Packets/s": "Bwd Pkts/s",
    "Packet Length Min": "Pkt Len Min", "Packet Length Max": "Pkt Len Max", "Packet Length Mean": "Pkt Len Mean", "Packet Length Std": "Pkt Len Std",
    "Packet Length Variance": "Pkt Len Var", "FIN Flag Count": "FIN Flag Cnt", "SYN Flag Count": "SYN Flag Cnt", "RST Flag Count": "RST Flag Cnt",
    "PSH Flag Count": "PSH Flag Cnt", "ACK Flag Count": "ACK Flag Cnt", "URG Flag Count": "URG Flag Cnt", "ECE Flag Count": "ECE Flag Cnt",
    "Avg Packet Size": "Pkt Size Avg", "Avg Fwd Segment Size": "Fwd Seg Size Avg", "Avg Bwd Segment Size": "Bwd Seg Size Avg",
    "Fwd Avg Bytes/Bulk": "Fwd Byts/b Avg", "Fwd Avg Packets/Bulk": "Fwd Pkts/b Avg", "Fwd Avg Bulk Rate": "Fwd Blk Rate Avg",
    "Bwd Avg Bytes/Bulk": "Bwd Byts/b Avg", "Bwd Avg Packets/Bulk": "Bwd Pkts/b Avg", "Bwd Avg Bulk Rate": "Bwd Blk Rate Avg",
    "Subflow Fwd Packets": "Subflow Fwd Pkts", "Subflow Fwd Bytes": "Subflow Fwd Byts", "Subflow Bwd Packets": "Subflow Bwd Pkts",
    "Subflow Bwd Bytes": "Subflow Bwd Byts", "Init Fwd Win Bytes": "Init Fwd Win Byts", "Init Bwd Win Bytes": "Init Bwd Win Byts",
    "Fwd Act Data Packets": "Fwd Act Data Pkts",
}
BENIGN = {"cic2018": "Benign", "cic2017": "Benign"}


def _files(name):
    return sorted(DATA_2018.glob("*.csv")) if name == "cic2018" else sorted(DATA_2017.glob("*.parquet"))


def _read(name, fp):
    if name == "cic2018":
        df = pd.read_csv(fp); df.columns = df.columns.str.strip()
    else:
        df = pd.read_parquet(fp).rename(columns=MAP_2017)
        df["Label"] = df["Label"].astype(str).str.replace("\ufffd", "-", regex=False)
    return df


def _paths(name):
    return PROC / f"v2_{name}_meta.parquet", PROC / f"v2_{name}_selected.npz"


def build_meta(name="cic2018"):
    meta_p, _ = _paths(name)
    if meta_p.exists():
        return pd.read_parquet(meta_p)
    parts = []
    for fid, fp in enumerate(_files(name)):
        df = _read(name, fp)
        feats = df.drop(columns=["Label"])
        finite = np.isfinite(feats.to_numpy(dtype=np.float64)).all(1)
        h = pd.util.hash_pandas_object(feats, index=False).values
        part = pd.DataFrame({"h": h, "label": df["Label"].values, "fid": fid, "rid": np.arange(len(df), dtype=np.int64)})
        parts.append(part[finite])
        print(f"  hashed {fp.name}: {len(df):,} rows ({int((~finite).sum())} non-finite dropped)", flush=True)
    meta = pd.concat(parts, ignore_index=True)
    meta.to_parquet(meta_p)
    return meta


def select(meta, report=True):
    n_raw = meta.groupby("label").size()
    nl = meta.groupby("h")["label"].nunique()
    conflict = set(nl[nl > 1].index)
    is_conf = meta["h"].isin(conflict)
    conf_by_class = meta[is_conf].groupby("label").size()
    clean = meta[~is_conf].drop_duplicates(subset="h")
    n_uniq = clean.groupby("label").size()
    keep, excluded = [], {}
    for l in sorted(l for l in n_uniq.index if l != "Benign"):
        c = clean[clean.label == l]
        if len(c) < MIN_CLASS_SIZE:
            excluded[l] = len(c); continue
        keep.append(c.sample(min(SAMPLE_PER_CLASS, len(c)), random_state=DS_SEED))
    atk = pd.concat(keep)
    ben = clean[clean.label == "Benign"].sample(len(atk), random_state=DS_SEED)
    sel = pd.concat([atk, ben]).sample(frac=1, random_state=DS_SEED).reset_index(drop=True)
    tab = pd.DataFrame({"raw": n_raw, "in_conflict": conf_by_class, "unique_clean": n_uniq}).fillna(0).astype(int)
    tab["selected"] = sel.groupby("label").size().reindex(tab.index).fillna(0).astype(int)
    tab["status"] = ["excluded (<%d unique)" % MIN_CLASS_SIZE if l in excluded else "kept" for l in tab.index]
    if report:
        print(tab.to_string())
        print(f"\nconflicting feature-vectors removed: {len(conflict):,} ({int(is_conf.sum()):,} rows)")
        print(f"final rows: {len(sel):,} | attack {len(atk):,} | benign {len(ben):,}")
    return sel, excluded, tab


def selection_table(name="cic2018"):
    return select(build_meta(name), report=False)[2]


def load_dataset(name="cic2018"):
    """Returns X (float64, raw), labels (str array), feature names."""
    _, cache = _paths(name)
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return d["X"], d["labels"], list(d["features"])
    sel, _, _ = select(build_meta(name))
    out, feats = None, None
    for fid, fp in enumerate(_files(name)):
        rows = sel[sel.fid == fid]
        if not len(rows):
            continue
        df = _read(name, fp)
        feats = [c for c in df.columns if c != "Label"]
        blk = pd.DataFrame(df.iloc[rows["rid"].values][feats].to_numpy(dtype=np.float64), index=rows.index)
        blk["__label"] = rows["label"].values
        out = blk if out is None else pd.concat([out, blk])
    out = out.loc[sel.index]
    labels = out.pop("__label").to_numpy()
    X = out.to_numpy(dtype=np.float64)
    assert np.isfinite(X).all(), "non-finite values present"
    np.savez(cache, X=X, labels=labels, features=np.array(feats))
    return X, labels, feats


def feature_set(feats, X, which="robust"):
    """Model-input columns. 'robust' drops host/service shortcut features; both drop constant columns."""
    const = {f for j, f in enumerate(feats) if X[:, j].min() == X[:, j].max()}
    drop = set(const) | (set(SHORTCUT_FEATURES) if which == "robust" else set())
    return [f for f in feats if f not in drop], sorted(str(c) for c in const)
