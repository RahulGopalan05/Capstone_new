"""Packet-level feasibility check, independent of constraints.Schema: for a sample of adversarial flows
produced by the feasible-attacker Schema, synthesize an actual packet sequence (scapy) consistent with the
full target flow-level feature vector, independently re-extract flow features with nfstream (a different
tool from the one that produced the dataset's labels), and report how closely the re-extraction matches
the targets. This is an independent check on packet-level realizability, not just the algebraic-identity
check in verify_identities.py.

Convention note found by calibration: nfstream reports packet size as the full captured Ethernet frame
(header-inclusive), while CICFlowMeter's "Pkt Len" features are the L4 payload size only (~87% of flows
have Fwd/Bwd Pkt Len Min == 0, i.e. pure control packets with no payload -- confirmed against the raw
dataset). All packets built here use fixed header sizes (no TCP options), so nfstream's frame bytes are
converted to payload bytes by subtracting packets * HDR_TCP (54) or HDR_UDP (42) before comparing to the
dataset's targets. This conversion is applied explicitly below, not assumed silently.

Run as:
    python -m nids_v2.packet_feasibility [seed]
Writes results/tables/packet_feasibility.csv.
"""
import sys, os, tempfile, warnings
import numpy as np, pandas as pd

from . import experiments as E
from . import data as D
from .config import RESULTS

warnings.filterwarnings("ignore")
os.environ.setdefault("SCAPY_USE_PCAPDNET", "0")
from scapy.all import Ether, IP, TCP, UDP, Raw, wrpcap  # noqa: E402
from nfstream import NFStreamer  # noqa: E402

HDR_TCP, HDR_UDP = 54, 42  # Ether(14)+IP(20)+TCP(20)/UDP(8), no options
PROTO_TCP, PROTO_UDP = 6, 17
N_FLOWS = 12


def two_point_series(n, total, lo, hi, rng, nonneg_gaps=False):
    """n integers in [lo,hi] summing exactly to `total` (clipped if infeasible), mean-matched via a
    two-level mixture then exact-adjusted by +-1 steps. Crude by design: matches sum and bounds exactly,
    variance only approximately."""
    if n <= 0:
        return np.array([], dtype=np.int64)
    lo = max(0, int(round(lo))) if nonneg_gaps else int(round(lo))
    hi = int(round(hi))
    if hi < lo:
        hi = lo
    total = int(round(total))
    total = min(max(total, lo * n), hi * n) if hi > lo else total
    if hi == lo:
        base = total // n
        out = np.full(n, base, dtype=np.int64)
        out[: total - base * n] += 1
        return out
    mean = min(max(total / n, lo), hi)
    p = (mean - lo) / (hi - lo)
    n_hi = int(round(min(max(p, 0.0), 1.0) * n))
    out = np.array([hi] * n_hi + [lo] * (n - n_hi), dtype=np.int64)
    rng.shuffle(out)
    diff = int(total - out.sum())
    i, guard = 0, 0
    while diff != 0 and guard < 20000:
        idx = i % n
        step = 1 if diff > 0 else -1
        nv = out[idx] + step
        if lo <= nv <= hi:
            out[idx] = nv
            diff -= step
        i += 1; guard += 1
    return out


def build_flow_pcap(path, proto, nf, nb, lf_bytes, lb_bytes, fwd_lenbounds, bwd_lenbounds,
                     duration_us, fwd_iat, bwd_iat, rng):
    """fwd_iat/bwd_iat: (tot, mean, min, max) in microseconds, possibly inconsistent -- we only use tot/min/max."""
    pkts = []
    is_tcp = proto == PROTO_TCP
    hdr = HDR_TCP if is_tcp else HDR_UDP

    def sizes(n, total_bytes, bounds, reserve_zero_first):
        lo, hi = max(0, bounds[0]), max(bounds[0], bounds[1])
        if reserve_zero_first and n > 0:
            rest = two_point_series(n - 1, total_bytes, lo, hi, rng) if n > 1 else np.array([], dtype=np.int64)
            return np.concatenate([[0], rest])
        return two_point_series(n, total_bytes, lo, hi, rng)

    fwd_sizes = sizes(nf, lf_bytes, fwd_lenbounds, is_tcp and nf > 0)
    bwd_sizes = sizes(nb, lb_bytes, bwd_lenbounds, is_tcp and nb > 0)

    def gaps(n, tot, lo, hi):
        if n <= 1:
            return np.array([], dtype=np.int64)
        return two_point_series(n - 1, max(tot, 0), lo, hi, rng, nonneg_gaps=True)

    fwd_gaps = gaps(nf, fwd_iat[0], fwd_iat[2], fwd_iat[3])
    bwd_gaps = gaps(nb, bwd_iat[0], bwd_iat[2], bwd_iat[3])
    t_fwd = np.concatenate([[0], np.cumsum(fwd_gaps)]) if nf > 0 else np.array([])
    t_bwd = (np.concatenate([[0], np.cumsum(bwd_gaps)]) + max(1.0, duration_us / max(nf + nb, 1) / 2)) if nb > 0 else np.array([])

    span = max(t_fwd.max() if len(t_fwd) else 0, t_bwd.max() if len(t_bwd) else 0, 1.0)
    scale = duration_us / span if span > 0 else 1.0
    t_fwd = t_fwd * scale
    t_bwd = t_bwd * scale

    src, dst = "10.1.1.1", "10.1.1.2"
    sport, dport = int(40000 + rng.integers(0, 20000)), 80
    seq_f, seq_b = 1000, 1

    def mk(t_us, size, is_fwd, idx, n_this):
        nonlocal seq_f, seq_b
        a, b = (src, dst) if is_fwd else (dst, src)
        pa, pb = (sport, dport) if is_fwd else (dport, sport)
        if is_tcp:
            if idx == 0 and is_fwd:
                flags = "S"
            elif idx == 0 and not is_fwd:
                flags = "SA"
            else:
                flags = "PA" if size > 0 else "A"
            pkt = Ether() / IP(src=a, dst=b) / TCP(sport=pa, dport=pb, flags=flags,
                                                     seq=(seq_f if is_fwd else seq_b),
                                                     ack=(seq_b if is_fwd else seq_f) if idx > 0 else 0)
            if is_fwd:
                seq_f += max(size, 1)
            else:
                seq_b += max(size, 1)
            if size > 0:
                pkt = pkt / Raw(b"A" * int(size))
        else:
            pkt = Ether() / IP(src=a, dst=b) / UDP(sport=pa, dport=pb)
            if size > 0:
                pkt = pkt / Raw(b"A" * int(size))
        pkt.time = t_us / 1e6
        return pkt

    for i, (t, s) in enumerate(zip(t_fwd, fwd_sizes)):
        pkts.append(mk(t, s, True, i, nf))
    for i, (t, s) in enumerate(zip(t_bwd, bwd_sizes)):
        pkts.append(mk(t, s, False, i, nb))
    pkts.sort(key=lambda p: p.time)
    if not pkts:
        return False
    t0 = pkts[0].time
    for p in pkts:
        p.time -= t0
    wrpcap(path, pkts)
    return True


def extract_flow(S, idx_in_full, cols_full, X_full):
    """Return dict of raw target feature values for one flow by name, from the full (unfiltered) feature set."""
    return {c: float(X_full[idx_in_full, j]) for j, c in enumerate(cols_full)}


def run(seed=42, n_flows=N_FLOWS):
    rng = np.random.default_rng(seed)
    S = E.setup(seed, n_adv=2000)
    X_full, labels_full, feats_full = D.load_dataset("cic2018")
    cols_robust = S["ctx"]["cols"]
    rob_pos_in_full = {c: feats_full.index(c) for c in cols_robust if c in feats_full}

    schema = E.schema_for(S, rho=0.3)
    x0 = S["x0"]
    rows, pcap_dir = [], tempfile.mkdtemp(prefix="pkt_feas_")

    candidates = []
    for name, atk, src in (("PGD/MLP-A", "PGD", "MLP-A"), ("GCS/XGB", "GCS", "XGB")):
        if atk == "PGD" and not S["clfs"][src].differentiable:
            continue
        x_adv, _, _ = E.craft(S, schema, atk, src, tag="pktfeas")
        ev, _ = E.outcomes(S, x_adv)
        evaded_src = np.where(ev.any(1))[0]
        for i in evaded_src[: n_flows]:
            candidates.append((name, i, x0[i].cpu().numpy(), x_adv[i].cpu().numpy()))
        if len(candidates) >= n_flows:
            break

    picked = candidates[:n_flows]
    for tag, i, x0_row, xadv_row in picked:
        full_row = X_full[S["idx"][i]].copy()
        proto = float(full_row[feats_full.index("Protocol")])
        if proto not in (PROTO_TCP, PROTO_UDP):
            continue
        target = full_row.copy()
        for c, jf in rob_pos_in_full.items():
            target[jf] = xadv_row[cols_robust.index(c)]
        g = {c: target[feats_full.index(c)] for c in feats_full}

        nf, nb = int(round(g["Tot Fwd Pkts"])), int(round(g["Tot Bwd Pkts"]))
        if nf <= 0:
            continue
        lf, lb = g["TotLen Fwd Pkts"], g["TotLen Bwd Pkts"]
        pcap_path = os.path.join(pcap_dir, f"flow_{tag.replace('/', '_')}_{i}.pcap")
        try:
            ok = build_flow_pcap(
                pcap_path, int(proto), nf, nb, lf, lb,
                (g["Fwd Pkt Len Min"], g["Fwd Pkt Len Max"]), (g["Bwd Pkt Len Min"], g["Bwd Pkt Len Max"]),
                g["Flow Duration"],
                (g["Fwd IAT Tot"], g["Fwd IAT Mean"], g["Fwd IAT Min"], g["Fwd IAT Max"]),
                (g["Bwd IAT Tot"], g["Bwd IAT Mean"], g["Bwd IAT Min"], g["Bwd IAT Max"]),
                rng,
            )
        except Exception as e:
            rows.append(dict(flow=f"{tag}_{i}", status=f"build_error: {e}"))
            continue
        if not ok:
            rows.append(dict(flow=f"{tag}_{i}", status="empty_flow"))
            continue

        try:
            streamer = NFStreamer(source=pcap_path, statistical_analysis=True)
            fdf = streamer.to_pandas()
        except Exception as e:
            rows.append(dict(flow=f"{tag}_{i}", status=f"nfstream_error: {e}"))
            continue
        if len(fdf) == 0:
            rows.append(dict(flow=f"{tag}_{i}", status="nfstream_no_flow"))
            continue
        r = fdf.iloc[0]
        hdr = HDR_TCP if int(proto) == PROTO_TCP else HDR_UDP
        obs_nf, obs_nb = int(r["src2dst_packets"]), int(r["dst2src_packets"])
        obs_lf = max(0.0, r["src2dst_bytes"] - hdr * obs_nf)
        obs_lb = max(0.0, r["dst2src_bytes"] - hdr * obs_nb)
        obs_dur = r["bidirectional_duration_ms"] * 1000.0

        def relerr(a, b):
            return abs(a - b) / max(abs(b), 1.0)

        metrics = dict(
            nf_err=relerr(obs_nf, nf), nb_err=relerr(obs_nb, nb),
            lf_err=relerr(obs_lf, lf), lb_err=relerr(obs_lb, lb),
            dur_err=relerr(obs_dur, g["Flow Duration"]),
        )
        tol = 0.05
        passed = all(v <= tol for v in metrics.values())
        rows.append(dict(flow=f"{tag}_{i}", status="ok", protocol=int(proto), nf_target=nf, nf_obs=obs_nf,
                          nb_target=nb, nb_obs=obs_nb, lf_target=lf, lf_obs=obs_lf, lb_target=lb, lb_obs=obs_lb,
                          dur_target_us=g["Flow Duration"], dur_obs_us=obs_dur, passed_5pct=passed, **metrics))

    df = pd.DataFrame(rows)
    (RESULTS / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / "tables" / "packet_feasibility.csv", index=False)
    ok_rows = df[df.get("status", "") == "ok"] if "status" in df else df
    print(df.to_string(index=False))
    if len(ok_rows):
        print(f"\n{len(ok_rows)}/{len(df)} flows built+extracted OK; "
              f"{int(ok_rows['passed_5pct'].sum())}/{len(ok_rows)} passed all 5 core metrics within 5%")
        print(ok_rows[["nf_err", "nb_err", "lf_err", "lb_err", "dur_err"]].describe())
    return df


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 42)
