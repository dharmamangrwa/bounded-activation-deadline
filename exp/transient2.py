"""Skenario transien v2:
(a) kedatangan Poisson sintetis (6 skenario) dan (b) jejak kedatangan nyata dari sesi pengisian publik
Town of Cary 2022 (CC0), masing-masing dengan galat pengklasifikasi yang dikalibrasi dari GB ruang A
dan 20 seed. Evaluasi tervektorisasi."""
import numpy as np, pandas as pd, json, pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
H, M, Q = 5, 30, 5
NSEED = 20

# ---------- kalibrasi galat dari GB ruang A (data uji, model lengkap) ----------
P = pickle.load(open("preds.pkl", "rb"))[("A", "GB")]
yA, zA = P["y"].astype(int), P["full"].astype(int)


def err_params(y, z, state):
    m = y == state
    e = (z != y) & m
    rate = e.sum() / m.sum()
    # rata-rata panjang rangkaian galat dalam keadaan tsb
    runs, cur = [], 0
    for k in range(len(y)):
        if e[k]:
            cur += 1
        elif cur:
            runs.append(cur); cur = 0
    if cur: runs.append(cur)
    return float(rate), float(np.mean(runs)) if runs else 1.0


FN = err_params(yA, zA, 1)   # (laju, panjang rangkaian) saat hadir
FP = err_params(yA, zA, 0)   # saat kosong
print("galat GB ruang A: FN", FN, "FP", FP)


def corrupt(y, rng):
    """galat Markov dua keadaan per kondisi y dengan laju stasioner & panjang rangkaian sesuai kalibrasi"""
    z = y.copy()
    e = 0
    for k in range(len(y)):
        rate, L = FN if y[k] == 1 else FP
        p_exit = 1.0 / L
        p_enter = rate * p_exit / max(1e-9, 1 - rate)
        e = (rng.random() >= p_exit) if e else (rng.random() < p_enter)
        if e:
            z[k] = 1 - y[k]
    return z


def offdelay_rows(Z, h):
    U = Z.copy()
    for i in range(1, h + 1):
        U[:, i:] = np.maximum(U[:, i:], Z[:, :-i])
    return U


def evaluate(y, z, visits, stride):
    """y: label, z: masukan pengklasifikasi sebelum/ sesudah gangguan; visits: list (awal, lama) dalam sampel"""
    y = y.astype(np.int8); z = z.astype(np.int8)
    n = len(y)
    S = np.arange(H + 15, n - M - 15, stride)
    idx = S[:, None] + np.arange(-H, M)[None, :]
    Zw = z[idx]; Y = y[S[:, None] + np.arange(M)[None, :]]
    p = z[S - 1]
    r = np.zeros(len(S), int)
    for i in range(1, H + 1):
        r = np.maximum(r, (H - i + 1) * z[S - i])
    j = np.arange(M)[None, :]
    G = {"tahan": np.repeat(p[:, None], M, 1),
         "langsung": np.ones((len(S), M), np.int8),
         "tetap": np.maximum(p[:, None], (j >= Q).astype(np.int8)),
         "usulan": np.maximum(p[:, None], (j >= r[:, None] + Q).astype(np.int8))}
    va = np.array([a for a, _ in visits]); vd = np.array([max(1, d) for _, d in visits])
    out = {}
    for rule, g in G.items():
        Z = Zw.copy(); Z[:, H:] = g
        U = offdelay_rows(Z, H)[:, H:]
        D = ((Y == 1) & (U == 0)).sum(1); A = ((Y == 0) & (U == 1)).sum(1)
        # kunjungan yang dimulai dan berakhir di dalam gangguan
        nv = miss = 0
        cU = np.concatenate([np.zeros((len(S), 1), np.int32), np.cumsum(U, 1, dtype=np.int32)], 1)
        for a, d in zip(va, vd):
            if d > M: continue
            lo = np.searchsorted(S, a + d - M); hi = np.searchsorted(S, a, side="right")
            if hi <= lo: continue
            rows = np.arange(lo, hi); off = a - S[rows]
            served = cU[rows, off + d] - cU[rows, off]
            nv += len(rows); miss += int((served == 0).sum())
        out[rule] = dict(meanD=float(D.mean()), maxD=int(D.max()), meanA=float(A.mean()),
                         missed=miss / nv if nv else 0.0, nvis=nv)
    return out


def trace_from_visits(n, visits):
    y = np.zeros(n, int)
    for a, d in visits:
        y[a:a + max(1, d)] = 1
    return y


def summarize(runs):
    res = {}
    for rule in [k for k in runs[0] if not k.startswith("_")]:
        res[rule] = {}
        for k in ("meanD", "meanA", "missed"):
            v = np.array([r[rule][k] for r in runs])
            res[rule][k] = [float(v.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        res[rule]["maxD"] = int(max(r[rule]["maxD"] for r in runs))
        res[rule]["nvis"] = int(np.mean([r[rule]["nvis"] for r in runs]))
    res["dA"] = None
    dA = np.array([r["tetap"]["meanA"] - r["usulan"]["meanA"] for r in runs])
    dD = np.array([r["usulan"]["meanD"] - r["tetap"]["meanD"] for r in runs])
    res["dA"] = [float(dA.mean()), float(np.percentile(dA, 2.5)), float(np.percentile(dA, 97.5))]
    res["dD"] = [float(dD.mean()), float(np.percentile(dD, 2.5)), float(np.percentile(dD, 97.5))]
    res["occ"] = float(np.mean([r["_occ"] for r in runs]))
    return res


OUT = {"err": {"FN": FN, "FP": FP}}
# ---------- (a) Poisson sintetis ----------
N = 12 * 30 * 60
for rate in (1, 3, 6):
    for dmin, dmax in ((5, 15), (15, 45)):
        runs = []
        for sd in range(NSEED):
            rng = np.random.default_rng(1000 + sd)
            t, vis = 0.0, []
            while True:
                t += rng.exponential(60 / rate)
                if t >= N: break
                vis.append((int(t), int(rng.uniform(dmin, dmax))))
            y = trace_from_visits(N, vis); z = corrupt(y, rng)
            o = evaluate(y, z, vis, stride=2); o["_occ"] = y.mean(); runs.append(o)
        key = f"poisson|{rate}|{dmin}-{dmax}"
        OUT[key] = summarize(runs)
        print(key, {k: (v if not isinstance(v, dict) else (round(v['meanD'][0], 3), v['maxD'], round(v['meanA'][0], 2), round(100 * v['missed'][0], 2))) for k, v in OUT[key].items()})

# ---------- (b) jejak nyata Town of Cary 2022 ----------
d = pd.read_csv(ROOT / "dl_ev" / "cary.csv")
d["t"] = pd.to_datetime(d.start_date, utc=True).dt.tz_convert("America/New_York")
d["dur"] = pd.to_timedelta(d.charging_time_hh_mm_ss).dt.total_seconds() / 60
d = d[(d.dur >= 1) & (d.t.dt.year == 2022)].sort_values("t")
t0 = pd.Timestamp("2022-01-01", tz="America/New_York")
a = ((d.t - t0).dt.total_seconds() // 60).astype(int).values
NR = 365 * 24 * 60
OUT["cary_info"] = dict(sessions=int(len(d)), per_day=len(d) / 365, med_dur=float(d.dur.median()))
VARS = [("aktual", 1.0, 1.0, None), ("maks45", 1.0, 1.0, 45),
        ("p50", 0.5, 1.0, None), ("p20", 0.2, 1.0, None),
        ("f50", 1.0, 0.5, None), ("f20", 1.0, 0.2, None)]
for lab, pstay, frac, cap in VARS:
    runs = []
    for sd in range(NSEED):
        rng = np.random.default_rng(2000 + sd)
        dur = d.dur.values * frac
        if cap is not None: dur = np.minimum(dur, cap)
        keep = rng.random(len(dur)) < pstay
        vis = [(int(x), max(1, int(round(v)))) for x, v, k in zip(a, dur, keep) if k]
        y = trace_from_visits(NR, vis)
        z = corrupt(y, rng)
        o = evaluate(y, z, vis, stride=10); o["_occ"] = y.mean(); runs.append(o)
    OUT[f"cary|{lab}"] = summarize(runs)
    print(lab, {k: (v if not isinstance(v, dict) else (round(v['meanD'][0], 3), v['maxD'], round(v['meanA'][0], 2), round(100 * v['missed'][0], 2))) for k, v in OUT[f"cary|{lab}"].items()}, flush=True)
json.dump(OUT, open("transient2.json", "w"), indent=1)
