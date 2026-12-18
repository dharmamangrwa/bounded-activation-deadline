"""(1) Tabel lengkap uji kunjungan singkat (Bagian III-F) untuk beberapa aturan.
(2) Skenario kunjungan transien sintetis ala ruang tunggu SPKLU: kedatangan Poisson, lama kunjungan seragam."""
import numpy as np, json
from common import offdelay, residual

out = {}
# ---------------- (1) kunjungan singkat: riwayat kosong, r = 0, p = 0 ----------------
def short_visits(m, q):
    """q=None -> tahan penuh; q=0 -> aktif langsung"""
    res = []
    for L in (2, 5, 10, 15):
        for j in range(0, m - L + 1):
            if q is None:
                loss = L
            else:
                loss = min(L, max(0, q - j))
            res.append((L, loss))
    a = np.array(res)
    return dict(n=len(a), pos=int((a[:, 1] > 0).sum()), full=int((a[:, 1] == a[:, 0]).sum()),
                meanD=float(a[:, 1].mean()), maxD=int(a[:, 1].max()))

for m in (30, 60):
    for lab, q in (("tahan", None), ("langsung", 0), ("q2", 2), ("q5", 5), ("q10", 10)):
        out[f"short|{m}|{lab}"] = short_visits(m, q)
        print("pendek", m, lab, out[f"short|{m}|{lab}"])

# ---------------- (2) skenario transien sintetis ----------------
DT = 60                      # detik per sampel
HOURS = 12 * 30              # 30 hari layanan x 12 jam
N = HOURS * 3600 // DT
H, M = 5, 30


def make_trace(rate_per_h, dmin, dmax, seed):
    rng = np.random.default_rng(seed)
    t, arr = 0.0, []
    while True:
        t += rng.exponential(3600 / rate_per_h)
        if t >= N * DT:
            break
        arr.append((int(t // DT), int(rng.uniform(dmin, dmax) * 60 // DT)))
    y = np.zeros(N, int)
    for a, d in arr:
        y[a:a + max(d, 1)] = 1
    return y, arr


def evaluate(y, arr, rule, q=5, stride=2):
    z_hist = offdelay(y, 0)  # model ideal sebelum gangguan: z = y
    D, A, missed, served_any, nvis = [], [], 0, 0, 0
    starts = np.arange(15, N - M - 15, stride)
    arr_a = np.array([a for a, _ in arr]); arr_d = np.array([max(d, 1) for _, d in arr])
    for s in starts:
        z = z_hist[s - H:s + M].copy()
        p = int(z_hist[s - 1]); r = residual(z_hist, s, H); j = np.arange(M)
        if rule == "tahan":
            g = np.full(M, p)
        elif rule == "langsung":
            g = np.ones(M, int)
        elif rule == "tetap":
            g = np.maximum(p, (j >= q).astype(int))
        else:
            g = np.maximum(p, (j >= r + q).astype(int))
        z[H:] = g
        u = offdelay(z, H)[H:]
        yy = y[s:s + M]
        D.append(np.sum((yy == 1) & (u == 0))); A.append(np.sum((yy == 0) & (u == 1)))
        # kunjungan yang dimulai di dalam gangguan dan seluruhnya berakhir di dalamnya
        idx = np.where((arr_a >= s) & (arr_a + arr_d <= s + M))[0]
        for k in idx:
            a0, d0 = arr_a[k] - s, arr_d[k]
            nvis += 1
            if u[a0:a0 + d0].sum() == 0:
                missed += 1
    D, A = np.array(D), np.array(A)
    return dict(meanD=float(D.mean()), maxD=int(D.max()), meanA=float(A.mean()),
                occ=float(y.mean()), nvis=nvis, missed=missed,
                missed_frac=missed / nvis if nvis else 0.0)


for rate in (1, 3, 6):
    for (dmin, dmax) in ((5, 15), (15, 45)):
        y, arr = make_trace(rate, dmin, dmax, seed=9)
        for rule in ("tahan", "langsung", "tetap", "usulan"):
            key = f"trans|{rate}|{dmin}-{dmax}|{rule}"
            out[key] = evaluate(y, arr, rule)
            print(key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[key].items()})
json.dump(out, open("transient.json", "w"), indent=1)
