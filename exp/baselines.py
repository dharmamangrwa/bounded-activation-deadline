"""Pembanding literatur untuk sensor iluminansi hilang: imputasi rata-rata (validasi Tabel V),
Kalman filter univariat (local linear trend), Kalman filter multivariat VAR(1), dan filter Markov (HMM)."""
import numpy as np, pickle, json, sys, warnings
warnings.filterwarnings("ignore")
from common import *

R = rooms()
preds = pickle.load(open("preds.pkl", "rb"))
H, QF = 5, 5


# ---------- Kalman univariat: local linear trend, parameter dari data latih (MLE grid) ----------
def kf_llt_fit(x):
    best = None
    for lq in np.linspace(-6, 1, 15):
        for lr in np.linspace(-6, 1, 15):
            ll = kf_llt_run(x, np.exp(lq), np.exp(lr), loglik=True)
            if best is None or ll > best[0]:
                best = (ll, np.exp(lq), np.exp(lr))
    return best[1], best[2]


def kf_llt_run(x, q, r, miss=None, loglik=False):
    F = np.array([[1, 1], [0, 1.]]); Hm = np.array([1, 0.])
    sc = np.std(x) if loglik else 1.0
    Q = np.diag([q, q * 0.1]) * sc**2; Rr = r * sc**2
    m = np.array([x[0], 0.]); P = np.eye(2) * 1e3
    out = np.empty(len(x)); ll = 0.0
    for t in range(len(x)):
        m = F @ m; P = F @ P @ F.T + Q
        out[t] = m[0]
        if miss is not None and miss[t]:
            continue
        S = Hm @ P @ Hm + Rr; K = P @ Hm / S; e = x[t] - Hm @ m
        ll += -0.5 * (np.log(2 * np.pi * S) + e * e / S)
        m = m + K * e; P = P - np.outer(K, Hm @ P)
    return ll if loglik else out


# ---------- Kalman multivariat: VAR(1) pada [temp, lux, co2] terstandardisasi ----------
class KFVAR:
    def __init__(self, X):
        self.mu, self.sd = X.mean(0), X.std(0)
        Z = (X - self.mu) / self.sd
        Y, Xl = Z[1:], np.c_[Z[:-1], np.ones(len(Z) - 1)]
        W, *_ = np.linalg.lstsq(Xl, Y, rcond=None)
        self.A, self.c = W[:3].T, W[3]
        E = Y - Xl @ W
        self.Q = np.cov(E.T); self.R = np.eye(3) * 1e-4

    def run(self, X, miss_lux):
        Z = (X - self.mu) / self.sd
        m = Z[0].copy(); P = np.eye(3)
        out = np.empty(len(Z))
        for t in range(len(Z)):
            m = self.A @ m + self.c; P = self.A @ P @ self.A.T + self.Q
            obs = [0, 2] if miss_lux[t] else [0, 1, 2]
            Hm = np.eye(3)[obs]
            S = Hm @ P @ Hm.T + self.R[np.ix_(obs, obs)]
            K = P @ Hm.T @ np.linalg.inv(S)
            m = m + K @ (Z[t, obs] - Hm @ m); P = P - K @ Hm @ P
            out[t] = m[1]
        return out * self.sd[1] + self.mu[1]


# ---------- Filter Markov dua keadaan (HMM) ----------
def hmm_params(ytr, ptr_nolux):
    T = np.zeros((2, 2))
    for a, b in zip(ytr[:-1], ytr[1:]):
        T[a, b] += 1
    T = (T + 1) / (T + 1).sum(1, keepdims=True)
    prior = ytr.mean()
    return T, prior


def hmm_filter(b0, pn, T, prior):
    """b0 = keyakinan hadir sebelum gangguan; pn = peluang hadir model tanpa lux selama gangguan"""
    b = b0; out = np.empty(len(pn))
    po = prior / (1 - prior)
    for k, p in enumerate(pn):
        b = b * T[1, 1] + (1 - b) * T[0, 1]
        p = np.clip(p, 1e-4, 1 - 1e-4)
        lr = (p / (1 - p)) / po
        b = b * lr / (b * lr + (1 - b))
        out[k] = b
    return out


def run_room(name, m):
    tr, te = R[name]
    P = preds[(name, "GB")]
    y, zf = P["y"], P["full"].astype(int)
    S = valid_starts(te.t, m)
    gb = make_models()["GB"].fit(tr[FULL], tr.y)
    gbn = make_models()["GB"].fit(tr[NOLUX], tr.y)
    Xte = te[FULL].values.astype(float)
    lux = te.lux.values.astype(float)
    pn_all = gbn.predict_proba(te[NOLUX])[:, 1]
    pf_all = gb.predict_proba(te[FULL])[:, 1]
    q, r = kf_llt_fit(tr.lux.values.astype(float)[:3000])
    kfv = KFVAR(tr[FULL].values.astype(float))
    T, prior = hmm_params(tr.y.values.astype(int), None)

    methods = ["Rerata w=5", "Rerata w=15", "KF-LLT", "KF-VAR", "HMM"]
    imps = {mt: [] for mt in methods if mt != "HMM"}
    hmmz = []
    for s in S:
        lo, hi = s - 15, s + m
        seg = Xte[s:hi]
        for w in (5, 15):
            imp = seg.copy(); imp[:, 1] = lux[s - w:s].mean(); imps[f"Rerata w={w}"].append(imp)
        lo2 = max(0, s - 120)
        mm = np.zeros(hi - lo2, bool); mm[s - lo2:] = True
        est = np.clip(kf_llt_run(lux[lo2:hi], q, r, miss=mm), 0, None)
        imp = seg.copy(); imp[:, 1] = est[s - lo2:]; imps["KF-LLT"].append(imp)
        est = np.clip(kfv.run(Xte[lo2:hi], mm), 0, None)
        imp = seg.copy(); imp[:, 1] = est[s - lo2:]; imps["KF-VAR"].append(imp)
        b = hmm_filter(pf_all[s - 1], pn_all[s:s + m], T, prior)
        hmmz.append((b >= 0.5).astype(int))
    import pandas as pd
    zalt_all = {mt: gb.predict(pd.DataFrame(np.vstack(v), columns=FULL)).reshape(len(S), m) for mt, v in imps.items()}
    zalt_all["HMM"] = np.array(hmmz)
    res = {f"{mt}|{dl}": ([], []) for mt in methods for dl in ("tanpa", "lima")}
    for k, s in enumerate(S):
        yy = y[s:s + m]
        for mt in methods:
            for dl in ("tanpa", "lima"):
                zz = zf.copy()
                g = zalt_all[mt][k].astype(int)
                if dl == "lima":
                    g = np.maximum(g, (np.arange(m) >= QF).astype(int))
                zz[s:s + m] = g
                u = offdelay(zz[s - H:s + m], H)[H:]
                res[f"{mt}|{dl}"][0].append(np.sum((yy == 1) & (u == 0)))
                res[f"{mt}|{dl}"][1].append(np.sum((yy == 0) & (u == 1)))
    out = {}
    for k, (D, A) in res.items():
        D, A = np.array(D), np.array(A)
        out[k] = dict(meanD=D.mean(), maxD=int(D.max()), meanA=A.mean(), fracD5=float((D > 5).mean()))
    return len(S), out


if __name__ == "__main__":
    allres = {}
    for m in (30, 60):
        for name in "AB":
            n, out = run_room(name, m)
            allres[f"{name}|{m}"] = out
            print(f"\nRuang {name}, m={m}, posisi {n}")
            for k, v in out.items():
                print(f"  {k:20s} D {v['meanD']:.3f}  maks {v['maxD']:2d}  A {v['meanA']:.3f}  D>5 {100*v['fracD5']:.2f}%")
            sys.stdout.flush()
    json.dump(allres, open("baselines.json", "w"), indent=1)
