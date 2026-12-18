"""Reproduksi Tabel I, II (F1) dan III (D, A selama gangguan 30 sampel, GB, h=5)."""
import numpy as np, pandas as pd, sys
from sklearn.metrics import f1_score
from common import *

np.set_printoptions(suppress=True)
R = rooms()
preds = {}
for name, (tr, te) in R.items():
    print(f"Ruang {name}: latih {len(tr)} ({tr.y.sum()}), uji {len(te)} ({te.y.sum()}), "
          f"episode uji {int(((te.y.diff().fillna(te.y)) == 1).sum())}, "
          f"selang {np.diff(te.t.values).astype('timedelta64[s]').astype(int).min()}-"
          f"{np.diff(te.t.values).astype('timedelta64[s]').astype(int).max()} s")
    for mname, _ in make_models().items():
        mf = make_models()[mname].fit(tr[FULL], tr.y)
        mn = make_models()[mname].fit(tr[NOLUX], tr.y)
        pf = mf.predict(te[FULL]); pn = mn.predict(te[NOLUX])
        z0 = te[FULL].copy(); z0["lux"] = 0
        p0 = mf.predict(z0)
        preds[(name, mname)] = dict(full=pf, nolux=pn, zero=p0, y=te.y.values, t=te.t)
        print(f"  {mname}: F1 lengkap {f1_score(te.y, pf):.3f}  tanpa lux {f1_score(te.y, pn):.3f}")

import pickle
pickle.dump(preds, open("preds.pkl", "wb"))


def evaluate(name, mname, m, h, q=5):
    P = preds[(name, mname)]
    y, zf = P["y"], P["full"].astype(int)
    S = valid_starts(P["t"], m)
    rules = [("Utuh", "utuh", None), ("Nol", "nol", P["zero"]), ("Alih model", "alih", P["nolux"]),
             ("Tahan penuh", "tahan", None), ("Aktif langsung", "langsung", None),
             (f"Tetap q={q}", "tetap", None), (f"Usulan q={q}", "usulan", None)]
    out = {}
    for lab, rule, alt in rules:
        D = np.empty(len(S)); A = np.empty(len(S))
        for k, s in enumerate(S):
            z = rule_inputs(zf, s, m, h, rule, q, alt)
            seg = z[s - h:s + m]
            u = offdelay(seg, h)[h:]
            yy = y[s:s + m]
            D[k] = np.sum((yy == 1) & (u == 0)); A[k] = np.sum((yy == 0) & (u == 1))
        out[lab] = (D.mean(), D.max(), A.mean())
    return len(S), out


if __name__ == "__main__":
    for name in "AB":
        n, out = evaluate(name, "GB", 30, 5)
        print(f"\nRuang {name}, posisi {n}")
        for k, v in out.items():
            print(f"  {k:16s} rerata D {v[0]:.3f}  maks D {v[1]:.0f}  rerata A {v[2]:.3f}")
