"""Gbr. 1 (rerata A vs anggaran q, aturan usulan, GB, h=5) + verifikasi imputasi Extra Trees regresi."""
import numpy as np, pickle, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesRegressor
from common import *

R = rooms(); preds = pickle.load(open("preds.pkl", "rb")); H = 5
res = {}
for name in "AB":
    P = preds[(name, "GB")]; y, zf = P["y"], P["full"].astype(int)
    for m in (30, 60):
        S = valid_starts(P["t"], m)
        for q in (0, 2, 5, 10, 15, m):
            A = []
            for s in S:
                z = rule_inputs(zf, s, m, H, "usulan", q)
                u = offdelay(z[s - H:s + m], H)[H:]
                A.append(np.sum((y[s:s + m] == 0) & (u == 1)))
            res[(name, m, q)] = float(np.mean(A))
        print(name, m, [round(res[(name, m, q)], 2) for q in (0, 2, 5, 10, 15, m)])

import sys
if "--et" in sys.argv:
    # --- imputasi Extra Trees regresi (lux dari suhu & CO2) ---
    et_out = {}
    for name in "AB":
        tr, te = R[name]; P = preds[(name, "GB")]; y, zf = P["y"], P["full"].astype(int)
        gb = make_models()["GB"].fit(tr[FULL], tr.y)
        etr = ExtraTreesRegressor(n_estimators=200, min_samples_leaf=5, random_state=SEED, n_jobs=-1).fit(tr[NOLUX], tr.lux)
        X = te[FULL].copy(); X["lux"] = etr.predict(te[NOLUX]); zimp = gb.predict(X).astype(int)
        for m in (30, 60):
            S = valid_starts(P["t"], m)
            for dl in ("tanpa", "lima"):
                D, A = [], []
                for s in S:
                    z = zf.copy(); g = zimp[s:s + m]
                    if dl == "lima": g = np.maximum(g, (np.arange(m) >= 5).astype(int))
                    z[s:s + m] = g
                    u = offdelay(z[s - H:s + m], H)[H:]; yy = y[s:s + m]
                    D.append(np.sum((yy == 1) & (u == 0))); A.append(np.sum((yy == 0) & (u == 1)))
                D = np.array(D); et_out[f"{name}|{m}|{dl}"] = dict(meanD=D.mean(), maxD=int(D.max()), meanA=float(np.mean(A)), fracD5=float((D > 5).mean()))
                print("ET", name, m, dl, et_out[f"{name}|{m}|{dl}"])
    json.dump(et_out, open("et.json", "w"), indent=1)
    
# --- gambar ---
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8})
col = {30: "#0b3c5d", 60: "#b5470b"}
LAB = {"id": ("Ruang", "Anggaran q (sampel)", "Ā (sampel)", ","), "en": ("Room", "Budget q (samples)", "Ā (samples)", ".")}
for lang, (rt, xl, yl, dec) in LAB.items():
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.9), sharey=True)
    for ax, name in zip(axs, "AB"):
        for m, mk in ((30, "o"), (60, "s")):
            qs = [0, 2, 5, 10, 15, m]; v = [res[(name, m, q)] for q in qs]
            ax.plot(qs, v, marker=mk, ms=3, lw=1.1, color=col[m], label=f"m = {m}")
            for q in (0, 5, 15):
                ax.annotate(f"{res[(name, m, q)]:.1f}".replace(".", dec), (q, res[(name, m, q)]),
                            textcoords="offset points", xytext=(4, 3), fontsize=6.5, color=col[m])
        ax.set_title(f"{rt} {name}", fontsize=8.5); ax.set_xticks([0, 15, 30, 60]); ax.set_ylim(-3, 62)
        ax.set_xlabel(xl); ax.grid(alpha=.3, lw=.5)
    axs[0].set_ylabel(yl); axs[1].legend(fontsize=6.5, frameon=False)
    fig.tight_layout(pad=0.3); fig.savefig("../fig/fig1.png" if lang == "id" else "../fig/fig1_en.png", dpi=400)
    plt.close(fig)
