"""Validasi tambahan pada dataset publik lain dengan protokol yang sama seperti ruang A dan B.
C1, C2 : kantor Graz (Siegl dkk., Zenodo 11573783, AGPL-3.0), sampel 5 menit, label jumlah penghuni dari gambar.
D1..D6 : rumah tinggal HPDmobile (Jacoby dkk., Sci Data 2021, CC0), lingkungan 10 detik -> rerata 1 menit
         lintas hub, label hadir/tidak per rumah (divalidasi kamera).
Fitur sama dengan A/B: suhu, iluminansi, CO2 (eCO2 untuk HPDmobile). Pembagian kronologis 60/40.
Setiap ruang dilatih dan diuji terpisah; data tidak digabung."""
import numpy as np, pandas as pd, json, sys, glob, warnings
from pathlib import Path
from sklearn.metrics import f1_score
warnings.filterwarnings("ignore")
from common import make_models, FULL, NOLUX, offdelay, valid_starts, rule_inputs, ROOT
from baselines import kf_llt_fit, kf_llt_run, KFVAR, hmm_params, hmm_filter

H, QF = 5, 5


def split(df):
    df = df.dropna().sort_values("t").reset_index(drop=True)
    k = int(0.6 * len(df))
    return df.iloc[:k].reset_index(drop=True), df.iloc[k:].reset_index(drop=True)


def load_graz(r):
    d = ROOT / "dl_graz" / "data" / "intermi" / f"Room_{r}"
    f = pd.read_csv(d / "df_features.csv"); o = pd.read_csv(d / "df_occ.csv")
    df = pd.DataFrame({"t": pd.to_datetime(f.Date).dt.tz_localize(None), "temp": f.temperature, "lux": f.light,
                       "co2": f.co2, "y": (o["Image-based-occupancy"].values > 0).astype(int)})
    return split(df), 330.0


def load_hpd(h):
    d = ROOT / "dl_hpd"
    env = []
    for fn in glob.glob(str(d / f"{h}_*_ENV" / "*.csv")):
        e = pd.read_csv(fn, usecols=[0, 2, 4, 5]); e.columns = ["t", "temp", "lux", "co2"]
        env.append(e)
    e = pd.concat(env); e["t"] = pd.to_datetime(e.t).dt.floor("1min")
    e = e.groupby("t").mean()
    g = pd.concat([pd.read_csv(fn) for fn in glob.glob(str(d / f"*_{h}_groundtruth.csv"))])
    g["t"] = pd.to_datetime(g.timestamp).dt.floor("1min")
    g = g.groupby("t").occupied.max()
    df = e.join(g.rename("y"), how="inner").reset_index()
    df["y"] = df.y.astype(int)
    return split(df), 90.0


def run_room(tr, te, maxgap, m):
    y = te.y.values.astype(int)
    gb = make_models()["GB"].fit(tr[FULL], tr.y); gbn = make_models()["GB"].fit(tr[NOLUX], tr.y)
    zf = gb.predict(te[FULL]).astype(int)
    z0 = te[FULL].copy(); z0["lux"] = 0; pz = gb.predict(z0).astype(int)
    pnl = gbn.predict(te[NOLUX]).astype(int)
    S = valid_starts(te.t, m, maxgap=maxgap)
    out = {}
    # tujuh aturan kendali (Tabel III)
    for lab, rule, alt in [("utuh", "utuh", None), ("nol", "nol", pz), ("alih", "alih", pnl), ("tahan", "tahan", None),
                           ("langsung", "langsung", None), ("tetap", "tetap", None), ("usulan", "usulan", None)]:
        D = np.empty(len(S)); A = np.empty(len(S))
        for k, s in enumerate(S):
            z = rule_inputs(zf, s, m, H, rule, QF, alt)
            u = offdelay(z[s - H:s + m], H)[H:]
            yy = y[s:s + m]
            D[k] = np.sum((yy == 1) & (u == 0)); A[k] = np.sum((yy == 0) & (u == 1))
        out[lab] = dict(meanD=D.mean(), maxD=int(D.max()), meanA=A.mean())
    # pembanding literatur dengan dan tanpa tenggat lima sampel (Tabel V)
    Xte = te[FULL].values.astype(float); lux = te.lux.values.astype(float)
    pn_all = gbn.predict_proba(te[NOLUX])[:, 1]; pf_all = gb.predict_proba(te[FULL])[:, 1]
    q, r = kf_llt_fit(tr.lux.values.astype(float)[:3000])
    kfv = KFVAR(tr[FULL].values.astype(float))
    T, prior = hmm_params(tr.y.values.astype(int), None)
    methods = ["Rerata w=5", "Rerata w=15", "KF-LLT", "KF-VAR", "HMM"]
    imps = {mt: [] for mt in methods[:-1]}; hmmz = []
    for s in S:
        hi = s + m; seg = Xte[s:hi]
        for w in (5, 15):
            imp = seg.copy(); imp[:, 1] = lux[max(0, s - w):s].mean(); imps[f"Rerata w={w}"].append(imp)
        lo2 = max(0, s - 120); mm = np.zeros(hi - lo2, bool); mm[s - lo2:] = True
        imp = seg.copy(); imp[:, 1] = np.clip(kf_llt_run(lux[lo2:hi], q, r, miss=mm), 0, None)[s - lo2:]
        imps["KF-LLT"].append(imp)
        imp = seg.copy(); imp[:, 1] = np.clip(kfv.run(Xte[lo2:hi], mm), 0, None)[s - lo2:]
        imps["KF-VAR"].append(imp)
        hmmz.append((hmm_filter(pf_all[s - 1], pn_all[s:hi], T, prior) >= 0.5).astype(int))
    zalt = {mt: gb.predict(pd.DataFrame(np.vstack(v), columns=FULL)).reshape(len(S), m) for mt, v in imps.items()}
    zalt["HMM"] = np.array(hmmz)
    for mt in methods:
        for dl in ("tanpa", "lima"):
            D, A = [], []
            for k, s in enumerate(S):
                g = zalt[mt][k].astype(int)
                if dl == "lima":
                    g = np.maximum(g, (np.arange(m) >= QF).astype(int))
                zz = zf.copy(); zz[s:s + m] = g
                u = offdelay(zz[s - H:s + m], H)[H:]; yy = y[s:s + m]
                D.append(np.sum((yy == 1) & (u == 0))); A.append(np.sum((yy == 0) & (u == 1)))
            D, A = np.array(D), np.array(A)
            out[f"{mt}|{dl}"] = dict(meanD=D.mean(), maxD=int(D.max()), meanA=A.mean(), fracD5=float((D > 5).mean()))
    return len(S), out


if __name__ == "__main__":
    rooms = {"C1": lambda: load_graz("A"), "C2": lambda: load_graz("B")}
    rooms.update({f"D{i}": (lambda h=f"H{i}": load_hpd(h)) for i in range(1, 7)})
    res = {}
    for name, fn in rooms.items():
        (tr, te), maxgap = fn()
        info = dict(n_train=len(tr), n_test=len(te), occ_test=float(te.y.mean()),
                    dt_med=float(te.t.diff().dt.total_seconds().median()))
        f1 = {}
        for mn in ("LR", "GB", "ET", "MLP"):
            pf = make_models()[mn].fit(tr[FULL], tr.y).predict(te[FULL])
            pn = make_models()[mn].fit(tr[NOLUX], tr.y).predict(te[NOLUX])
            f1[mn] = (f1_score(te.y, pf), f1_score(te.y, pn))
        info["f1"] = f1
        for m in (30, 60):
            n, out = run_room(tr, te, maxgap, m)
            info[f"m{m}"] = dict(n_pos=n, **out)
        res[name] = info
        print(name, {k: v for k, v in info.items() if not k.startswith("m")})
        for m in (30, 60):
            o = info[f"m{m}"]
            print(f"  m={m} pos {o['n_pos']}: " + "  ".join(f"{k} {v['maxD']}" for k, v in o.items() if k != "n_pos"))
            print(f"     usulan meanA {o['usulan']['meanA']:.2f} tetap {o['tetap']['meanA']:.2f} langsung {o['langsung']['meanA']:.2f}")
        sys.stdout.flush()
        json.dump(res, open("extra_rooms.json", "w"), indent=1, default=float)
