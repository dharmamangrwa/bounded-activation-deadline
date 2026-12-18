"""Rekonstruksi pipeline eksperimen paper SPKLU (Kelompok 9) dari deskripsi di PDF."""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent.parent
SEED = 9


def load_room_a():
    d = ROOT / "dl_a"
    rd = lambda f: pd.read_csv(d / f, parse_dates=["date"])
    tr = pd.concat([rd("datatest.txt"), rd("datatraining.txt")]).sort_values("date").reset_index(drop=True)
    te = rd("datatest2.txt").sort_values("date").reset_index(drop=True)
    cols = {"Temperature": "temp", "Light": "lux", "CO2": "co2", "Occupancy": "y", "date": "t"}
    return tr.rename(columns=cols)[list(cols.values())], te.rename(columns=cols)[list(cols.values())]


def load_room_b():
    df = pd.read_csv(ROOT / "dl_b" / "Occupancy_Estimation.csv")
    df["t"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="mixed", dayfirst=False)
    df = df.sort_values("t").reset_index(drop=True)
    df = df.rename(columns={"S1_Temp": "temp", "S1_Light": "lux", "S5_CO2": "co2"})
    df["y"] = (df["Room_Occupancy_Count"] > 0).astype(int)
    df = df[["temp", "lux", "co2", "y", "t"]]
    tr = df[(df.t >= "2017-12-22") & (df.t < "2017-12-27")].reset_index(drop=True)
    te = df[(df.t >= "2018-01-10") & (df.t < "2018-01-12")].reset_index(drop=True)
    return tr, te


FULL = ["temp", "lux", "co2"]
NOLUX = ["temp", "co2"]


def make_models():
    return {
        "LR": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)),
        "GB": HistGradientBoostingClassifier(max_iter=100, learning_rate=0.08, max_leaf_nodes=15,
                                             early_stopping=False, random_state=SEED),
        "ET": ExtraTreesClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), activation="relu",
                                                             solver="adam", max_iter=500, random_state=SEED)),
    }


def rooms():
    return {"A": load_room_a(), "B": load_room_b()}


def offdelay(z, h):
    """u_t = max_{0<=i<=h} z_{t-i}"""
    z = np.asarray(z, dtype=int)
    if h == 0:
        return z.copy()
    u = z.copy()
    for i in range(1, h + 1):
        u[i:] = np.maximum(u[i:], z[:-i])
    return u


def valid_starts(t, m, pre=15, post=15, maxgap=90.0):
    """awal gangguan s: 15 riwayat + m gangguan + 15 pemulihan, jendela tidak melintasi jeda > maxgap detik"""
    n = len(t)
    dt = np.diff(t.values.astype("datetime64[ns]").astype(np.int64)) / 1e9
    bad = np.concatenate([[0], np.cumsum(dt > maxgap)])  # bad[k]-bad[j] = jumlah jeda besar antara j..k
    out = []
    for s in range(pre, n - m - post + 1):
        a, b = s - pre, s + m + post - 1
        if bad[b] - bad[a] == 0:
            out.append(s)
    return np.array(out)


def rule_inputs(zfull, s, m, h, rule, q=None, zalt=None):
    """masukan z pada jendela [s-15, s+m+15) untuk satu aturan; zalt = prediksi pengganti selama gangguan"""
    z = zfull.copy()
    p = int(zfull[s - 1])
    j = np.arange(m)
    if rule == "utuh":
        pass
    elif rule in ("nol", "alih", "imput"):
        z[s:s + m] = zalt[s:s + m]
    elif rule == "tahan":
        z[s:s + m] = p
    elif rule == "langsung":
        z[s:s + m] = 1
    elif rule == "tetap":
        z[s:s + m] = np.maximum(p, (j >= q).astype(int))
    elif rule == "usulan":
        r = residual(zfull, s, h)
        z[s:s + m] = np.maximum(p, (j >= r + q).astype(int))
    return z


def residual(z, s, h):
    r = 0
    for i in range(1, h + 1):
        if s - i >= 0 and z[s - i] == 1:
            r = max(r, h - i + 1)
    return r
