"""Table VII, actuator rows: time without delivered service when the on command needs Ta seconds to take effect (GB, m = 30, h = 0).
The command is issued at the first check with elapsed time >= L + tau; service starts Ta seconds later (Proposition 3)."""
import json, pickle
import numpy as np
from common import valid_starts
M = 30
P = pickle.load(open("preds.pkl", "rb"))

def worst(room, thr, Ta):
    g = P[(room, "GB")]
    t = (g["t"] - g["t"].iloc[0]).dt.total_seconds().values
    y, z = np.asarray(g["y"]).astype(int), np.asarray(g["full"]).astype(int)
    end = np.append(t[1:], t[-1]); w = 0.0
    for s in valid_starts(g["t"], M):
        if z[s - 1]: continue
        a, b = t[s:s + M] - t[s], end[s:s + M] - t[s]
        k = np.flatnonzero(a >= thr)
        on = a[k[0]] + Ta if len(k) else np.inf
        w = max(w, float((np.clip(np.minimum(b, on) - a, 0, None) * (y[s:s + M] == 1)).sum()))
    return w

out = {}
for L, Ta, tau in ((0, 0, 239), (30, 0, 209), (0, 1, 239), (0, 1, 238), (0, 95, 239), (0, 95, 144), (30, 95, 114)):
    out[f"{L}|{Ta}|{tau}"] = {r: round(worst(r, L + tau, Ta)) for r in "AB"}
    print(L, Ta, tau, out[f"{L}|{Ta}|{tau}"], flush=True)
json.dump(out, open("actuator.json", "w"), indent=1)
