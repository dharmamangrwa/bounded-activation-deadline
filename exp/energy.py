"""Table VIII: normalized energy per watt (Wh/W) during a 30-sample fault, weighted by the actual sampling intervals (GB, h = 5)."""
import json, pickle, sys
import numpy as np
from common import valid_starts, offdelay, rule_inputs
P = pickle.load(open("preds.pkl", "rb"))
M = 30; out = {}
for h in ([int(x) for x in sys.argv[1:]] or [5]):
    for room in "AB":
        g = P[(room, "GB")]
        t = (g["t"] - g["t"].iloc[0]).dt.total_seconds().values
        dt = np.diff(t, append=t[-1]); y = np.asarray(g["y"]).astype(int); zf = np.asarray(g["full"]).astype(int)
        S = valid_starts(g["t"], M)
        for q in (0, 5, 30):
            H = []; H0 = []; D = 0
            for s in S:
                z = rule_inputs(zf, s, M, h, "usulan", q)
                u = offdelay(z[s - h:s + M], h)[h:]; w = dt[s:s + M]; yy = y[s:s + M]
                H.append((u * w).sum() / 3600); H0.append((u * (1 - yy) * w).sum() / 3600)
                D = max(D, int(((yy == 1) & (u == 0)).sum()))
            out[f"{room}|{q}|h{h}"] = dict(total=float(np.mean(H)), vacant=float(np.mean(H0)), maxD=D)
            print(h, room, q, f"{np.mean(H):.3f} {np.mean(H0):.3f} {D}", flush=True)
json.dump(out, open("energy.json", "w"), indent=1)
