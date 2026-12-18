"""Table II: 95% percentile intervals of F1(full) - F1(no illuminance), paired circular block bootstrap (Kunsch)."""
import json, pickle
import numpy as np
P = pickle.load(open("preds.pkl", "rb"))
N_REP, SEED = 5000, 9

def f1(y, p):
    tp = (y & p).sum(1); fp = (~y & p).sum(1); fn = (y & ~p).sum(1)
    d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), np.nan)

out = {}
for room in "AB":
    for model in ("LR", "GB", "ET", "MLP"):
        g = P[(room, model)]
        y, a, b = (np.asarray(g[k]).astype(bool) for k in ("y", "full", "nolux"))
        n = len(y)
        for L in (30, 120):
            rng = np.random.default_rng(SEED)
            starts = rng.integers(0, n, size=(N_REP, -(-n // L)))
            diff = []; empty = 0
            for c in range(0, N_REP, 250):
                idx = ((starts[c:c + 250, :, None] + np.arange(L)) % n).reshape(len(starts[c:c + 250]), -1)[:, :n]
                yy = y[idx]; ok = yy.any(1); empty += int((~ok).sum())
                diff.append((f1(yy, a[idx]) - f1(yy, b[idx]))[ok])
            lo, hi = np.percentile(np.concatenate(diff), [2.5, 97.5])
            out[f"{room}|{model}|{L}"] = dict(f1_full=float(f1(y[None], a[None])[0]), f1_nolux=float(f1(y[None], b[None])[0]),
                                              lo=float(lo), hi=float(hi), excluded=empty)
            print(room, model, L, f"{lo:.3f} {hi:.3f} excluded {empty}", flush=True)
json.dump(out, open("bootstrap.json", "w"), indent=1)
