"""Exhaustive check of Proposition 1: every pre-fault input history, independent of any room data.

u_t = max(z_t..z_{t-h}); during the fault z_{s+j} = max(p, 1[j >= r+q]).
D_G is nondecreasing in the presence sequence, so continuous presence gives the maximum over all presence sequences.
"""
import itertools, json
out = {"cases": 0, "histories": 0, "bound_attained": 0, "violations": 0, "later_activation_violates": 0, "later_cases": 0}
def loss(hist, h, m, start, p):
    # hist[0] = z_{s-1}, hist[1] = z_{s-2}, ...
    z = list(reversed(hist)) + [max(p, int(j >= start)) for j in range(m)]
    o = len(hist)
    return sum(1 for j in range(m) if not any(z[max(0, o + j - h):o + j + 1]))
for h in (0, 5, 15):
    for hist in itertools.product((0, 1), repeat=max(h, 1)):
        out["histories"] += 1
        p = hist[0]
        r = max([0] + [h - i + 1 for i in range(1, h + 1) if hist[i - 1]])
        for m in (30, 60):
            for q in (0, 2, 5, 10, 15):
                D = loss(hist, h, m, r + q, p)
                bound = 0 if p else min(q, max(0, m - r))
                out["cases"] += 1
                out["violations"] += D > bound
                out["bound_attained"] += D == bound
                if not p and r + q < m:
                    out["later_cases"] += 1
                    out["later_activation_violates"] += loss(hist, h, m, r + q + 1, p) > q
json.dump(out, open("exhaustive.json", "w"), indent=1); print(out)
