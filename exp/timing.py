"""Tabel VII dan Gbr. 2: maksimum waktu terisi tanpa perintah aktif dengan tenggat berbasis waktu (GB, m=30, h=0).
Nilai terakhir ditahan; perintah aktif dipaksa pada pemeriksaan pertama ketika waktu sejak awal gangguan >= L + tau.
Setiap sampel diberi bobot selang aktual sampai sampel berikutnya."""
import numpy as np, pickle, json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import valid_starts

M = 30
P = pickle.load(open("preds.pkl", "rb"))


def max_unserved(room, thr):
    g = P[(room, "GB")]
    t = (g["t"] - g["t"].iloc[0]).dt.total_seconds().values
    y, z = g["y"].astype(int), g["full"].astype(int)
    dt = np.diff(t, append=t[-1])
    worst = 0.0
    for s in valid_starts(g["t"], M):
        p = z[s - 1]
        el = t[s:s + M] - t[s]
        u = np.where(el >= thr, 1, p)
        worst = max(worst, float((dt[s:s + M] * ((y[s:s + M] == 1) & (u == 0))).sum()))
    return worst


if __name__ == "__main__":
    tab = {f"{L}|{tau}": {r: round(max_unserved(r, L + tau)) for r in "AB"}
           for L, tau in ((0, 300), (0, 239), (30, 239), (30, 209), (60, 239), (60, 179))}
    print(tab)
    thr = list(range(175, 361, 5))
    curve = {r: [max_unserved(r, x) for x in thr] for r in "AB"}
    json.dump({"table": tab, "thr": thr, "curve": curve}, open("timing.json", "w"), indent=1)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8})
    for lang, (xl, yl, la, lb) in {"id": ("Ambang aktivasi (detik)", "Maks. terlewat (detik)", "Ruang A", "Ruang B"),
                                    "en": ("Activation threshold (s)", "Max. unserved time (s)", "Room A", "Room B")}.items():
        fig, ax = plt.subplots(figsize=(3.4, 2.3), dpi=300)
        ax.step(thr, curve["A"], where="post", marker="o", ms=2.5, lw=1.2, color="#1f5f8b", label=la)
        ax.step(thr, curve["B"], where="post", marker="s", ms=2.5, lw=1.2, color="#c0522b", label=lb)
        ax.axhline(300, ls=":", color="k", lw=1)
        ax.set_xlabel(xl, fontsize=8); ax.set_ylabel(yl, fontsize=8)
        ax.tick_params(labelsize=7); ax.grid(alpha=0.3, lw=0.5); ax.legend(fontsize=7, frameon=False)
        fig.tight_layout(); fig.savefig(f"../fig/fig2_{lang}.png"); plt.close(fig)
