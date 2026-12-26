#!/usr/bin/env python3
"""
make_figures.py - Figures 3 to 10, S1 to S3 and the graphical abstract, drawn from the output of reanalysis.py.
Usage: python make_figures.py --results OUT_FOLDER_OF_REANALYSIS --figures FIGURE_FOLDER [--svg SVG_FOLDER]
Figures 1 and 2 are block diagrams (LaTeX/TikZ sources in figures/src).
"""
import argparse, csv, json, os
import cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

COL = dict(copy="#B4530A", near="#C99A2E", clean="#1F5A8C"); MRK = dict(copy="s", near="D", clean="o")
LAB = dict(copy="Copy", near="Near match", clean="Clean"); GREY = "#6B6B6B"
CLS = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]; NAME = ["Glioma", "Meningioma", "No tumour", "Pituitary"]
BR = dict(identity="#6B6B6B", channel="#1F5A8C", spatial="#1B6E53")


def style():
    have = {f.name for f in font_manager.fontManager.ttflist}; fam = next(f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in have)
    plt.rcParams.update({"font.family": fam, "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7, "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False, "savefig.dpi": 600, "mathtext.fontset": "dejavusans"})


def dot(ax, x, y, d, k, **kw):
    ax.errorbar(d["acc"], y, xerr=[[max(0, d["acc"] - d["lo"])], [max(0, d["hi"] - d["acc"])]], fmt=MRK[k], color=COL[k], ms=5, lw=1.1, capsize=2.2, mec="white", mew=.5, **kw)


def fig3(R):
    L = R["leakage"]; f, ax = plt.subplots(figsize=(3.54, 2.05), layout="constrained")
    for i, c in enumerate(CLS):
        v = {s: L["test"]["by_class"][c][s] + L["val"]["by_class"][c][s] for s in LAB}; n = sum(v.values()); x = 0
        for s in LAB:
            w = 100 * v[s] / n; ax.barh(i, w, left=x, color=COL[s], height=.62, edgecolor="white", linewidth=.8, hatch={"near": "////"}.get(s), label=LAB[s] if i == 0 else None)
            if w > 9: ax.text(x + w / 2, i, str(v[s]), ha="center", va="center", fontsize=7.5, color="white" if s != "near" else "black", bbox=dict(fc=COL["near"], ec="none", pad=.8) if s == "near" else None)
            x += w
        ax.text(101.5, i, f"n = {n}", va="center", fontsize=7.5)
    ax.set_yticks(range(4), NAME); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("Share of held-out images (%)"); f.legend(loc="outside upper center", ncols=3, handlelength=1.1, columnspacing=1.4); return f


def fig4(R):
    M = R["test_models"]; names = list(M); f, ax = plt.subplots(figsize=(3.54, 2.75), layout="constrained")
    for i, m in enumerate(names):
        for j, s in enumerate(LAB): dot(ax, None, i + (j - 1) * .24, M[m][s], s, label=LAB[s] if i == 0 else None)
        if i: ax.axhline(i - .5, color="#DDDDDD", lw=.6, zorder=0)
    ax.set_yticks(range(len(names)), names); ax.invert_yaxis(); ax.set_xlim(86, 100.6); ax.set_xticks(range(86, 101, 2)); ax.set_xlabel("Test accuracy (%), 95% interval"); ax.grid(axis="x", color="#EEEEEE", lw=.6); ax.set_axisbelow(True)
    f.legend(loc="outside upper center", ncols=3, handlelength=1.1, columnspacing=1.4); return f


def fig5(R):
    H, E = R["heldout_adaptive"], R["external"]
    rows = [("Internal\nheld-out", {s: H[s] for s in LAB}), ("BRISC", dict(copy=E["BRISC"]["copy"], clean=E["BRISC"]["none"])), ("BDNeuro-MRI", dict(copy=E["BDNeuro"]["copy"], near=E["BDNeuro"]["near"], clean=E["BDNeuro"]["none"]))]
    f, ax = plt.subplots(figsize=(3.54, 2.6), layout="constrained")
    for i, (_, d) in enumerate(rows):
        for j, s in enumerate(LAB):
            if s in d: dot(ax, None, i + (j - 1) * .26, d[s], s, label=LAB[s] if i == 0 else None); ax.text(101.6, i + (j - 1) * .26, f"{d[s]['correct']}/{d[s]['n']}", va="center", fontsize=7.5)
        if i: ax.axhline(i - .5, color="#DDDDDD", lw=.6, zorder=0)
    ax.set_yticks(range(3), [r[0] for r in rows]); ax.invert_yaxis(); ax.set_xlim(68, 100.8); ax.set_xticks(range(70, 101, 5)); ax.set_xlabel("Accuracy (%), 95% interval"); ax.grid(axis="x", color="#EEEEEE", lw=.6); ax.set_axisbelow(True)
    f.legend(loc="outside upper center", ncols=3, handlelength=1.1, columnspacing=1.4); return f


def matrices(cells, size):
    """Confusion matrices: counts in the cells, colour = share of the true class. cells: rows of (title, 4 x 4 counts)."""
    short = ["Glioma", "Mening.", "No tum.", "Pituitary"]; f, ax = plt.subplots(len(cells), len(cells[0]), figsize=size, layout="constrained", squeeze=False)
    for r, row in enumerate(cells):
        for c, (ttl, C) in enumerate(row):
            C = np.asarray(C); s = 100 * C / C.sum(1, keepdims=True); a = ax[r, c]; im = a.imshow(s, cmap="Blues", vmin=0, vmax=100)
            for i in range(4):
                for j in range(4): a.text(j, i, str(C[i, j]), ha="center", va="center", fontsize=8, color="white" if s[i, j] > 55 else "#1F2933")
            a.set_xticks(range(4), short, fontsize=7); a.set_yticks(range(4), short if c == 0 else [""] * 4, fontsize=7); a.tick_params(length=0); [q.set_visible(False) for q in a.spines.values()]
            a.set_title(f"{ttl}\nn = {C.sum():,}, accuracy {100 * np.trace(C) / C.sum():.1f}%", fontsize=8)
            if c == 0: a.set_ylabel("True class")
            if r == len(cells) - 1: a.set_xlabel("Predicted class")
    cb = f.colorbar(im, ax=ax, shrink=.75, aspect=28, pad=.015); cb.set_label("Share of the true class (%)"); cb.outline.set_visible(False); return f


def count(y, p):
    C = np.zeros((4, 4), int); np.add.at(C, (y, p), 1); return C


def fig6(R, Z):
    y, p, k = Z["y"][Z["te"]], Z["pred"][Z["te"]], Z["strata_te"] == "clean"; E = R["external"]
    return matrices([[("Internal test, all images", count(y, p)), ("BRISC, all images", E["BRISC"]["full"]["cm"]), ("BDNeuro-MRI, all images", E["BDNeuro"]["full"]["cm"])],
                     [("Internal test, clean images", count(y[k], p[k])), ("BRISC, no match", E["BRISC"]["none"]["cm"]), ("BDNeuro-MRI, no match", E["BDNeuro"]["none"]["cm"])]], (7.2, 4.95))


def fig7(R, Z):
    ho = np.concatenate([Z["va"], Z["te"]]); g, y = Z["gates"][ho], Z["y"][ho]; f, ax = plt.subplots(figsize=(3.54, 2.5), layout="constrained")
    for b, (nm, c) in enumerate(BR.items()):
        for k in range(4):
            v = g[y == k, b]; x = k + (b - 1) * .26; q = np.percentile(v, [5, 25, 50, 75, 95])
            ax.plot([x, x], q[[0, 4]], color=c, lw=.9); ax.add_patch(plt.Rectangle((x - .095, q[1]), .19, q[3] - q[1], fc=c, ec=c, alpha=.85 if nm != "spatial" else 1, hatch={"channel": "////"}.get(nm), lw=.6, label={"identity": "Identity", "channel": "Channel", "spatial": "Spatial"}[nm] if k == 0 else None)); ax.plot([x - .095, x + .095], [q[2]] * 2, color="white", lw=1.6)
    ax.set_xticks(range(4), NAME); ax.set_xlim(-.5, 3.5); ax.set_ylim(0, 1); ax.set_ylabel("Gate weight"); f.legend(loc="outside upper center", ncols=3, handlelength=1.1, columnspacing=1.4); return f


def fig8(R):
    f, ax = plt.subplots(figsize=(3.54, 2.75), layout="constrained"); y = 0; tick, lab = [], []
    for ttl, D, short in (("Gate setting", R["gate"]["bypass"], {}), ("Resizing kernel", R["resize"], {"Bilinear, antialiased (training setting)": "Bilinear + antialias*", "Bicubic, antialiased": "Bicubic + antialias", "Bilinear, no antialiasing": "Bilinear, none", "Nearest neighbour": "Nearest neighbour", "Learned gate": "Learned gate*"})):
        ax.text(82.2, y - .15, ttl, fontsize=8, fontweight="bold", va="center"); y += .85
        for k, d in D.items():
            v = d["clean"]; ax.errorbar(v["acc"], y, xerr=[[v["acc"] - v["lo"]], [v["hi"] - v["acc"]]], fmt="o" if ttl[0] == "G" else "s", color=COL["clean"] if ttl[0] == "G" else "#6A3D8F", ms=4.6, lw=1.1, capsize=2.2, mec="white", mew=.5); tick.append(y); lab.append(short.get(k, k + ("*" if k == "Learned gate" else ""))); y += .8
        y += .45
    ax.axvline(R["heldout_adaptive"]["clean"]["acc"], color=GREY, lw=.7, ls=(0, (4, 3)), zorder=0); ax.set_yticks(tick, lab); ax.set_ylim(y - .3, -.7); ax.set_xlim(80.8, 97); ax.set_xticks(range(82, 97, 2)); ax.set_xlabel("Clean held-out accuracy (%), 95% interval"); return f


PICK = [("Glioma", (10, 88, 72)), ("Meningioma", (191, 216, 221)), ("Pituitary", (380, 404, 391)), ("No tumour", (352, 340, 344))]

def fig9(Z):
    f, ax = plt.subplots(4, 6, figsize=(7.2, 5.02), gridspec_kw=dict(wspace=.03, hspace=.03, left=.035, right=.915, top=.93, bottom=.005)); im = None
    for r, (nm, idx) in enumerate(PICK):
        for c, i in enumerate(idx):
            g = Z["X_te"][i]; m = cv2.resize(Z["cam"][i] / Z["cam"][i].max(), (224, 224), interpolation=cv2.INTER_LINEAR); a, b = ax[r, 2 * c], ax[r, 2 * c + 1]
            a.imshow(g, cmap="gray", vmin=0, vmax=255); b.imshow(g, cmap="gray", vmin=0, vmax=255); im = b.imshow(m, cmap="inferno", vmin=0, vmax=1, alpha=.5)
            for q in (a, b): q.set_xticks([]); q.set_yticks([]); [s.set_visible(False) for s in q.spines.values()]
        ax[r, 0].set_ylabel(nm, fontsize=8.5)
    for c, t in enumerate(("Axial", "Coronal", "Sagittal")):
        p, q = ax[0, 2 * c].get_position(), ax[0, 2 * c + 1].get_position(); f.text((p.x0 + q.x1) / 2, .975, t, ha="center", va="center", fontsize=8.5, fontweight="bold")
        f.text((p.x0 + p.x1) / 2, .945, "slice", ha="center", va="center", fontsize=7.5); f.text((q.x0 + q.x1) / 2, .945, "evidence", ha="center", va="center", fontsize=7.5)
    cb = f.colorbar(im, cax=f.add_axes([.93, .25, .012, .45])); cb.set_label("Relative Grad-CAM value", fontsize=7.5); cb.ax.tick_params(labelsize=7); cb.solids.set_alpha(1); return f


def fig10(R, Z):
    rng = np.random.default_rng(42); y = Z["y"][Z["te"]]; f, ax = plt.subplots(figsize=(3.54, 2.4), layout="constrained"); order = [0, 1, 3, 2]
    for j, (k, c, m, l) in enumerate((("occ_top", COL["copy"], "s", "Highest-evidence cells"), ("occ_rnd", GREY, "D", "Random head cells"), ("occ_low", COL["clean"], "o", "Lowest-evidence cells"))):
        for i, cl in enumerate([None] + order):
            v = Z[k] if cl is None else Z[k][y == cl]; b = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(4000)]); lo, hi = np.percentile(b, [2.5, 97.5]); mu = v.mean()
            ax.errorbar(i + (j - 1) * .22, mu, yerr=[[mu - lo], [hi - mu]], fmt=m, color=c, ms=4.6, lw=1.1, capsize=2, mec="white", mew=.5, label=l if i == 0 else None)
    ax.axvline(.5, color="#DDDDDD", lw=.7); ax.set_xticks(range(5), ["All"] + [NAME[i] for i in order]); ax.set_ylim(-.02, .66); ax.set_ylabel("Fall in class probability"); ax.grid(axis="y", color="#EEEEEE", lw=.6); ax.set_axisbelow(True)
    f.legend(loc="outside upper center", ncols=2, handlelength=1.1, columnspacing=1.2); return f


BENCH = [("Adaptive Attention", 96.56, .42), ("Spatial attention", 96.40, .79), ("Channel attention", 96.07, .88), ("EfficientNet-B0", 96.02, .50), ("CBAM", 95.78, .82), ("ResNet50", 90.89, .85), ("GoogLeNet", 89.64, 2.34), ("VGG16", 71.78, 1.39)]   # Table 6

def figS1():
    f, ax = plt.subplots(figsize=(5.2, 2.6), layout="constrained")
    for i, (n, m, s) in enumerate(BENCH): ax.errorbar(m, i, xerr=s, fmt="o", color=COL["clean"], ms=5, lw=1.1, capsize=2.2, mec="white", mew=.5); ax.text(100.4, i, f"{m:.2f} \u00b1 {s:.2f}", va="center", fontsize=7.5)
    ax.set_yticks(range(len(BENCH)), [b[0] for b in BENCH]); ax.invert_yaxis(); ax.set_xlim(68, 100); ax.set_xlabel("Test accuracy (%), mean and standard deviation of five runs"); ax.grid(axis="x", color="#EEEEEE", lw=.6); ax.set_axisbelow(True); return f


def figS2(folder):
    T = list(csv.DictReader(open(os.path.join(folder, "test_predictions.csv")))); code = lambda k: np.array([CLS.index(t[k]) for t in T])
    return matrices([[(m, count(code("true"), code(m))) for m in ("Spatial attention", "Channel attention", "GoogLeNet")]], (7.2, 2.75))


def figS3(Z):
    y, p = Z["y"][Z["te"]], Z["pred"][Z["te"]]; rows = []
    for k in (0, 1, 3, 2):
        i = np.flatnonzero((y == k) & (p == k) & (Z["strata_te"] == "clean"))[:24]; t = []
        for j in i:
            g = cv2.cvtColor(Z["X_te"][j], cv2.COLOR_GRAY2RGB); m = cv2.resize(Z["cam"][j] / Z["cam"][j].max(), (224, 224), interpolation=cv2.INTER_LINEAR); h = (plt.get_cmap("inferno")(m)[..., :3] * 255).astype(np.uint8); t.append(np.vstack([g, cv2.addWeighted(g, .5, h, .5, 0)]))
        rows += [np.hstack(t[:12]), np.hstack(t[12:])]
    A = np.vstack(rows); f = plt.figure(figsize=(7.2, 7.2 * .955 * A.shape[0] / A.shape[1])); ax = f.add_axes([.045, 0, .955, 1]); ax.imshow(A, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([(q + .5) * A.shape[0] / 4 for q in range(4)], [NAME[k] for k in (0, 1, 3, 2)], rotation=90, va="center", fontsize=8); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]; return f


def graphical_abstract(R):
    W, H, INK, GRN = 130, 60, "#1F2933", "#1B6E53"; L, E, h = R["leakage"]["test"], R["external"], R["heldout_adaptive"]; f = plt.figure(figsize=(W / 25.4, H / 25.4)); bg = f.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, H); bg.axis("off")
    def box(x, y, w, hh, t, c): bg.add_patch(FancyBboxPatch((x, y), w, hh, boxstyle="round,pad=0,rounding_size=1", fc=matplotlib.colors.to_rgba(c, .08), ec=c, lw=.7)); bg.text(x + w / 2, y + hh / 2, t, ha="center", va="center", fontsize=7, color=INK, linespacing=1.15)
    def arr(x0, y0, x1, y1): bg.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, lw=.7, color=INK, shrinkA=0, shrinkB=0))
    for x, t in ((2, "1  Collections share images"), (47, "2  Adaptive Attention"), (88, "3  Accuracy by overlap")): bg.text(x, 56.6, t, fontsize=8.5, fontweight="bold", color=INK, va="center")
    bg.text(2, 50, "Test images that are exact copies\nof internal training images (top) or\nof any internal image (below)", fontsize=7, color=INK, va="center", linespacing=1.15)
    for i, (n, v) in enumerate((("Internal test", 100 * L["copy"] / L["n"]), ("BRISC", 100 * E["BRISC"]["copy"]["n"] / 1000), ("BDNeuro-MRI", 100 * E["BDNeuro"]["copy"]["n"] / 889))):
        y = 36.5 - i * 10.5; bg.text(2, y + 4.6, n, fontsize=7, va="center", color=INK); bg.add_patch(plt.Rectangle((2, y - 1), 36, 3.6, fc="#E6EAEE", ec="none")); bg.add_patch(plt.Rectangle((2, y - 1), 36 * v / 100, 3.6, fc=COL["copy"], ec="none")); bg.text(3 + 36 * v / 100, y + .7, f"{v:.1f}%", fontsize=7, va="center", color=INK, fontweight="bold")
    box(47.6, 46.6, 34, 5.4, "EfficientNet-B0 features", GREY)
    for x, n, v in zip((47.6, 59.2, 70.8), ("Identity", "Channel", "Spatial"), R["gate"]["mean"]): box(x, 33, 10.8, 8.4, f"{n}\n{v:.2f}", GRN); arr(64.6, 46.6, x + 5.4, 41.4); arr(x + 5.4, 33, x + 5.4, 28.4)
    box(47.6, 20.6, 34, 7.8, "Gate-weighted sum per image\n(mean weights shown)", GRN); arr(64.6, 20.6, 64.6, 16.4); box(47.6, 9, 34, 7.4, "Glioma, meningioma,\npituitary, no tumour", GREY); ax = f.add_axes([101 / W, 19 / H, 26.5 / W, 33.5 / H])
    for i, d in enumerate((h, dict(copy=E["BRISC"]["copy"], clean=E["BRISC"]["none"]), dict(copy=E["BDNeuro"]["copy"], near=E["BDNeuro"]["near"], clean=E["BDNeuro"]["none"]))):
        for j, k in enumerate(LAB):
            if k in d: v = d[k]; ax.errorbar(v["acc"], 2 - i + .24 * (1 - j), xerr=[[v["acc"] - v["lo"]], [v["hi"] - v["acc"]]], fmt=MRK[k], ms=4, color=COL[k], lw=.9, zorder=3)
    ax.set_yticks([2, 1, 0], ["Internal\nheld-out", "BRISC", "BDNeuro-\nMRI"], fontsize=7); ax.set_ylim(-.5, 2.5); ax.set_xlim(68, 101.6); ax.set_xticks([70, 80, 90, 100], ["70", "80", "90", "100"], fontsize=7); ax.set_xlabel("Accuracy (%), 95% interval", labelpad=2, fontsize=7, x=.44); ax.grid(axis="x", lw=.4, color="#DDDDDD"); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
    for x, k in zip((88.5, 99, 117.5), LAB): bg.plot([x], [9.2], MRK[k], ms=4, color=COL[k]); bg.text(x + 1.8, 9.2, LAB[k], fontsize=7, va="center", color=INK)
    bg.text(W / 2, 3, "Copies score 97 to 100%, but images without a match score 94 to 96% in all three collections", ha="center", va="center", fontsize=7.5, fontweight="bold", color=INK); return f


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); ap.add_argument("--figures", required=True); ap.add_argument("--svg", help="optional folder for SVG copies with editable text"); a = ap.parse_args(); os.makedirs(a.figures, exist_ok=True); style()
    if a.svg: os.makedirs(a.svg, exist_ok=True); plt.rcParams["svg.fonttype"] = "none"
    R = json.load(open(os.path.join(a.results, "results.json"))); Z = dict(np.load(os.path.join(a.results, "arrays.npz"))); out = {}
    for nm, f, ext in (("Figure_3", fig3(R), "pdf"), ("Figure_4", fig4(R), "pdf"), ("Figure_5", fig5(R), "pdf"), ("Figure_6", fig6(R, Z), "pdf"), ("Figure_7", fig7(R, Z), "pdf"), ("Figure_8", fig8(R), "pdf"), ("Figure_9", fig9(Z), "png"), ("Figure_10", fig10(R, Z), "pdf"),
                       ("Figure_S1", figS1(), "pdf"), ("Figure_S2", figS2(a.results), "pdf"), ("Figure_S3", figS3(Z), "png"), ("Graphical_Abstract", graphical_abstract(R), "pdf")):
        p = os.path.join(a.figures, f"{nm}.{ext}"); f.savefig(p, dpi=400); out[nm] = (f, p)
        if a.svg:
            q = os.path.join(a.svg, f"{nm}.svg"); f.savefig(q, dpi=300); t = open(q, encoding="utf-8").read(); open(q, "w", encoding="utf-8").write(t.replace("'Liberation Sans'", "Arial, 'Liberation Sans', sans-serif"))
    return out


if __name__ == "__main__":
    main()
