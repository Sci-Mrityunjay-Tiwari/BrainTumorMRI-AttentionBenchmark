#!/usr/bin/env python3
"""
reanalysis.py - every re-derived number in the manuscript, from public inputs only.

Inputs
  --dataset  clone of github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet (3,264 JPEGs)
  --models   TrainedModels/ folder of github.com/Sci-Mrityunjay-Tiwari/BrainTumorMRI-AttentionBenchmark
  --out      output folder (results.json, CSV tables, arrays for make_figures.py)

What it does
  1  audits the internal collection for byte-, pixel- and near-identical images
  2  regenerates the rng(42) 70/15/15 split and checks it against the label order stored in the model files
  3  rebuilds the trained Adaptive Attention network from its .mat file and scores all images
  4  stratifies held-out accuracy by overlap with the training partition, with intervals and exact tests
  5  probes the gate (branch bypass), the resizing kernel and Grad-CAM (occlusion test)
  6  stratifies the external results from the published confusion matrices

Requires numpy, scipy, pandas, h5py, onnx, onnxruntime, opencv-python-headless, pillow, statsmodels.
Run time is about 5 min on two CPU cores.
"""
import argparse, hashlib, itertools, json, os, struct, zlib
import cv2, h5py, numpy as np, onnx, onnxruntime as ort, pandas as pd, scipy.io
from onnx import TensorProto as T, helper as H, numpy_helper as NH
from PIL import Image
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

CLS = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]
COUNTS = {0: (648, 139, 139), 1: (656, 141, 140), 2: (350, 75, 75), 3: (631, 135, 135)}
PHASH_T, NCC_T = 5, 0.98          # near-match thresholds (Hamming distance; normalised cross-correlation)


# ------------------------------------------------------------------ small helpers
def cm(y, p):
    C = np.zeros((4, 4), int); np.add.at(C, (y, p), 1); return C

def macro_f1(C):
    C = np.asarray(C, float); tp = np.diag(C); return 100 * np.mean(2 * tp / (C.sum(0) + C.sum(1)))

def metrics(C):
    C = np.asarray(C, float); tp = np.diag(C); p, r = tp / C.sum(0), tp / C.sum(1); f = 2 * p * r / (p + r)
    return dict(acc=100 * tp.sum() / C.sum(), macro_p=100 * p.mean(), macro_r=100 * r.mean(), macro_f1=100 * f.mean())

def prop(k, n):
    lo, hi = proportion_confint(k, n, method="wilson")
    return dict(correct=int(k), n=int(n), acc=round(100 * k / n, 2), lo=round(100 * lo, 1), hi=round(100 * hi, 1))

def fisher(k1, n1, k2, n2):
    return float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])

def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, ps[j] * (len(ps) - i))); adj[j] = run
    return adj

def read_rgb(path):
    im = Image.open(path); return np.asarray(im.convert("RGB") if im.mode != "RGB" else im)


# ------------------------------------------------------------------ 1  audit
def audit(root):
    rows = []
    for sp in ("Training", "Testing"):
        for c in CLS:
            for f in sorted(os.listdir(os.path.join(root, sp, c))):
                path = os.path.join(root, sp, c, f); b = open(path, "rb").read()
                g = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE); h, w = g.shape
                s = cv2.resize(g.astype(np.float64) / 255, (32, 32), interpolation=cv2.INTER_AREA if min(h, w) > 32 else cv2.INTER_CUBIC)
                d = cv2.dct(s)[:8, :8].T.ravel(); bits = d > np.median(d[1:])
                rows.append((sp, c, f, path, h, w, hashlib.sha256(b).hexdigest(),
                             hashlib.sha256(g.tobytes() + str(g.shape).encode()).hexdigest(),
                             sum(1 << i for i, t in enumerate(bits) if t)))
    A = pd.DataFrame(rows, columns="kaggle_folder class file path h w sha256 pixel_sha256 phash".split())
    ph = np.array(A.phash.tolist(), dtype=np.uint64); pop = np.array([bin(i).count("1") for i in range(65536)], np.uint8)
    D = np.zeros((len(A), len(A)), np.uint8)
    for i in range(len(A)):
        x = ph ^ ph[i]
        D[i] = sum(pop[((x >> np.uint64(s)) & np.uint64(65535)).astype(int)] for s in (0, 16, 32, 48))
    np.fill_diagonal(D, 255)
    G = np.stack([cv2.resize(cv2.cvtColor(read_rgb(p), cv2.COLOR_RGB2GRAY), (64, 64), interpolation=cv2.INTER_AREA).ravel().astype(np.float32) for p in A.path])
    G -= G.mean(1, keepdims=True); G /= np.linalg.norm(G, axis=1, keepdims=True); N = G @ G.T; np.fill_diagonal(N, -1)
    return A, D, N


# ------------------------------------------------------------------ 2  split
def matlab_split(A):
    """imageDatastore order (Testing before Training, classes and files in ASCII order), then
    rng(42) and splitEachLabel(...,'randomized') twice. MATLAB's randperm(n) is argsort(rand(1,n))."""
    y = A["class"].map({c: i for i, c in enumerate(CLS)}).to_numpy()
    order = np.concatenate([sorted(A.index[(A.kaggle_folder == sp) & (A["class"] == c)], key=lambda i: A.file[i])
                            for sp in ("Testing", "Training") for c in CLS]).astype(int)
    rs = np.random.RandomState(42); lab = y[order]
    def cut(idx, frac):
        a, b = [], []
        for c in range(4):
            q = idx[lab[idx] == c]; k = int(np.floor(frac * len(q) + .5)); q = q[np.argsort(rs.random_sample(len(q)), kind="stable")]
            a.append(q[:k]); b.append(q[k:])
        return np.sort(np.concatenate(a)), np.sort(np.concatenate(b))
    tr, rem = cut(np.arange(len(order)), .7); va, te = cut(rem, .5)
    return y, order[tr], order[va], order[te]

def stored_predictions(path):
    """Label and prediction codes (uint8, length 489) saved by the training scripts; accepted only if they give the saved C."""
    b = open(path, "rb").read(); C = scipy.io.loadmat(path, variable_names=["C"])["C"]; found, i = [], 128
    pat = struct.pack("<II", 2, 489)
    while i < len(b) - 8:
        t, n = struct.unpack("<II", b[i:i + 8]); e = b[i + 8:i + 8 + n]; e = zlib.decompress(e) if t == 15 else e; i += 8 + n; s = 0
        while (j := e.find(pat, s)) >= 0:
            v = np.frombuffer(e[j + 8:j + 497], np.uint8); s = j + 8
            if len(v) == 489 and v.min() >= 1 and v.max() <= 4: found.append(v.astype(int) - 1)
    for a, c in itertools.permutations(range(len(found)), 2):
        if (cm(found[a], found[c]) == C).all(): return found[a], found[c]
    raise ValueError("no stored predictions reproduce C in " + path)


# ------------------------------------------------------------------ 3  model
def load_net(path):
    f = h5py.File(path, "r"); refs = f["#refs#"]; txt = lambda o: "".join(chr(int(x)) for x in np.ravel(o[()])); L = {}
    for k in refs:
        o = refs[k]
        if isinstance(o, h5py.Group) and "Name" in o and o["Name"].dtype.kind in "ui": L.setdefault(txt(o["Name"]), k)
    val = lambda o: np.ravel(o["Value"][()] if isinstance(o, h5py.Group) else o[()]); P = {}
    for n, k in L.items():
        o = refs[k]
        if "Weights" in o:
            P[n] = dict(w=o["Weights/Value"][()], b=np.ravel(o["Bias/Value"][()]))
            if "PaddingSize" in o: P[n].update(pad=np.ravel(o["PaddingSize"][()]).astype(int), st=np.ravel(o["Stride"][()]).astype(int))
            if "NumGroups" in o: P[n]["g"] = int(np.ravel(o["NumGroups"][()])[0])
        elif "TrainedMean" in o:
            P[n] = dict(mean=val(o["TrainedMean"]), var=val(o["TrainedVariance"]), sc=val(o["Scale"]), of=val(o["Offset"]), eps=float(val(o["Epsilon"])[0]))
    im = refs[L["ImageInput"]]; norm = (np.ravel(im["Normalization/Mean"][()]), np.ravel(im["Normalization/Std"][()]))
    raw = sorted((h5py.h5o.get_info(refs[k].id).addr, k) for k in refs if isinstance(refs[k], h5py.Dataset) and refs[k].dtype == np.float32)
    att = [refs[k][()] for _, k in raw]
    vl = [np.ravel(refs[k][()]) for k in refs if isinstance(refs[k], h5py.Dataset) and refs[k].dtype == np.float64 and refs[k].shape == (1, 37)]
    vloss = [v for v in vl if v.max() < 100]
    return P, norm, att, L, (vloss[0] if vloss else None)

def backbone(P, L):
    N, I, c = [], [], itertools.count()
    nn = lambda x: f"{x}{next(c)}"
    def init(a): n = nn("i"); I.append(NH.from_array(np.ascontiguousarray(np.asarray(a, np.float32)), n)); return n
    def op(t, x, **k): y = nn("t"); N.append(H.make_node(t, x, [y], **k)); return y
    def conv(x, n):
        e = P[n]; w, g = e["w"], e.get("g", 1)
        if g > 1: w = w.reshape(g, -1, w.shape[-2], w.shape[-1])
        t, b, l, r = map(int, e["pad"]); return op("Conv", [x, init(np.swapaxes(w, -1, -2)), init(e["b"])], group=g, pads=[t, l, b, r], strides=list(map(int, e["st"])))
    def bn(x, n): e = P[n]; return op("BatchNormalization", [x, init(e["sc"]), init(e["of"]), init(e["mean"]), init(e["var"])], epsilon=e["eps"])
    sw = lambda x: op("Mul", [x, op("Sigmoid", [x])]); p = "efficientnet-b0|model|"
    x = sw(bn(conv("x", p + "stem|conv2d|Conv2D"), p + "stem|tpu_batch_normalization|FusedBatchNorm"))
    se = sorted((k for k in P if k.startswith("Conv__")), key=lambda k: int(k.split("__")[1]))
    for i in range(16):
        b, x0, j = p + f"blocks_{i}|", x, 1 if i else 0
        nb = lambda q: b + "tpu_batch_normalization" + ("" if q == 0 else f"_{q}") + "|FusedBatchNorm"
        if i: x = sw(bn(conv(x, b + "conv2d|Conv2D"), nb(0)))
        x = sw(bn(conv(x, b + "depthwise_conv2d|depthwise"), nb(j)))
        a = op("Sigmoid", [conv(sw(conv(op("GlobalAveragePool", [x]), se[2 * i])), se[2 * i + 1])])
        x = bn(conv(op("Mul", [x, a]), b + ("conv2d_1" if i else "conv2d") + "|Conv2D"), nb(j + 1))
        if b + "Add" in L: x = op("Add", [x, x0])
    x = sw(bn(conv(x, p + "head|conv2d|Conv2D"), p + "head|tpu_batch_normalization|FusedBatchNorm")); N.append(H.make_node("Identity", [x], ["feat"]))
    g = H.make_graph(N, "b0", [H.make_tensor_value_info("x", T.FLOAT, [None, 3, 224, 224])], [H.make_tensor_value_info("feat", T.FLOAT, [None, 1280, 7, 7])], I)
    m = H.make_model(g, opset_imports=[H.make_opsetid("", 17)]); m.ir_version = 9
    return ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])

def head_params(P, att):
    k = ["Wc1", "bc1", "Wc2", "bc2", "Ws", "bs", "Wg1", "bg1", "Wg2", "bg2"]; h = dict(zip(k, att))
    for q in ("Wc1", "Wc2", "Wg1", "Wg2"): h[q] = h[q].T.astype(float)
    for q in ("bc1", "bc2", "bg1", "bg2"): h[q] = h[q].ravel().astype(float)
    h["Ws"] = np.swapaxes(h["Ws"], -1, -2).astype(float); h["bs"] = float(np.ravel(h["bs"])[0])
    h["F1"], h["f1"] = P["fc_adaptive"]["w"].reshape(256, 1280).astype(float), P["fc_adaptive"]["b"].astype(float)
    h["F2"], h["f2"], h["bn"] = P["fc_adaptive_out"]["w"].T.astype(float), P["fc_adaptive_out"]["b"].astype(float), P["bn_adaptive"]
    return h

def head(F, h, gate=None, cam=False):
    F = F.astype(float); sig = lambda z: 1 / (1 + np.exp(-z)); r = lambda z: np.maximum(z, 0); avg, mx = F.mean((2, 3)), F.max((2, 3))
    mlp = lambda d: r(d @ h["Wc1"].T + h["bc1"]) @ h["Wc2"].T + h["bc2"]; cw = sig(mlp(avg) + mlp(mx))
    Q = np.pad(np.stack([F.mean(1), F.max(1)], 1), ((0, 0), (0, 0), (3, 3), (3, 3)))
    sw = sig(np.stack([[(Q[:, :, i:i + 7, j:j + 7] * h["Ws"][None]).sum((1, 2, 3)) for j in range(7)] for i in range(7)]).transpose(2, 0, 1) + h["bs"])
    gl = r(avg @ h["Wg1"].T + h["bg1"]) @ h["Wg2"].T + h["bg2"]; g = np.exp(gl - gl.max(1, keepdims=True)); g /= g.sum(1, keepdims=True)
    if gate is not None: g = np.tile(np.asarray(gate, float), (len(F), 1))
    e = lambda v: v[:, None, None, None]; Z = e(g[:, 0]) * F + e(g[:, 1]) * F * cw[:, :, None, None] + e(g[:, 2]) * F * sw[:, None]
    bn = h["bn"]; s = bn["sc"] / np.sqrt(bn["var"] + bn["eps"]); a = (Z.mean((2, 3)) @ h["F1"].T + h["f1"] - bn["mean"]) * s + bn["of"]
    lo = r(a) @ h["F2"].T + h["f2"]; p = np.exp(lo - lo.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); o = dict(p=p, g=g, sw=sw, cw=cw)
    if cam:   # GAP-FC-BN-ReLU-FC head: the gradient of the class score with respect to Z is exact and constant over space
        o["cam"] = np.maximum(np.einsum("bk,bkij->bij", ((a > 0) * s * h["F2"][p.argmax(1)]) @ h["F1"] / 49, Z), 0)
    return o

def run_head(F, h, **k):
    o = [head(F[i:i + 64].astype(np.float32), h, **k) for i in range(0, len(F), 64)]; return {q: np.concatenate([v[q] for v in o]) for q in o[0]}

def imresize(a, kind):
    """MATLAB imresize to 224x224 with antialiasing ('bilinear' reproduces augmentedImageDatastore)."""
    a = a.astype(float); W0 = 2 if kind == "bilinear" else 4
    def ker(x):
        x = np.abs(x)
        return np.maximum(0, 1 - x) if kind == "bilinear" else np.where(x <= 1, 1.5 * x**3 - 2.5 * x**2 + 1, np.where(x <= 2, -.5 * x**3 + 2.5 * x**2 - 4 * x + 2, 0))
    for ax in np.argsort([224 / a.shape[0], 224 / a.shape[1]], kind="stable"):
        n = a.shape[ax]; s = 224 / n; kw, sc = (W0 / s, s) if s < 1 else (W0, 1); u = np.arange(1, 225) / s + .5 * (1 - 1 / s)
        q = int(np.ceil(kw) + 2); ind = np.floor(u - kw / 2)[:, None] + np.arange(q); w = sc * ker(sc * (u[:, None] - ind)); w /= w.sum(1, keepdims=True)
        ind = np.mod(ind.astype(int) - 1, 2 * n); ind = np.where(ind >= n, 2 * n - 1 - ind, ind); M = np.zeros((224, n)); np.add.at(M, (np.repeat(np.arange(224), q), ind.ravel()), w.ravel())
        a = np.moveaxis(np.tensordot(M, a, (1, ax)), 0, ax)
    return np.clip(np.floor(a + .5), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(); [ap.add_argument("--" + x, required=True) for x in ("dataset", "models", "out")]; a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); R = {}
    A, D, N = audit(a.dataset); y, tr, va, te = matlab_split(A); n = len(A); px, by = pd.factorize(A.pixel_sha256)[0], pd.factorize(A.sha256)[0]
    g = A.groupby("pixel_sha256").size()
    R["internal_audit"] = dict(images=n, byte_unique=int(A.sha256.nunique()), pixel_unique=int(A.pixel_sha256.nunique()), pixel_groups=int((g > 1).sum()), images_in_groups=int(g[g > 1].sum()),
        unique_by_class=A.groupby("class").pixel_sha256.nunique().to_dict(), total_by_class=A.groupby("class").size().to_dict(),
        kaggle_test_byte_in_train=int(A[A.kaggle_folder == "Testing"].sha256.isin(A[A.kaggle_folder == "Training"].sha256).sum()),
        share_512x512=((A.h == 512) & (A.w == 512)).groupby(A["class"]).mean().round(3).to_dict())

    # expected leakage of any image-level split with the same class counts
    rng = np.random.default_rng(42); sim = []
    for _ in range(10000):
        t = np.zeros(n, bool); q = np.zeros(n, bool)
        for c, (k1, k2, _k) in COUNTS.items(): o = rng.permutation(np.flatnonzero(y == c)); t[o[:k1]] = True; q[o[k1 + k2:]] = True
        sim.append(np.isin(px[q], px[t]).mean())
    R["random_split_simulation"] = dict(mean_pct=100 * float(np.mean(sim)), lo=100 * float(np.percentile(sim, 2.5)), hi=100 * float(np.percentile(sim, 97.5)))

    def strata(q, ref, rule="union"):
        copy = np.isin(px[q], px[ref]); ph = (D[np.ix_(q, ref)] <= PHASH_T).any(1); nc = N[np.ix_(q, ref)].max(1) >= NCC_T
        near = {"union": ph | nc, "phash": ph, "ncc": nc}[rule]; return np.where(copy, "copy", np.where(near, "near", "clean"))
    S = {"test": strata(te, tr), "val": strata(va, tr)}
    R["leakage"] = {k: dict(byte=int(np.isin(by[q], by[tr]).sum()), copy=int((S[k] == "copy").sum()), near=int((S[k] == "near").sum()), clean=int((S[k] == "clean").sum()), n=len(q),
        by_class={CLS[c]: {s: int(((S[k] == s) & (y[q] == c)).sum()) for s in ("copy", "near", "clean")} for c in range(4)}) for k, q in (("test", te), ("val", va))}

    # model
    P, norm, att, L, vloss = load_net(os.path.join(a.models, "efficientnet_adaptive_attention_softmax.mat")); net, hp = backbone(P, L), head_params(P, att)
    feat = lambda X: np.concatenate([net.run(None, {"x": ((X[i:i + 32].astype(np.float32) - norm[0]) / norm[1]).transpose(0, 3, 1, 2).astype(np.float32)})[0].astype(np.float16) for i in range(0, len(X), 32)])
    X = np.stack([imresize(read_rgb(p), "bilinear") for p in A.path]); F = feat(X); O = run_head(F, hp); pred = O["p"].argmax(1)
    pub = [[134, 5, 0, 0], [5, 132, 1, 2], [0, 1, 74, 0], [0, 0, 0, 135]]
    ce = lambda q: float(-np.log(np.clip(O["p"][q, y[q]], 1e-12, 1)).mean())
    R["reproduction"] = dict(test_cm=cm(y[te], pred[te]).tolist(), val_cm=cm(y[va], pred[va]).tolist(), test_cm_equals_published=bool((cm(y[te], pred[te]) == pub).all()),
        train=prop((pred[tr] == y[tr]).sum(), len(tr)), val=prop((pred[va] == y[va]).sum(), len(va)), test=prop((pred[te] == y[te]).sum(), len(te)),
        val_metrics=metrics(cm(y[va], pred[va])), test_metrics=metrics(cm(y[te], pred[te])), fisher_val_vs_test=fisher((pred[va] == y[va]).sum(), len(va), (pred[te] == y[te]).sum(), len(te)),
        val_loss_recomputed=ce(va), val_loss_logged_last=float(vloss[-1]), val_loss_logged_min=float(vloss.min()))

    # held-out accuracy by overlap
    ho = np.concatenate([va, te]); sh = np.concatenate([S["val"], S["test"]]); ok = pred[ho] == y[ho]; R["heldout_adaptive"] = dict(all=prop(ok.sum(), len(ok)), cm_clean=cm(y[ho][sh == "clean"], pred[ho][sh == "clean"]).tolist())
    for s in ("copy", "near", "clean"): R["heldout_adaptive"][s] = prop(ok[sh == s].sum(), (sh == s).sum())
    c_, k_ = R["heldout_adaptive"]["copy"], R["heldout_adaptive"]["clean"]; R["heldout_adaptive"]["fisher_copy_vs_clean"] = fisher(c_["correct"], c_["n"], k_["correct"], k_["n"])
    R["heldout_adaptive"]["clean_macro_f1"] = macro_f1(R["heldout_adaptive"]["cm_clean"]); R["heldout_adaptive"]["sensitivity"] = {}
    for rule in ("phash", "ncc"):
        q = np.concatenate([strata(va, tr, rule), strata(te, tr, rule)]) == "clean"; R["heldout_adaptive"]["sensitivity"][rule] = prop(ok[q].sum(), q.sum())

    # paired comparison on the test partition
    PR = {"Adaptive attention": pred[te]}
    for nm, f in (("Spatial attention", "efficientnet_sp_only_braintumor"), ("Channel attention", "efficientnet_ch_only_braintumor"), ("GoogLeNet", "googlenet_braintumor")):
        lab, q = stored_predictions(os.path.join(a.models, f + ".mat")); assert (lab == y[te]).all(), "stored label order differs from the regenerated split"; PR[nm] = q
    st = S["test"]; R["test_models"], R["paired"] = {}, {}
    for m, q in PR.items():
        o = q == y[te]; R["test_models"][m] = dict(all=prop(o.sum(), 489), macro_f1=macro_f1(cm(y[te], q)), clean_macro_f1=macro_f1(cm(y[te][st == "clean"], q[st == "clean"])), **{s: prop(o[st == s].sum(), (st == s).sum()) for s in ("copy", "near", "clean")})
    for nm, mask in (("all", np.ones(489, bool)), ("clean", st == "clean")):
        rows = []
        for u, v in itertools.combinations(PR, 2):
            o1, o2 = (PR[u] == y[te])[mask], (PR[v] == y[te])[mask]; b, c = int((o1 & ~o2).sum()), int((~o1 & o2).sum())
            rows.append(dict(first=u, second=v, b=b, c=c, diff_pp=round(100 * (o1.mean() - o2.mean()), 2), p=float(stats.binomtest(b, b + c, .5).pvalue)))
        for r_, h_ in zip(rows, holm([r["p"] for r in rows])): r_["p_holm"] = float(h_)
        R["paired"][nm] = rows

    # gate probe (held-out images)
    R["gate"] = dict(mean=O["g"][ho].mean(0).round(3).tolist(), sd=O["g"][ho].std(0).round(3).tolist(), by_class={CLS[c]: O["g"][ho][y[ho] == c].mean(0).round(3).tolist() for c in range(4)}, dominant=(np.bincount(O["g"][ho].argmax(1), minlength=3) / len(ho)).round(3).tolist(),
        kruskal_p_spatial=float(stats.kruskal(*[O["g"][ho][y[ho] == c][:, 2] for c in range(4)])[1]), spatial_map_mean=float(O["sw"][ho].mean()), spatial_map_within_sd=float(O["sw"][ho].std((1, 2)).mean()), bypass={})
    for nm, gt in (("Learned gate", None), ("Identity only", (1, 0, 0)), ("Channel only", (0, 1, 0)), ("Spatial only", (0, 0, 1)), ("Equal weights", (1/3, 1/3, 1/3))):
        q = run_head(F[ho], hp, gate=gt)["p"].argmax(1); o = q == y[ho]; b, c = int((ok & ~o).sum()), int((~ok & o).sum())
        R["gate"]["bypass"][nm] = dict(all=prop(o.sum(), len(o)), clean=prop(o[sh == "clean"].sum(), (sh == "clean").sum()), changed=int((q != pred[ho]).sum()), b=b, c=c, p=1.0 if b + c == 0 else float(stats.binomtest(b, b + c, .5).pvalue))

    # resizing kernel (held-out images)
    R["resize"] = {}
    for nm, fn in (("Bilinear, antialiased (training setting)", None), ("Bicubic, antialiased", lambda z: imresize(z, "bicubic")), ("Bilinear, no antialiasing", lambda z: cv2.resize(z, (224, 224), interpolation=cv2.INTER_LINEAR)), ("Nearest neighbour", lambda z: cv2.resize(z, (224, 224), interpolation=cv2.INTER_NEAREST))):
        q = pred[ho] if fn is None else run_head(feat(np.stack([fn(read_rgb(p)) for p in A.path[ho]])), hp)["p"].argmax(1); o = q == y[ho]; b, c = int((ok & ~o).sum()), int((~ok & o).sum())
        R["resize"][nm] = dict(all=prop(o.sum(), len(o)), clean=prop(o[sh == "clean"].sum(), (sh == "clean").sum()), test=prop(o[490:].sum(), 489), b=b, c=c, p=1.0 if b + c == 0 else float(stats.binomtest(b, b + c, .5).pvalue))

    # Grad-CAM and occlusion (test images)
    C = run_head(F[te], hp, cam=True); cam, pc = C["cam"], C["p"].argmax(1); base = C["p"][np.arange(489), pc]; rng = np.random.default_rng(42)
    bright = X[te].mean(3).reshape(489, 7, 32, 7, 32).mean((2, 4)).reshape(489, 49)
    def occlude(sel):
        Z = X[te].copy()
        for i in range(489):
            mu = Z[i].mean()
            for k in sel[i]: r_, c_ = divmod(int(k), 7); Z[i, r_ * 32:r_ * 32 + 32, c_ * 32:c_ * 32 + 32] = mu
        q = run_head(feat(Z), hp)["p"]; return base - q[np.arange(489), pc], q.argmax(1) != pc
    od = np.argsort(-cam.reshape(489, 49), 1)
    def head_cells(): return np.stack([rng.permutation(np.flatnonzero(b > 10) if (b > 10).sum() >= 10 else 49)[:10] for b in bright])
    top, low = occlude(od[:, :10]), occlude(od[:, -10:]); rnd = [occlude(head_cells()) for _ in range(5)]; dr = np.mean([q[0] for q in rnd], 0); boot = [(top[0] - dr)[rng.integers(0, 489, 489)].mean() for _ in range(10000)]
    R["occlusion"] = dict(cells=10, of=49, top=float(top[0].mean()), random_head=float(dr.mean()), lowest=float(low[0].mean()), flip_top=float(top[1].mean()), flip_random=float(np.mean([q[1].mean() for q in rnd])), flip_lowest=float(low[1].mean()),
        diff=float((top[0] - dr).mean()), diff_lo=float(np.percentile(boot, 2.5)), diff_hi=float(np.percentile(boot, 97.5)), wilcoxon_p=float(stats.wilcoxon(top[0], dr)[1]), by_class={CLS[c]: [float(top[0][y[te] == c].mean()), float(dr[y[te] == c].mean())] for c in range(4)})

    # external collections: strata by subtraction of the published confusion matrices
    full = dict(BRISC=[[247,6,0,1],[10,294,0,2],[4,9,123,4],[0,0,1,299]], BDNeuro=[[304,10,3,11],[9,210,0,2],[7,1,108,2],[1,3,6,212]])
    noex = dict(BRISC=[[182,6,0,1],[4,154,0,2],[4,9,123,4],[0,0,0,233]], BDNeuro=[[234,9,3,11],[7,126,0,1],[7,1,78,2],[1,3,6,150]])
    noph = dict(BRISC=[[182,6,0,1],[4,154,0,2],[4,9,122,4],[0,0,0,233]], BDNeuro=[[209,9,3,1],[6,117,0,0],[5,0,61,1],[1,3,3,128]]); R["external"] = {}
    for d in full:
        f_, e_, q_ = (np.array(v[d]) for v in (full, noex, noph)); s_ = dict(copy=f_ - e_, near=e_ - q_, none=q_); assert min(v.min() for v in s_.values()) >= 0
        t = lambda M: (int(np.trace(M)), int(M.sum())); R["external"][d] = {k: dict(**prop(*t(M)), cm=M.tolist()) for k, M in dict(full=f_, no_exact=e_, **s_).items()}
        for k in ("full", "no_exact", "none"): R["external"][d][k].update(metrics(dict(full=f_, no_exact=e_, none=q_)[k]))
        ps = {f"{u}_vs_{v}": fisher(*t(s_[u]), *t(s_[v])) for u, v in (("copy", "none"), ("copy", "near"), ("near", "none"))}; R["external"][d]["fisher"] = ps; R["external"][d]["fisher_holm"] = dict(zip(ps, holm(list(ps.values())).tolist()))

    # run-level comparison of the four variants with equal settings (Table 6: mean, SD, five runs each)
    m, sd, k, nr = np.array([96.40, 96.07, 96.02, 95.78]), np.array([.79, .88, .50, .82]), 4, 5
    Fv = nr * m.var(ddof=1) / (sd ** 2).mean(); R["run_anova"] = dict(F=round(float(Fv), 2), df=[k - 1, k * (nr - 1)], p=round(float(stats.f.sf(Fv, k - 1, k * (nr - 1))), 3))

    part = np.empty(n, object); part[tr], part[va], part[te] = "train", "val", "test"; ov = np.full(n, "", object); ov[va], ov[te] = S["val"], S["test"]
    # duplicate groups for grouped splitting: pixel-identical or cross-correlation >= 0.98, joined transitively
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    E = (N >= NCC_T) | (px[:, None] == px[None, :]); u, v = np.nonzero(E); ng, grp = connected_components(coo_matrix((np.ones(len(u)), (u, v)), shape=(n, n)), directed=False)
    R["duplicate_groups"] = dict(groups=int(ng), largest=int(np.bincount(grp).max()), mixed_class=int(sum(len(set(y[grp == g_])) > 1 for g_ in np.flatnonzero(np.bincount(grp) > 1))))
    M = A.drop(columns=["path"]).assign(duplicate_group=grp, partition=part, overlap_with_train=ov, adaptive_prediction=[CLS[i] for i in pred]); M.to_csv(os.path.join(a.out, "split_manifest.csv"), index=False)
    pd.DataFrame({"file": A.kaggle_folder[te] + "/" + A["class"][te] + "/" + A.file[te], "true": [CLS[i] for i in y[te]], "overlap_with_train": st, **{k: [CLS[i] for i in v] for k, v in PR.items()}}).to_csv(os.path.join(a.out, "test_predictions.csv"), index=False)
    np.savez_compressed(os.path.join(a.out, "arrays.npz"), y=y, tr=tr, va=va, te=te, pred=pred, gates=O["g"], cam=cam, strata_te=st.astype("U5"), strata_ho=sh.astype("U5"), occ_top=top[0], occ_rnd=dr, occ_low=low[0], X_te=X[te][..., 0])
    json.dump(R, open(os.path.join(a.out, "results.json"), "w"), indent=1); print("test confusion matrix equals the published one:", R["reproduction"]["test_cm_equals_published"]); print("done")


if __name__ == "__main__":
    main()
