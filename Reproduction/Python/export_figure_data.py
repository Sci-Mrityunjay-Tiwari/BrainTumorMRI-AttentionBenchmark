#!/usr/bin/env python3
"""
export_figure_data.py - writes figure_data.mat, the input of make_all_figures.m, from the output of reanalysis.py.
Usage: python export_figure_data.py --results OUT_FOLDER_OF_REANALYSIS --mat figure_data.mat
"""
import argparse, csv, json, os
import numpy as np
from scipy.io import savemat

CLS = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]; ST = {"copy": 1, "near": 2, "clean": 3}
PICK = [(10, 88, 72), (191, 216, 221), (380, 404, 391), (352, 340, 344)]          # Figure 9: glioma, meningioma, pituitary, no tumour


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); ap.add_argument("--mat", required=True); a = ap.parse_args()
    R = json.load(open(os.path.join(a.results, "results.json"))); Z = dict(np.load(os.path.join(a.results, "arrays.npz"))); E = R["external"]
    T = list(csv.DictReader(open(os.path.join(a.results, "test_predictions.csv")))); names = ["Adaptive attention", "Spatial attention", "Channel attention", "GoogLeNet"]
    ho = np.concatenate([Z["va"], Z["te"]]); y, p, s = Z["y"][Z["te"]], Z["pred"][Z["te"]], Z["strata_te"]; col = lambda v: np.asarray(v, float).reshape(-1, 1)
    idx = np.array(PICK).ravel(); many = np.concatenate([np.flatnonzero((y == k) & (p == k) & (s == "clean"))[:24] for k in (0, 1, 3, 2)])
    pic = lambda i: (np.moveaxis(Z["X_te"][i], 0, -1), np.moveaxis(Z["cam"][i].astype(np.float32), 0, -1))
    cnt = lambda D: np.array([[d["clean"]["correct"], d["clean"]["n"]] for d in D.values()], float); cms = lambda k: np.stack([np.array(E[d][k]["cm"], float) for d in ("BRISC", "BDNeuro")], -1)
    savemat(a.mat, dict(
        # held-out images (validation 490, then test 489); classes 1 glioma, 2 meningioma, 3 no tumour, 4 pituitary; strata 1 copy, 2 near match, 3 clean
        manifestRow=col(ho + 1), isTest=col(np.r_[np.zeros(len(Z["va"])), np.ones(len(Z["te"]))]), trueClass=col(Z["y"][ho] + 1), stratum=col([ST[k] for k in Z["strata_ho"]]), predicted=col(Z["pred"][ho] + 1), gate=Z["gates"][ho].astype(float),
        # 489 test images: predictions of the four archived models and the occlusion test
        modelNames=np.array(names, object), testPredictions=np.array([[CLS.index(t[m]) + 1 for m in names] for t in T], float), occlusion=np.stack([Z["occ_top"], Z["occ_rnd"], Z["occ_low"]], 1).astype(float),
        # correct and total clean held-out images for five gate settings and four resizing kernels
        gateNames=np.array(list(R["gate"]["bypass"]), object), gateClean=cnt(R["gate"]["bypass"]), resizeNames=np.array(["Bilinear + antialias", "Bicubic + antialias", "Bilinear, none", "Nearest neighbour"], object), resizeClean=cnt(R["resize"]),
        # external confusion matrices, third dimension BRISC, BDNeuro-MRI
        extAll=cms("full"), extCopy=cms("copy"), extNear=cms("near"), extNoMatch=cms("none"),
        # five-run means and standard deviations (Table 6)
        benchNames=np.array(["Adaptive Attention", "Spatial attention", "Channel attention", "EfficientNet-B0", "CBAM", "ResNet50", "GoogLeNet", "VGG16"], object), bench=np.array([[96.56, .42], [96.40, .79], [96.07, .88], [96.02, .50], [95.78, .82], [90.89, .85], [89.64, 2.34], [71.78, 1.39]]),
        # images and Grad-CAM maps of Figures 9 and S3, with their number among the test images
        testIndex9=col(idx + 1), images9=pic(idx)[0], cam9=pic(idx)[1], testIndexS3=col(many + 1), imagesS3=pic(many)[0], camS3=pic(many)[1]), do_compression=True, oned_as="column")


if __name__ == "__main__":
    main()
