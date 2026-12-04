"""Benchmark the LBP and frequency detectors on the Hugging Face split.

For each feature type (LBP, frequency) and classifier (RBF SVM, logistic regression):
  - the hyperparameter C and the decision threshold are chosen on the VALIDATION split only;
  - accuracy, F1, AUC and EER are reported on the TEST split;
  - model size is measured (saved file size and number of stored values);
  - inference speed is measured end to end (feature extraction + classifier), one image at a time;
  - for logistic regression, weight maps show which face regions / frequencies drive the decision.

Run from the project root with the venv active:

  python src/prepare_images.py --config configs/hf.yaml
  python src/make_splits.py    --config configs/hf.yaml
  python src/extract_lbp.py    --config configs/hf.yaml --out-name lbp_hf.npz
  python src/extract_freq.py   --config configs/hf.yaml --out-name freq_hf.npz
  python src/benchmark.py      --config configs/hf.yaml --tag hf_main

Rows are appended to results_hf/benchmark.csv; figures go to results_hf/.
Speed numbers depend on the machine, so compare methods only within one run on one computer.
"""
import argparse
import os
import platform
import time

import cv2
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import load_config, resolve
from extract_lbp import lbp_features
from extract_freq import radial_profile


# ----------------------------- metrics ---------------------------------------------

def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2)


def best_threshold(y, s):
    """Score cutoff that maximizes accuracy on (y, s). Predict fake when score >= cutoff."""
    fpr, tpr, thr = roc_curve(y, s)
    n_pos, n_neg = float(np.sum(y == 1)), float(np.sum(y == 0))
    acc = (tpr * n_pos + (1 - fpr) * n_neg) / (n_pos + n_neg)
    return float(thr[int(np.argmax(acc))])


def test_metrics(y, s, thr):
    pred = (s >= thr).astype(int)
    return {"test_auc": float(roc_auc_score(y, s)), "test_acc": float(accuracy_score(y, pred)),
            "test_f1": float(f1_score(y, pred)), "test_eer": eer(y, s)}


# ----------------------------- models ----------------------------------------------

def candidates(kind, seed):
    if kind == "svm_rbf":
        return [(f"C={c}", make_pipeline(StandardScaler(), SVC(
            kernel="rbf", C=c, class_weight="balanced", random_state=seed))) for c in (0.5, 1, 4)]
    return [(f"C={c}", make_pipeline(StandardScaler(), LogisticRegression(
        C=c, max_iter=3000, class_weight="balanced"))) for c in (0.1, 1, 10)]


def stored_values(model):
    """Numbers the fitted model must keep to make a prediction."""
    scaler, clf = model[0], model[-1]
    n = scaler.mean_.size + scaler.scale_.size
    if isinstance(clf, SVC):
        n += clf.support_vectors_.size + clf.dual_coef_.size + clf.intercept_.size
    else:
        n += clf.coef_.size + clf.intercept_.size
    return int(n)


# ----------------------------- speed -----------------------------------------------

def time_pipeline(extract, model, images, repeats):
    """Per-image latency of feature extraction + classifier, one image at a time."""
    for g in images[:10]:  # warm-up
        model.decision_function(extract(g)[None, :])
    feat, clf = [], []
    for _ in range(repeats):
        for g in images:
            t0 = time.perf_counter()
            f = extract(g)
            t1 = time.perf_counter()
            model.decision_function(f[None, :])
            t2 = time.perf_counter()
            feat.append(t1 - t0)
            clf.append(t2 - t1)
    total_ms = (np.array(feat) + np.array(clf)) * 1000.0
    return {"latency_ms_median": float(np.median(total_ms)),
            "latency_ms_p95": float(np.percentile(total_ms, 95)),
            "feature_ms": float(np.median(feat) * 1000.0),
            "classifier_ms": float(np.median(clf) * 1000.0),
            "throughput_img_s": float(1000.0 / total_ms.mean())}


# ----------------------------- interpretability ------------------------------------

def interp_lbp(coef, grid, out_png):
    gh, gw = grid
    nb = coef.size // (gh * gw)
    w = np.abs(coef).reshape(gh * gw, nb)
    cell = w.sum(axis=1)
    share = np.sort(cell)[::-1][:5].sum() / cell.sum()
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    im = ax[0].imshow(cell.reshape(gh, gw), cmap="viridis")
    ax[0].set_title("LBP: weight per face cell")
    fig.colorbar(im, ax=ax[0], fraction=0.046)
    ax[1].bar(range(nb), w.sum(axis=0))
    ax[1].set_title("LBP: weight per pattern bin")
    ax[1].set_xlabel("uniform pattern bin")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return f"weight map per face cell; top 5 of {gh * gw} cells hold {share:.0%} of the weight"


def interp_freq(coef, out_png):
    w = np.abs(coef)
    high = w[-(len(w) // 3):].sum() / w.sum()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(coef)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_title("Frequency: weight per radial band")
    ax.set_xlabel("spatial frequency (low to high)")
    ax.set_ylabel("logistic-regression weight")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return f"weight per frequency band; highest third of frequencies holds {high:.0%} of the weight"


# ----------------------------- main ------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/hf.yaml")
    ap.add_argument("--lbp-features", default="lbp_hf.npz")
    ap.add_argument("--freq-features", default="freq_hf.npz")
    ap.add_argument("--tag", default="hf_main")
    ap.add_argument("--only", choices=["LBP", "Frequency"], default=None,
                    help="run just one feature type (default: both)")
    ap.add_argument("--n-latency", type=int, default=200, help="test images used for timing")
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed = cfg["seed"]
    p = cfg["lbp"]
    grid = tuple(p["grid"])

    out_dir = resolve(cfg["paths"]["results_dir"])
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    feats_dir = resolve(cfg["paths"]["features_dir"])
    crops = pd.read_csv(resolve(cfg["paths"]["crops_csv"]))
    path_of = dict(zip(crops["video_id"], crops["crop_path"]))

    methods = [("LBP", args.lbp_features), ("Frequency", args.freq_features)]
    if args.only:
        methods = [m for m in methods if m[0] == args.only]
    cpu = f"{platform.processor() or platform.machine()} ({os.cpu_count()} threads)"
    rows = []
    timing_images = None
    for name, fname in methods:
        d = np.load(feats_dir / fname, allow_pickle=True)
        X, y, split, vid = d["X"], d["y"], d["split"], d["video_id"]
        tr, va, te = split == "train", split == "val", split == "test"
        if timing_images is None:  # same test images for every method
            rng = np.random.default_rng(seed)
            ids = rng.choice(vid[te], size=min(args.n_latency, int(te.sum())), replace=False)
            timing_images = [cv2.imread(path_of[v], cv2.IMREAD_GRAYSCALE) for v in ids]
        if name == "LBP":
            def extract(g):
                return lbp_features(g, p["P"], p["R"], p["method"], grid)
        else:
            bins = X.shape[1]

            def extract(g, bins=bins):
                return radial_profile(g, bins)

        for clf_kind in ("svm_rbf", "logreg"):
            print(f"{name} / {clf_kind}: selecting C on the validation split ...")
            best = None
            for label, model in candidates(clf_kind, seed):
                model.fit(X[tr], y[tr])
                auc_v = roc_auc_score(y[va], model.decision_function(X[va]))
                print(f"   {label}: validation AUC {auc_v:.3f}")
                if best is None or auc_v > best[0]:
                    best = (auc_v, label, model)
            auc_v, label, model = best
            thr = best_threshold(y[va], model.decision_function(X[va]))
            res = test_metrics(y[te], model.decision_function(X[te]), thr)

            mpath = out_dir / "models" / f"{name.lower()}_{clf_kind}_{args.tag}.joblib"
            joblib.dump(model, mpath)
            timing = time_pipeline(extract, model, timing_images, args.repeats)

            if clf_kind == "logreg":
                coef = model[-1].coef_[0]
                png = out_dir / f"interp_{name.lower()}_{args.tag}.png"
                note = interp_lbp(coef, grid, png) if name == "LBP" else interp_freq(coef, png)
            else:
                note = "RBF kernel: no direct feature weights; only post-hoc explanations"

            row = dict(tag=args.tag, method=name, classifier=clf_kind, hyperparameter=label,
                       val_auc=float(auc_v), threshold=thr, n_features=int(X.shape[1]),
                       model_file_kb=mpath.stat().st_size / 1024.0, stored_values=stored_values(model),
                       interpretability=note, cpu=cpu, n_train=int(tr.sum()), n_val=int(va.sum()),
                       n_test=int(te.sum()))
            row.update(res)
            row.update(timing)
            rows.append(row)
            print(f"   test AUC {res['test_auc']:.3f}  acc {res['test_acc']:.3f}  "
                  f"F1 {res['test_f1']:.3f}  |  {timing['latency_ms_median']:.2f} ms/image  |  "
                  f"{row['model_file_kb']:.0f} KB")

    out = out_dir / "benchmark.csv"
    new = pd.DataFrame(rows)
    if out.exists():
        new = pd.concat([pd.read_csv(out), new], ignore_index=True)
    new.to_csv(out, index=False)
    print(f"\nResults appended to {out}")


if __name__ == "__main__":
    main()
