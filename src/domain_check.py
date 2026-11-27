"""Diagnostic: how different do the datasets look to LBP, and does fixing that help?

Part 1 - dataset separability. Trains a classifier to tell source A from source B using
only LBP features. It is run on real images only, fake images only, and everything. If
"real A vs real B" scores near 1.0, the datasets differ (compression, framing, camera)
regardless of manipulation, which explains a cross-dataset drop.

Part 2 - per-dataset standardization. Each source's features are z-scored with that
source's own mean/std (no labels used), then the real/fake classifier is trained on one
source and tested on the other. If cross-dataset AUC rises vs results.csv, part of the gap
was dataset shift in the feature statistics. Note: this uses the unlabeled test source's
statistics, so it is a diagnostic, not a deployable detector.

  python src/domain_check.py --features lbp_grid8_both.npz
"""
import argparse
import itertools
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import load_config, resolve


def balanced_idx(labels, rng):
    """Indices with equal counts per class (so AUC/accuracy are not driven by imbalance)."""
    classes = np.unique(labels)
    n = min((labels == c).sum() for c in classes)
    return np.concatenate([rng.choice(np.where(labels == c)[0], n, replace=False) for c in classes])


def domain_auc(X, src, split, a, b, mask, seed):
    rng = np.random.default_rng(seed)
    out = {}
    for part in ("train", "test"):
        m = mask & (split == part) & np.isin(src, [a, b])
        idx = np.where(m)[0]
        if len(set(src[idx])) < 2:
            return None
        idx = idx[balanced_idx(src[idx], rng)]
        out[part] = (X[idx], (src[idx] == b).astype(int))
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    clf.fit(*out["train"])
    return roc_auc_score(out["test"][1], clf.decision_function(out["test"][0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--features", default="lbp_features.npz")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed = cfg["seed"]

    d = np.load(resolve(cfg["paths"]["features_dir"]) / args.features, allow_pickle=True)
    X, y, src, split = d["X"], d["y"], d["source"], d["split"]
    sources = sorted(set(src))
    if len(sources) < 2:
        raise SystemExit("Need at least two sources in the features file.")

    print("=== Part 1: can LBP tell the datasets apart? (AUC, 0.5 = cannot, 1.0 = trivially) ===")
    for a, b in itertools.combinations(sources, 2):
        for name, mask in (("real only", y == 0), ("fake only", y == 1), ("all", np.ones(len(y), bool))):
            auc = domain_auc(X, src, split, a, b, mask, seed)
            shown = "n/a (missing class)" if auc is None else f"{auc:.3f}"
            print(f"  {a} vs {b}, {name:9s}: {shown}")

    print("\n=== Part 2: cross-dataset real/fake AUC with per-dataset standardization ===")
    Xz = X.copy().astype(np.float64)
    for s in sources:
        m = src == s
        Xz[m] = (Xz[m] - Xz[m].mean(0)) / (Xz[m].std(0) + 1e-8)

    models = {
        "svm_rbf": lambda: SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=seed),
        "logreg": lambda: LogisticRegression(max_iter=2000, class_weight="balanced"),
    }
    for name, make in models.items():
        for tr_s, te_s in itertools.permutations(sources, 2):
            tr = (src == tr_s) & (split == "train")
            te = (src == te_s) & (split == "test")
            if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
                continue
            clf = make().fit(Xz[tr], y[tr])
            auc = roc_auc_score(y[te], clf.decision_function(Xz[te]))
            print(f"  {name:8s} {tr_s} -> {te_s}: AUC {auc:.3f}")
    print("\nCompare Part 2 with the cross-dataset rows in results/results.csv.")


if __name__ == "__main__":
    main()
