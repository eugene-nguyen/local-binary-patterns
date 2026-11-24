"""Step 6: train/evaluate classifiers on LBP features.

Reports AUC, EER, accuracy, F1 for:
  - within-source: train on a source's train split, evaluate on its test split
  - cross-source: train on one source's train split, evaluate on another source's test split
Also reports video-level AUC (mean frame score per video). Appends to results/results.csv.
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

from common import load_config, resolve


def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2)


def models(seed):
    return {
        "svm_rbf": make_pipeline(StandardScaler(),
                                 SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=seed)),
        "logreg": make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=2000, class_weight="balanced")),
    }


def score(model, X):
    return model.decision_function(X)


def evaluate(y, s, vids):
    out = {
        "frame_auc": roc_auc_score(y, s),
        "frame_eer": eer(y, s),
        "frame_acc": accuracy_score(y, s > 0),
        "frame_f1": f1_score(y, s > 0),
    }
    d = pd.DataFrame({"v": vids, "y": y, "s": s}).groupby("v").agg(y=("y", "first"), s=("s", "mean"))
    if d["y"].nunique() == 2:
        out["video_auc"] = roc_auc_score(d["y"], d["s"])
        out["video_eer"] = eer(d["y"], d["s"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--features", default="lbp_features.npz")
    ap.add_argument("--tag", default="lbp_default")
    args = ap.parse_args()
    cfg = load_config(args.config)

    d = np.load(resolve(cfg["paths"]["features_dir"]) / args.features, allow_pickle=True)
    X, y, vid, src, split = d["X"], d["y"], d["video_id"], d["source"], d["split"]
    sources = sorted(set(src))

    rows = []
    for name, model in models(cfg["seed"]).items():
        for train_src in sources:
            tr = (src == train_src) & (split == "train")
            if len(set(y[tr])) < 2:
                print(f"skip {train_src}: train split lacks both classes")
                continue
            model.fit(X[tr], y[tr])
            for test_src in sources:
                te = (src == test_src) & (split == "test")
                if te.sum() == 0 or len(set(y[te])) < 2:
                    continue
                res = evaluate(y[te], score(model, X[te]), vid[te])
                res.update(model=name, train=train_src, test=test_src, tag=args.tag,
                           setting="within" if train_src == test_src else "cross")
                rows.append(res)
                print(name, train_src, "->", test_src,
                      {k: round(v, 3) for k, v in res.items() if isinstance(v, float)})

    out_dir = resolve(cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "results.csv"
    new = pd.DataFrame(rows)
    if out.exists():
        new = pd.concat([pd.read_csv(out), new], ignore_index=True)
    new.to_csv(out, index=False)
    print(f"Results appended to {out}")


if __name__ == "__main__":
    main()
