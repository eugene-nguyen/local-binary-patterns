"""Precision, recall, confusion matrix (and log-loss for logistic regression) on the TEST split.

Uses the models and thresholds already saved by benchmark.py (and ganomaly.py), so nothing
is retrained and the numbers match the benchmark table.

  python src/extra_metrics.py --config configs/hf.yaml --tag hf_main
  python src/extra_metrics.py --config configs/hf.yaml --tag hf_main --gan-dir "<GAN project>\\results"

"Positive" = fake. Precision = of the images called fake, how many really are.
Recall = of the real fakes, how many were caught.
"""
import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, log_loss, precision_score, recall_score

from common import load_config, resolve


def row(name, y, score, thr, logloss=np.nan):
    pred = (score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"Method": name,
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp, "Test log-loss": logloss}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/hf.yaml")
    ap.add_argument("--tag", default="hf_main")
    ap.add_argument("--gan-dir", default=None, help="GAN project's results folder (optional)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_dir = resolve(cfg["paths"]["results_dir"])
    feats_dir = resolve(cfg["paths"]["features_dir"])
    bench = pd.read_csv(out_dir / "benchmark.csv")
    bench = bench[bench["tag"] == args.tag]

    rows = []
    for name, fname in (("LBP", "lbp_hf.npz"), ("Frequency", "freq_hf.npz")):
        d = np.load(feats_dir / fname, allow_pickle=True)
        te = d["split"] == "test"
        X, y = d["X"][te], d["y"][te]
        for kind in ("svm_rbf", "logreg"):
            m = bench[(bench["method"] == name) & (bench["classifier"] == kind)]
            if m.empty:
                continue
            thr = float(m["threshold"].iloc[-1])
            model = joblib.load(out_dir / "models" / f"{name.lower()}_{kind}_{args.tag}.joblib")
            ll = np.nan
            if kind == "logreg":
                ll = float(log_loss(y, model.predict_proba(X), labels=[0, 1]))
            rows.append(row(f"{name} + {kind}", y, model.decision_function(X), thr, ll))

    if args.gan_dir:
        gdir = resolve(args.gan_dir)
        gb = pd.read_csv(gdir / "benchmark.csv")
        gb = gb[gb["tag"] == args.tag]
        sc = pd.read_csv(gdir / f"ganomaly_{args.tag}_test_scores.csv")
        for label, col in (("GANomaly (latent)", "latent_score"),
                           ("GANomaly (recon)", "recon_score")):
            m = gb[gb["method"] == label]
            if m.empty:
                continue
            rows.append(row(label, sc["label"].to_numpy(), sc[col].to_numpy(),
                            float(m["threshold"].iloc[-1])))

    df = pd.DataFrame(rows)
    out = out_dir / f"extra_metrics_{args.tag}.csv"
    df.to_csv(out, index=False)
    show = df.copy()
    for c in ("Precision", "Recall", "Test log-loss"):
        show[c] = show[c].map(lambda v: "-" if pd.isna(v) else f"{v:.3f}")
    print(show.to_string(index=False))
    print(f"\nWrote {out}")
    print("Positive class = fake. TN/FP/FN/TP are counts of test images.")


if __name__ == "__main__":
    main()
