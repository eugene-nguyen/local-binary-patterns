"""Grouped cross-validation on LBP features.

Rotates which actors (groups from data/splits.csv) are held out, so the same person is
never in both train and test. Reports mean +/- std over folds for each model and source.

  python src/cv_eval.py                      # 5 folds
  python src/cv_eval.py --folds 8 --tag lbp_P16R2

Per-fold results are appended to results/cv_results.csv.
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from common import load_config, resolve
from train_eval import evaluate, models, score

METRICS = ["frame_auc", "frame_eer", "frame_acc", "frame_f1", "video_auc", "video_eer"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--features", default="lbp_features.npz")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--tag", default="lbp_default")
    args = ap.parse_args()
    cfg = load_config(args.config)

    d = np.load(resolve(cfg["paths"]["features_dir"]) / args.features, allow_pickle=True)
    X, y, vid, src = d["X"], d["y"], d["video_id"], d["source"]

    groups_df = pd.read_csv(resolve(cfg["paths"]["splits"]))[["video_id", "group"]]
    group_of = dict(zip(groups_df["video_id"], groups_df["group"].astype(str)))
    grp = np.array([group_of[v] for v in vid])

    rows = []
    for source in sorted(set(src)):
        m = src == source
        Xs, ys, vs, gs = X[m], y[m], vid[m], grp[m]
        n_groups = len(set(gs))
        k = min(args.folds, n_groups)
        if k < 2:
            print(f"skip {source}: only {n_groups} group(s)")
            continue
        cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=cfg["seed"])
        for name in models(cfg["seed"]):
            for fold, (tr, te) in enumerate(cv.split(Xs, ys, gs)):
                if len(set(ys[tr])) < 2 or len(set(ys[te])) < 2:
                    continue
                model = models(cfg["seed"])[name]  # fresh model per fold
                model.fit(Xs[tr], ys[tr])
                res = evaluate(ys[te], score(model, Xs[te]), vs[te])
                res.update(model=name, source=source, fold=fold, folds=k,
                           n_test_groups=len(set(gs[te])), tag=args.tag)
                rows.append(res)

    if not rows:
        raise SystemExit("No folds produced results. Check the splits and features files.")
    df = pd.DataFrame(rows)

    out_dir = resolve(cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "cv_results.csv"
    if out.exists():
        df_all = pd.concat([pd.read_csv(out), df], ignore_index=True)
    else:
        df_all = df
    df_all.to_csv(out, index=False)

    print(f"\nGrouped {df['folds'].iloc[0]}-fold CV (mean +/- std over folds), tag={args.tag}")
    for (source, model), g in df.groupby(["source", "model"]):
        print(f"\n{source} / {model}  ({len(g)} folds)")
        for mt in METRICS:
            if mt in g and g[mt].notna().any():
                print(f"  {mt:10s} {g[mt].mean():.3f} +/- {g[mt].std(ddof=1):.3f}")
    print(f"\nPer-fold results appended to {out}")


if __name__ == "__main__":
    main()
