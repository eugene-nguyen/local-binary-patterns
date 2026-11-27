"""Merge results from LBP, frequency and GANomaly runs into one comparison table.

Reads the results.csv files the other scripts append to and pulls the rows for the tags you
name, then prints a table (one row per train -> test setting, one column per method) for
frame-level and video-level AUC. Saves results/comparison.csv and results/comparison.md.

LBP and frequency results live in the LBP project's results.csv; GANomaly results live in
the GAN project's results.csv, so pass that path with --gan-results.

Example (PowerShell, from the LBP project folder):

  python src/compare_methods.py --lbp-tag cross_grid8 --freq-tag freq_radial `
      --gan-results "C:\\path\\to\\generative-adversial-networks\\results\\results.csv" `
      --gan-tag ganomaly_64

The tag is whatever you passed to --tag when you ran train_eval.py / ganomaly.py. If one
tag was run more than once, the most recent row wins (a warning says how many were dropped).
"""
import argparse
import pandas as pd

from common import load_config, resolve

METRICS = [("frame_auc", "Frame-level AUC"), ("video_auc", "Video-level AUC")]
SETTING_ORDER = {"within": 0, "cross": 1}


def pull(path, tag, models, label_fn):
    """Rows for one tag and a list of models, deduplicated, with a method label column."""
    if not tag or not path:
        return None
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        print(f"warning: {path} not found; skipping tag '{tag}'")
        return None
    df = df[(df["tag"] == tag) & (df["model"].isin(models))]
    if df.empty:
        print(f"warning: no rows for tag '{tag}' with models {models} in {path}")
        return None
    n = len(df)
    df = df.drop_duplicates(["model", "train", "test"], keep="last")
    if len(df) < n:
        print(f"note: tag '{tag}' had {n - len(df)} duplicate row(s); kept the most recent")
    df = df.copy()
    df["method"] = df["model"].map(label_fn)
    return df


def md_table(table, bold_best=True):
    cols = list(table.columns)
    lines = ["| Train -> Test | " + " | ".join(cols) + " |",
             "|---|" + "---|" * len(cols)]
    for idx, row in table.iterrows():
        vals = row.to_numpy(dtype=float)
        best = pd.Series(vals).max() if bold_best and not pd.isna(vals).all() else None
        cells = []
        for v in vals:
            if pd.isna(v):
                cells.append("-")
            elif best is not None and v == best:
                cells.append(f"**{v:.3f}**")
            else:
                cells.append(f"{v:.3f}")
        lines.append(f"| {idx} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--lbp-results", default=None,
                    help="results.csv holding the LBP rows (default: this project's)")
    ap.add_argument("--lbp-tag", default=None)
    ap.add_argument("--freq-results", default=None,
                    help="results.csv holding the frequency rows (default: same as LBP)")
    ap.add_argument("--freq-tag", default=None)
    ap.add_argument("--gan-results", default=None, help="results.csv from the GAN project")
    ap.add_argument("--gan-tag", default=None)
    ap.add_argument("--out-prefix", default="comparison")
    args = ap.parse_args()

    cfg = load_config(args.config)
    results_dir = resolve(cfg["paths"]["results_dir"])
    default_results = results_dir / "results.csv"
    lbp_path = args.lbp_results or default_results
    freq_path = args.freq_results or lbp_path

    parts = [
        pull(lbp_path, args.lbp_tag, ["svm_rbf", "logreg"],
             lambda m: f"LBP ({'SVM' if m == 'svm_rbf' else 'LogReg'})"),
        pull(freq_path, args.freq_tag, ["svm_rbf", "logreg"],
             lambda m: f"Freq ({'SVM' if m == 'svm_rbf' else 'LogReg'})"),
        pull(args.gan_results, args.gan_tag, ["ganomaly", "ganomaly_recon"],
             lambda m: "GANomaly (latent)" if m == "ganomaly" else "GANomaly (recon)"),
    ]
    parts = [p for p in parts if p is not None]
    if not parts:
        raise SystemExit("No results found. Check the tags and paths (see --help).")
    allr = pd.concat(parts, ignore_index=True)

    allr["setting_rank"] = allr["setting"].map(SETTING_ORDER).fillna(2)
    allr["row"] = allr["train"] + " -> " + allr["test"] + " (" + allr["setting"] + ")"
    row_order = (allr[["row", "setting_rank", "train", "test"]].drop_duplicates()
                 .sort_values(["setting_rank", "train", "test"])["row"].tolist())
    preferred = ["LBP (SVM)", "LBP (LogReg)", "Freq (SVM)", "Freq (LogReg)",
                 "GANomaly (latent)", "GANomaly (recon)"]
    present = set(allr["method"])
    col_order = [m for m in preferred if m in present]

    md, csv_frames = [], []
    for metric, title in METRICS:
        if metric not in allr.columns:
            continue
        t = allr.pivot_table(index="row", columns="method", values=metric, aggfunc="last")
        t = t.reindex(index=row_order, columns=col_order)
        t.index.name = "Train -> Test"
        print(f"\n{title}\n")
        print(md_table(t))
        md += [f"### {title}\n", md_table(t), ""]
        out = t.reset_index()
        out.insert(0, "metric", metric)
        csv_frames.append(out)

    note = ("Higher is better; 0.5 is chance. Bold = best in row. GANomaly scores below 0.5 "
            "mean fakes reconstructed more consistently than real faces.")
    print("\n" + note)
    md.append(note)

    results_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(csv_frames, ignore_index=True).to_csv(
        results_dir / f"{args.out_prefix}.csv", index=False)
    (results_dir / f"{args.out_prefix}.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Saved {results_dir / (args.out_prefix + '.csv')} and .md")


if __name__ == "__main__":
    main()
