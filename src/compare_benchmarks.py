"""Merge the LBP/frequency benchmark with the GANomaly benchmark into one comparison table.

  python src/compare_benchmarks.py --gan "<path to GAN project>\\results\\benchmark.csv" --tag hf_main

Columns: accuracy, AUC, F1, EER (test split), inference speed (ms per image, images per second),
model size (file KB, stored values or parameters), interpretability.
Best value per column is bold (higher is better for accuracy/AUC/F1/throughput; lower for
EER/latency/size/values). Writes comparison_<tag>.md and .csv next to the LBP benchmark.csv.
"""
import argparse

import pandas as pd

from common import load_config, resolve

COLS = [("test_acc", "Accuracy", True, "{:.3f}"), ("test_auc", "AUC", True, "{:.3f}"),
        ("test_f1", "F1", True, "{:.3f}"), ("test_eer", "EER", False, "{:.3f}"),
        ("latency_ms_median", "Latency (ms/img)", False, "{:.2f}"),
        ("throughput_img_s", "Throughput (img/s)", True, "{:.0f}"),
        ("model_file_kb", "Model file (KB)", False, "{:.0f}"),
        ("stored_values", "Stored values / params", False, "{:,.0f}")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/hf.yaml")
    ap.add_argument("--gan", required=True, help="path to the GAN project's benchmark.csv")
    ap.add_argument("--tag", default="hf_main")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_dir = resolve(cfg["paths"]["results_dir"])

    a = pd.read_csv(out_dir / "benchmark.csv")
    b = pd.read_csv(args.gan)
    df = pd.concat([a, b], ignore_index=True)
    df = df[df["tag"] == args.tag].drop_duplicates(["method", "classifier"], keep="last")
    df = df.reset_index(drop=True)
    if df.empty:
        raise SystemExit(f"No rows with tag {args.tag!r}")

    df["name"] = [m if c == "-" else f"{m} + {c}" for m, c in zip(df["method"], df["classifier"])]
    show = pd.DataFrame({"Method": df["name"]})
    for key, label, high, fmt in COLS:
        vals = df[key].astype(float)
        best = vals.max() if high else vals.min()
        show[label] = [("**" + fmt.format(v) + "**") if v == best else fmt.format(v) for v in vals]
    show["Interpretability"] = df["interpretability"]

    csv = out_dir / f"comparison_{args.tag}.csv"
    md = out_dir / f"comparison_{args.tag}.md"
    df.drop(columns=["name"]).to_csv(csv, index=False)
    header = "| " + " | ".join(show.columns) + " |\n|" + "---|" * len(show.columns) + "\n"
    body = "".join("| " + " | ".join(str(x) for x in r) + " |\n" for r in show.to_numpy())
    n = df.iloc[0]
    note = (f"\nTest images: {int(n['n_test'])}. Latency is single-image, end to end, on one CPU "
            f"({n['cpu']}); compare rows only within this run.\n")
    md.write_text(header + body + note, encoding="utf-8")
    print(header + body + note)
    print(f"Wrote {md} and {csv}")


if __name__ == "__main__":
    main()
