"""Step 4: write splits.csv, splitting by video (or by identity group) - never by frame.

Splits are made per source dataset and saved so every method (LBP, frequency, CNN)
uses identical train/val/test membership. Within each source: train 60 / val 20 / test 20
by default (val = test_size, test = test_size, train = remainder).
"""
import argparse
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from common import load_config, resolve


def group_of(video_id, rx):
    if rx:
        m = re.search(rx, video_id)
        if m:
            return m.group(1)
    return video_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed, ts = cfg["seed"], cfg["split"]["test_size"]
    rx = cfg["split"]["group_regex"]

    crops = pd.read_csv(resolve(cfg["paths"]["crops_csv"]))
    videos = crops[["video_id", "source", "label"]].drop_duplicates("video_id").copy()
    videos["group"] = videos["video_id"].map(lambda v: group_of(v, rx))

    parts = []
    for src, vs in videos.groupby("source"):
        vs = vs.reset_index(drop=True)
        gss = GroupShuffleSplit(n_splits=1, test_size=ts, random_state=seed)
        trainval_idx, test_idx = next(gss.split(vs, groups=vs["group"]))
        tv, te = vs.iloc[trainval_idx].copy(), vs.iloc[test_idx].copy()
        te["split"] = "test"
        gss2 = GroupShuffleSplit(n_splits=1, test_size=ts / (1 - ts), random_state=seed)
        tr_idx, va_idx = next(gss2.split(tv, groups=tv["group"]))
        tr, va = tv.iloc[tr_idx].copy(), tv.iloc[va_idx].copy()
        tr["split"], va["split"] = "train", "val"
        parts += [tr, va, te]

    splits = pd.concat(parts, ignore_index=True)[["video_id", "source", "label", "group", "split"]]
    out = resolve(cfg["paths"]["splits"])
    splits.to_csv(out, index=False)
    print(f"Wrote {out}")
    print(splits.groupby(["source", "split", "label"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
