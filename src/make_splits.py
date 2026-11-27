"""Step 4: write splits.csv, never splitting a group across train / validation / test.

Image data (every file is its own group, e.g. the Hugging Face set): a stratified split by
class, so each split keeps the real/fake balance.
Grouped data (group_regex set, e.g. actors in videos): GroupShuffleSplit.

split.test_size is the share used for BOTH validation and test, so 0.1 gives
80% train / 10% validation / 10% test. Splits are saved so every method uses identical sets.
"""
import argparse
import re
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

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
        if vs["group"].nunique() == len(vs):  # image data: stratified by class
            tv, te = train_test_split(vs, test_size=ts, stratify=vs["label"], random_state=seed)
            tr, va = train_test_split(tv, test_size=ts / (1 - ts), stratify=tv["label"],
                                      random_state=seed)
            tr, va, te = tr.copy(), va.copy(), te.copy()
        else:  # grouped data
            gss = GroupShuffleSplit(n_splits=1, test_size=ts, random_state=seed)
            trainval_idx, test_idx = next(gss.split(vs, groups=vs["group"]))
            tv, te = vs.iloc[trainval_idx].copy(), vs.iloc[test_idx].copy()
            gss2 = GroupShuffleSplit(n_splits=1, test_size=ts / (1 - ts), random_state=seed)
            tr_idx, va_idx = next(gss2.split(tv, groups=tv["group"]))
            tr, va = tv.iloc[tr_idx].copy(), tv.iloc[va_idx].copy()
        tr["split"], va["split"], te["split"] = "train", "val", "test"
        parts += [tr, va, te]

    splits = pd.concat(parts, ignore_index=True)[["video_id", "source", "label", "group", "split"]]
    out = resolve(cfg["paths"]["splits"])
    splits.to_csv(out, index=False)
    print(f"Wrote {out}")
    print(splits.groupby(["source", "split", "label"]).size().unstack(fill_value=0))
    share = splits["split"].value_counts(normalize=True).round(3).to_dict()
    print("share of images per split:", share)


if __name__ == "__main__":
    main()
