
"""Step 1: scan a downloaded dataset folder and build a manifest of videos/images.
 
The label (real=0 / fake=1) is inferred from folder names. Inspect your dataset first,
then pass keywords that match its folder layout. Example (Windows):
 
  python src/build_manifest.py --root "D:\\datasets\\dfd" --real-keywords original real --fake-keywords manipulated fake deepfake --source kaggle_dfd
 
Run once per dataset; rows are appended to data/manifest.csv (existing rows for the
same --source are replaced).
"""
import argparse
from pathlib import Path
import pandas as pd
 
from common import load_config, resolve
 
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
 
 
def infer_label(path: Path, root: Path, real_kw, fake_kw):
    parts = [p.lower() for p in path.relative_to(root).parts]
    text = "/".join(parts)
    is_fake = any(k.lower() in text for k in fake_kw)
    is_real = any(k.lower() in text for k in real_kw)
    if is_fake and not is_real:
        return 1
    if is_real and not is_fake:
        return 0
    return None  # ambiguous: skipped and reported
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dataset root folder")
    ap.add_argument("--source", required=True, help="short dataset name, e.g. kaggle_dfd")
    ap.add_argument("--real-keywords", nargs="+", required=True)
    ap.add_argument("--fake-keywords", nargs="+", required=True)
    ap.add_argument("--max-per-class", type=int, default=None,
                    help="cap per class for THIS dataset (default: frames.max_videos_per_class "
                         "from the config). Use a larger value for image datasets.")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
 
    cfg = load_config(args.config)
    root = Path(args.root)
    rows, skipped = [], 0
    for p in root.rglob("*"):
        ext = p.suffix.lower()
        if ext in VIDEO_EXT:
            kind = "video"
        elif ext in IMAGE_EXT:
            kind = "image"
        else:
            continue
        label = infer_label(p, root, args.real_keywords, args.fake_keywords)
        if label is None:
            skipped += 1
            continue
        if kind == "image":
            # Image datasets often reuse file names across real/fake folders, so use the
            # relative path (without extension) to keep every id unique.
            rel = p.relative_to(root).with_suffix("").as_posix()
            vid = f"{args.source}/{rel}"
        else:
            vid = f"{args.source}/{p.stem}"
        rows.append({
            "source": args.source,
            "video_id": vid,
            "path": str(p),
            "kind": kind,
            "label": label,
        })
 
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No labeled files found. Check --root and the keywords.")
    if df["label"].nunique() < 2:
        raise SystemExit(
            f"Only one class found (label {int(df['label'].iloc[0])}). Check --root and the "
            "keywords. Tip: --root should be the folder that directly contains the real and "
            "fake folders. A parent folder whose name contains a keyword (for example "
            "'DeepFakeDetection' contains 'fake') makes real files ambiguous and they get skipped.")
 
    limit = args.max_per_class if args.max_per_class is not None \
        else cfg["frames"]["max_videos_per_class"]
    if limit:
        df = pd.concat(
            [g.sample(min(len(g), limit), random_state=cfg["seed"])
             for _, g in df.groupby("label")],
            ignore_index=True)
 
    out = resolve(cfg["paths"]["manifest"])
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        old = pd.read_csv(out)
        old = old[old["source"] != args.source]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(out, index=False)
 
    print(f"Wrote {len(df)} rows to {out}")
    print(df.groupby(["source", "label"]).size())
    if skipped:
        print(f"Skipped {skipped} files with ambiguous/no label keyword match.")
 
 
if __name__ == "__main__":
    main()
 