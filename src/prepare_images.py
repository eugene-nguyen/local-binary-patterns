"""HF-only step: check the images and write crops.csv (replaces extract_frames + crop_faces).

The Hugging Face images are already 256x256 face crops, so nothing is copied or detected.
Each image is read once to make sure it opens; if one is not size x size it is resized and
saved as a lossless PNG under crops_dir. crops.csv then points at the original files.

  python src/prepare_images.py --config configs/hf.yaml
"""
import argparse
import cv2
import pandas as pd
from joblib import Parallel, delayed

from common import load_config, resolve


def check(path, vid, size, out_dir):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return None, False
    if img.shape[0] == size and img.shape[1] == size:
        return path, False
    out = out_dir / (vid.replace("/", "__") + ".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA))
    return str(out), True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/hf.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)

    manifest = pd.read_csv(resolve(cfg["paths"]["manifest"]))
    manifest = manifest[manifest["kind"] == "image"].reset_index(drop=True)
    size = cfg["crop"]["size"]
    out_dir = resolve(cfg["paths"]["crops_dir"])

    res = Parallel(n_jobs=-1)(
        delayed(check)(r.path, r.video_id, size, out_dir) for r in manifest.itertuples())
    paths = [p for p, _ in res]
    resized = sum(1 for _, r in res if r)
    keep = [i for i, p in enumerate(paths) if p is not None]

    df = pd.DataFrame({
        "crop_path": [paths[i] for i in keep],
        "video_id": manifest["video_id"].iloc[keep].to_numpy(),
        "source": manifest["source"].iloc[keep].to_numpy(),
        "label": manifest["label"].iloc[keep].to_numpy(),
    })
    out = resolve(cfg["paths"]["crops_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{len(df)} images listed in {out} ({len(manifest) - len(df)} unreadable, "
          f"{resized} resized to {size}x{size}).")
    print(df.groupby(["source", "label"]).size())


if __name__ == "__main__":
    main()
