
"""Step 5: LBP feature extraction (uniform LBP, spatial grid of histograms).
 
Saves data/features/lbp_features.npz with X, y, video ids, sources, splits. Parallel
across CPU cores with joblib.
"""
import argparse
import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from skimage.feature import local_binary_pattern
 
from common import load_config, resolve
 
 
def lbp_features(gray, P=8, R=1, method="uniform", grid=(4, 4)):
    lbp = local_binary_pattern(gray, P, R, method=method)
    n_bins = P + 2 if method == "uniform" else 2 ** P
    h, w = lbp.shape
    feats = []
    for i in range(grid[0]):
        for j in range(grid[1]):
            block = lbp[i * h // grid[0]:(i + 1) * h // grid[0],
                        j * w // grid[1]:(j + 1) * w // grid[1]]
            hist, _ = np.histogram(block, bins=n_bins, range=(0, n_bins))
            feats.append(hist / (hist.sum() + 1e-8))
    return np.concatenate(feats).astype(np.float32)
 
 
def one(path, p, jpeg_quality=None):
    if jpeg_quality:
        # Re-encode as JPEG at a fixed quality first, so every source carries the same
        # compression fingerprint before texture is measured.
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            return None
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
        if not ok:
            return None
        img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    else:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return lbp_features(img, p["P"], p["R"], p["method"], tuple(p["grid"]))
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out-name", default="lbp_features.npz")
    ap.add_argument("--jpeg-quality", type=int, default=None,
                    help="re-encode every crop as JPEG at this quality (1-100) before LBP, "
                         "to equalize compression across datasets. Default: off.")
    args = ap.parse_args()
    cfg = load_config(args.config)
    p = cfg["lbp"]
 
    crops = pd.read_csv(resolve(cfg["paths"]["crops_csv"]))
    splits = pd.read_csv(resolve(cfg["paths"]["splits"]))[["video_id", "split"]]
    df = crops.merge(splits, on="video_id", how="inner")
 
    feats = Parallel(n_jobs=-1)(
        delayed(one)(path, p, args.jpeg_quality) for path in df["crop_path"])
    keep = [i for i, f in enumerate(feats) if f is not None]
    X = np.stack([feats[i] for i in keep])
    df = df.iloc[keep].reset_index(drop=True)
 
    out_dir = resolve(cfg["paths"]["features_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / args.out_name
    np.savez_compressed(
        out, X=X, y=df["label"].to_numpy(), video_id=df["video_id"].to_numpy(),
        source=df["source"].to_numpy(), split=df["split"].to_numpy())
    print(f"Saved {X.shape} features to {out}")
 
 
if __name__ == "__main__":
    main()
 