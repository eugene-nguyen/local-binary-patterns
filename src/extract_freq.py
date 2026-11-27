"""Frequency-domain baseline: azimuthally averaged log power spectrum of each face crop.

For every crop: grayscale -> standardize (zero mean, unit variance, so contrast does not
dominate) -> Hann window (reduces edge leakage) -> 2D FFT -> log power -> average over
rings of equal spatial frequency. The result is a 1D profile: low frequencies first, high
frequencies last. Up-sampling and blending leave characteristic traces in the high end
(see Durall et al. 2020; Frank et al. 2020).

Output has the same format as extract_lbp.py (X, y, video_id, source, split), so the
existing scripts work on it unchanged:

  python src/extract_freq.py --out-name freq_features.npz
  python src/train_eval.py  --features freq_features.npz --tag freq_radial
  python src/cv_eval.py     --features freq_features.npz --tag freq_radial
  python src/domain_check.py --features freq_features.npz
"""
import argparse
import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import load_config, resolve


def radial_profile(gray, bins):
    """Azimuthally averaged log power spectrum with `bins` radial bins."""
    g = gray.astype(np.float64)
    g = (g - g.mean()) / (g.std() + 1e-8)
    h, w = g.shape
    g = g * np.outer(np.hanning(h), np.hanning(w))
    power = np.abs(np.fft.fftshift(np.fft.fft2(g))) ** 2
    logp = np.log(power + 1e-8)

    yy, xx = np.indices(logp.shape)
    r = np.hypot(yy - h / 2.0, xx - w / 2.0)
    rmax = min(h, w) / 2.0
    idx = np.minimum((r / rmax * bins).astype(int), bins)  # beyond rmax -> bin `bins` (dropped)
    sums = np.bincount(idx.ravel(), weights=logp.ravel(), minlength=bins + 1)[:bins]
    cnts = np.bincount(idx.ravel(), minlength=bins + 1)[:bins]
    return (sums / np.maximum(cnts, 1)).astype(np.float32)


def one(path, bins, jpeg_quality=None):
    if jpeg_quality:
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
    return radial_profile(img, bins)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out-name", default="freq_features.npz")
    ap.add_argument("--bins", type=int, default=64, help="number of radial frequency bins")
    ap.add_argument("--jpeg-quality", type=int, default=None,
                    help="re-encode crops as JPEG at this quality before the FFT (default: off)")
    args = ap.parse_args()
    cfg = load_config(args.config)

    crops = pd.read_csv(resolve(cfg["paths"]["crops_csv"]))
    splits = pd.read_csv(resolve(cfg["paths"]["splits"]))[["video_id", "split"]]
    df = crops.merge(splits, on="video_id", how="inner")

    feats = Parallel(n_jobs=-1)(
        delayed(one)(p, args.bins, args.jpeg_quality) for p in df["crop_path"])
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
