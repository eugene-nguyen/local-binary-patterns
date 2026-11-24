"""Step 2: sample frames from each video (images are copied through as-is).

Frames are saved as lossless PNG in data/frames/<video_id>/NNN.png.
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from common import load_config, resolve


def sample_video(path, n):
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    idxs = np.linspace(0, total - 1, num=min(n, total), dtype=int)
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)

    manifest = pd.read_csv(resolve(cfg["paths"]["manifest"]))
    frames_dir = resolve(cfg["paths"]["frames_dir"])
    n = cfg["frames"]["per_video"]

    for _, row in tqdm(manifest.iterrows(), total=len(manifest)):
        out_dir = frames_dir / row["video_id"].replace("/", "__")
        if out_dir.exists() and any(out_dir.iterdir()):
            continue  # already done: makes reruns resumable
        out_dir.mkdir(parents=True, exist_ok=True)
        if row["kind"] == "video":
            frames = sample_video(row["path"], n)
        else:
            img = cv2.imread(row["path"])
            frames = [img] if img is not None else []
        for k, fr in enumerate(frames):
            cv2.imwrite(str(out_dir / f"{k:03d}.png"), fr)


if __name__ == "__main__":
    main()
