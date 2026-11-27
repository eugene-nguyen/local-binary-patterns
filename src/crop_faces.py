
"""Step 3: detect the face in each frame, crop with margin, resize, save lossless PNG.
 
Uses OpenCV's bundled Haar cascade (no extra install). It is simple and fast; swap in
MediaPipe/MTCNN later if detection misses too many faces. Frames with no detection are
dropped and counted. Writes data/crops.csv linking every crop to its video and label.
"""
import argparse
import cv2
import pandas as pd
from tqdm import tqdm
 
from common import load_config, resolve
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--detect-images", action="store_true",
                    help="also run face detection on image datasets (default: image "
                         "datasets are assumed to be pre-cropped faces and are only resized)")
    args = ap.parse_args()
    cfg = load_config(args.config)
 
    manifest = pd.read_csv(resolve(cfg["paths"]["manifest"]))
    frames_dir = resolve(cfg["paths"]["frames_dir"])
    crops_dir = resolve(cfg["paths"]["crops_dir"])
    size = cfg["crop"]["size"]
    margin = cfg["crop"]["margin"]
 
    detector = None
    if args.detect_images or (manifest["kind"] == "video").any():
        cascade = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        detector = cv2.CascadeClassifier(cascade)
        if detector.empty():
            raise SystemExit(
                f"Could not load the Haar cascade at {cascade}. "
                "Reinstall opencv-python, or switch this script to MediaPipe/MTCNN.")
 
    rows, missed = [], 0
    for _, row in tqdm(manifest.iterrows(), total=len(manifest)):
        vdir = frames_dir / row["video_id"].replace("/", "__")
        if not vdir.exists():
            continue
        out_dir = crops_dir / row["video_id"].replace("/", "__")
        out_dir.mkdir(parents=True, exist_ok=True)
        for fp in sorted(vdir.glob("*.png")):
            img = cv2.imread(str(fp))
            if img is None:
                continue
            if row["kind"] == "image" and not args.detect_images:
                # Pre-cropped face image: resize only, no detection.
                crop = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
            else:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                faces = detector.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
                if len(faces) == 0:
                    missed += 1
                    continue
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])  # largest face
                m = int(margin * max(w, h))
                x0, y0 = max(x - m, 0), max(y - m, 0)
                x1, y1 = min(x + w + m, img.shape[1]), min(y + h + m, img.shape[0])
                crop = cv2.resize(img[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)
            out = out_dir / fp.name
            cv2.imwrite(str(out), crop)
            rows.append({
                "crop_path": str(out),
                "video_id": row["video_id"],
                "source": row["source"],
                "label": row["label"],
            })
 
    df = pd.DataFrame(rows)
    out_csv = resolve(cfg["paths"]["crops_csv"])
    df.to_csv(out_csv, index=False)
    print(f"{len(df)} crops written; {missed} frames had no detected face.")
    print(df.groupby(["source", "label"]).size())
 
 
if __name__ == "__main__":
    main()
 