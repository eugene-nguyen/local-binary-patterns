# deepfake-lbp

Local Binary Pattern (LBP) texture features for detecting manipulated faces, built as a
baseline to compare against frequency-domain and CNN methods later.

Datasets:
- Kaggle: `sanikatiwarekar/deep-fake-detection-dfd-entire-original-dataset`
- Hugging Face: `yashduhan/DeepFakeDetection`

## Setup (Windows, PowerShell)

```powershell
cd deepfake-lbp
python -m venv .venv
.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope Process RemoteSigned
pip install -r requirements.txt
```

If you use cmd.exe instead: `.venv\Scripts\activate.bat`.

## Get the data

Kaggle: create an API token (Kaggle -> Settings -> Create New Token) and put `kaggle.json`
in `C:\Users\<you>\.kaggle\`, then:

```powershell
kaggle datasets download -d sanikatiwarekar/deep-fake-detection-dfd-entire-original-dataset -p D:\datasets\dfd --unzip
```

Check the download size on the dataset page first. Keep raw data outside this repo.

Hugging Face: inspect before downloading everything.

```python
from datasets import load_dataset
ds = load_dataset("yashduhan/DeepFakeDetection", streaming=True)
print(next(iter(ds["train"])))
```

**Confirm each dataset actually has both real and fake examples.** The Kaggle title says
"entire original dataset", which may mean real videos only.

## Pipeline

Run from the project root; each step is cached and resumable.

```powershell
python src/build_manifest.py --root D:\datasets\dfd --source kaggle_dfd --real-keywords original real --fake-keywords manipulated fake deepfake
python src/extract_frames.py
python src/crop_faces.py
python src/make_splits.py
python src/extract_lbp.py
python src/train_eval.py
```

Edit `configs/default.yaml` to change frames per video, crop size, LBP parameters (P, R,
grid), and the per-class video cap. The default cap of 50 videos per class is meant for a
first end-to-end run; set `max_videos_per_class: null` to scale up (then delete
`data/frames`, `data/crops` if you want to regenerate).

For a Hugging Face dataset, download/export its videos or images to a folder and run
`build_manifest.py` with `--source hf_dfd` and keywords matching its folder or label names.
Running it for a second source appends to the same manifest, which enables the
cross-dataset evaluation in `train_eval.py`.

## Design notes

- Splits are by video (optionally by identity via `split.group_regex`), never by frame.
- Crops are lossless PNG; JPEG re-compression would alter the texture LBP measures.
- `results/results.csv` collects AUC/EER/accuracy/F1 for within- and cross-dataset runs.
- Face detection uses OpenCV's Haar cascade for zero extra dependencies; replace it with
  MediaPipe or MTCNN if too many faces are missed.

## Next

1. Visualize LBP maps for real vs fake crops (`notebooks/`).
2. Try multi-scale LBP, color-channel LBP, different grids.
3. Add baselines (FFT/DCT features, small CNN, pretrained Xception/EfficientNet) reading
   the same `data/splits.csv`.
