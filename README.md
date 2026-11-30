# deepfake-lbp

Local Binary Pattern (LBP) texture features for detecting manipulated faces, built as a
baseline to compare against frequency-domain and CNN methods later.

Datasets:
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

check the download size on the dataset page first. keep raw data outside this repo please ty :D

Hugging Face: inspect before downloading everything.

```python
from datasets import load_dataset
ds = load_dataset("yashduhan/DeepFakeDetection", streaming=True)
print(next(iter(ds["train"])))
```

## RUNNING IT

Run from the project root; each step is cached and resumable.

```powershell
python src/build_manifest.py --root D:\datasets\dfd --source kaggle_dfd --real-keywords original real --fake-keywords manipulated fake deepfake
python src/extract_frames.py
python src/crop_faces.py
python src/make_splits.py
python src/extract_lbp.py
python src/train_eval.py
```
