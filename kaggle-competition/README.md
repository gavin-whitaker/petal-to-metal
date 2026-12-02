# Petals to the Metal

School machine-learning project for the Kaggle competition **[Petals to the Metal — Flower Classification on TPU](https://www.kaggle.com/c/tpu-getting-started)** (`tpu-getting-started`): classify flower photos into 104 species, scored with macro F1.

## Results

| Kaggle submission | Model | Val accuracy | Val macro F1 | Public score |
|---|---|---|---|---|
| Version 2 (dummy) | Always predict the most frequent class (iris) | 0.061 | 0.001 | 0.00110 |
| Version 4 | Frozen EfficientNetB0 + augmentation, 10 epochs | 0.850 | 0.846 | 0.83977 |
| **Version 6 (final)** | EfficientNetB0 fine-tuned (blocks 5–7) + sqrt class weights + augmentation | **0.903** | **0.897** | **0.88916** |

## Files

| File | What it is |
|---|---|
| `petal_to_metal.ipynb` | Final notebook with outputs from the Kaggle run that produced version 6 |
| `submission.csv` | Version 6 predictions (7,382 test images) |
| `final_submission.png` | Screenshot of the Kaggle submissions page |
| `kernel-metadata.json` | Settings for pushing the notebook to Kaggle (`kaggle kernels push`) |
| `requirements.txt` | Python packages for running locally |
| `data/` | Competition TFRecords (gitignored — download below) |

## Setup

Use **Python 3.12** (or 3.11); TensorFlow has no wheel for Python 3.14 yet. From this folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt jupyter kaggle
```

Kaggle API credentials: accept the [competition rules](https://www.kaggle.com/c/tpu-getting-started/rules), then Account → Settings → API → **Create New Token** and move the downloaded `kaggle.json` to `~/.kaggle/kaggle.json` (`chmod 600`).

Download the data into `data/tpu-getting-started/`:

```bash
python - <<'PY'
from pathlib import Path
import kagglehub

data_dir = Path("data") / "tpu-getting-started"
data_dir.mkdir(parents=True, exist_ok=True)
kagglehub.competition_download("tpu-getting-started", output_dir=str(data_dir))
PY
```

## Submitting to Kaggle

This is a **notebook-only** competition: a submission has to be the `submission.csv` output of a Kaggle notebook. The notebook finds the data in `/kaggle/input` on Kaggle and in `./data` locally.

```bash
kaggle kernels push -p .                                   # prints the new version number
kaggle kernels status gavinwhitaker1/petals-to-the-metal   # wait for COMPLETE
kaggle competitions submit -c tpu-getting-started -f submission.csv \
  -k gavinwhitaker1/petals-to-the-metal -v <VERSION> -m "description"
kaggle competitions submissions -c tpu-getting-started     # see the score
```

- GPUs and internet on Kaggle require a phone-verified account. Without it the notebook silently runs on CPU (~11 min per epoch instead of ~1 min).
- The ImageNet weights are attached as the private dataset `gavinwhitaker1/efficientnetb0-notop-weights`, so the notebook does not need internet.
- Teammates pushing from their own account need to change the username in `kernel-metadata.json` and the commands above. The limit is 5 submissions per day.

## Checklist

- [x] Claim the competition on the class tracking form
- [x] Milestone 1: data download, resizing (224×224 TFRecords) and scaling to [0, 1], dummy submission (0.00110)
- [x] Milestone 2: augmentation (flip, rotation, zoom, brightness), train/validation pipelines, non-dummy submission (0.83977)
- [x] Final: fine-tuning + class weights (0.88916), notebook organized like the course sample with all outputs and no errors
