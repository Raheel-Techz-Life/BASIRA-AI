# Basira AI

**Illuminating Hidden Patterns in Brain MRI**

> ⚠️ Research prototype. Not a medical device. See disclaimer below.

## What this project actually is right now

This repo pursues the research question: *can quantitative features from an
initially tumor-free brain MRI help estimate the risk of a future brain
tumor diagnosis?*

**That model has not been built**, because no accessible public dataset
currently links a verified tumor-free baseline MRI to a verified future
tumor diagnosis. Full investigation: [`docs/dataset_feasibility.md`](docs/dataset_feasibility.md).

What *is* implemented and working:

- A real MRI ingestion pipeline: file validation → preprocessing → feature
  extraction, generic enough to plug into a true longitudinal dataset later.
- An **Educational Baseline Demo**: a traditional-ML classifier (Logistic
  Regression / Random Forest / SVM, compared against a majority-class
  baseline) that classifies a *currently visible* tumor type
  (glioma / meningioma / pituitary / no_tumor) on the public Kaggle
  "Brain Tumor MRI Dataset". This is explicitly **not** future-risk
  prediction — it proves the pipeline mechanics on real, verifiable labels.
- A Streamlit interface exposing both the pipeline and the baseline demo,
  with disclaimers that keep the two tasks clearly separated.

See [`docs/limitations.md`](docs/limitations.md) for the full, honest list
of what is and isn't validated.

## Setup (Windows)

> Note: this folder is still named `CerebroNoor-AI` on disk (the project was
> renamed to Basira AI after the folder and Python venv were created;
> renaming the folder would break the venv's Windows launcher scripts,
> which embed absolute paths). The app, docs, and all branding say
> "Basira AI" — only the folder path is the old name.

```bash
cd CerebroNoor-AI
C:\Python313\python.exe -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

The committed classifier was serialized with scikit-learn 1.9.1, so that
version is pinned in `requirements.txt`. Keep it aligned with the model
artifacts; retrain and commit matching artifacts before changing the pin.

## Get the dataset (required for the educational demo)

1. Download **Brain Tumor MRI Dataset** (masoudnickparvar) from Kaggle:
   https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
2. Unzip it so you end up with:
   ```
   data/raw/brain_tumor_mri/Training/{glioma,meningioma,notumor,pituitary}/
   data/raw/brain_tumor_mri/Testing/{glioma,meningioma,notumor,pituitary}/
   ```

## Run the tests

```bash
.\venv\Scripts\python.exe -m pytest -v
```

## Train the educational baseline classifier

```bash
.\venv\Scripts\python.exe -m src.models.train
```

This builds manifests, extracts features (with training-only data
augmentation -- see below), and trains/compares majority-baseline,
logistic regression, random forest, and SVM, each both with and without
augmentation, saving whichever configuration actually measured better on
validation to `models/checkpoints/`. Results are saved to
`experiments/results/`. Pass `--no-augment` to disable augmentation
entirely (the original, pre-augmentation behaviour).

## Data augmentation

`src/data/augmentation.py` applies small rotations (±12°), horizontal
flips, brightness/contrast jitter, and light Gaussian noise -- to
training images only, applied strictly after the train/validation split
so augmented near-duplicates can never leak into evaluation. See
[`docs/evaluation.md`](docs/evaluation.md) ("Data augmentation
comparison") for the real, measured effect: on this dataset's 12
hand-engineered features, augmentation did not improve validation
macro-F1, so the shipped model does not use it -- an honest result, not
a forced win.

## C++ inference port

[`cpp/`](cpp/README.md) re-implements inference (preprocessing, feature
extraction, Random Forest prediction -- not training) in C++17, exported
from the trained Python model. Verified against this project's own real
outputs: exact match on Random Forest tree-walking math, 98.3% label
agreement with Python on real validation images end-to-end. See
[`cpp/README.md`](cpp/README.md) for the full, honest method, including
two real bugs found and fixed during development and a measured (not
assumed) speed comparison.

```bash
cd cpp
./build.sh                 # or .\build.ps1 on Windows PowerShell
./basira predict path/to/image.jpg model/random_forest_model.json
```

## Optional: train the CNN comparison model

```bash
.\venv\Scripts\python.exe -m pip install -r requirements-cnn.txt
.\venv\Scripts\python.exe -m src.models.train_cnn
```

Trains a small CNN on the same split as the Random Forest baseline and
saves a head-to-head comparison to `experiments/results/cnn_test_results.json`
(see `docs/evaluation.md`). The live demo still uses the Random Forest —
the CNN did not outperform it in testing, so swapping it in would not be
honest. This is optional, not required to run the app, and kept in a
separate `requirements-cnn.txt` (PyTorch, ~130MB) so the deployed app's
install stays fast — `app.py` never imports torch.

## Run the web app

```bash
.\venv\Scripts\streamlit.exe run app.py
```

Optional: to enable the administrator-only experiment-summary export, set a
password via an environment variable before launching (no password is
hardcoded in the code):

```powershell
$env:BASIRA_ADMIN_PASSWORD = "choose-your-own-password"
.\venv\Scripts\streamlit.exe run app.py
```

Without this variable set, the app runs normally — the admin export section
is simply unavailable, and the full upload → predict demo still works.

## Deploying (Streamlit Community Cloud)

This is a long-running Streamlit server, not a serverless function — it
cannot run on Vercel (confirmed and reverted during this project). The
dataset is intentionally excluded (Kaggle licensing), so the trained
model (`models/checkpoints/*.joblib`) is committed to the repo so a fresh
deployment can serve predictions without retraining.

1. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub.
2. **New app** → repo `Raheel-Techz-Life/BASIRA-AI`, branch `main`, main
   file path `app.py`. Use Python 3.12, as pinned via `.python-version`;
   the committed classifier requires scikit-learn 1.9.1.
3. Deploy — it installs from `requirements.txt` only (lean, no PyTorch).
4. Optional: to enable the admin export panel, add
   `BASIRA_ADMIN_PASSWORD` as a secret under **Settings → Secrets**.

**Before sharing the link:** the repo is public, which means the trained
model and all docs are public too. Fine for an academic demo — just be
aware of it, and switch the GitHub repo to private first if you'd rather not.

## Project structure

See `docs/architecture.md` (and the master prompt) for the full intended
structure. Only the pieces described above are implemented so far.

## Disclaimer

> Basira AI is an experimental research prototype. Its outputs are not
> a medical diagnosis, do not establish that a tumor will develop, and must
> not be used as the sole basis for clinical decisions. Independent clinical
> validation is required.
