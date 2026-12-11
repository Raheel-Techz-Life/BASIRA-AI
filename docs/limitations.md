# Limitations — Basira AI (current state)

## Research-level limitations (fundamental, not fixable by Wednesday)

1. **No future-risk model exists.** No accessible public dataset links a
   verified tumor-free baseline MRI to a verified future tumor diagnosis.
   See `docs/dataset_feasibility.md`. Everything the app shows under
   "Educational Baseline Demo" is a different task (see below).
2. **The academic title does not match the implemented work.** "Reliable
   Brain Tumor Segmentation from MRI Using Deep Learning" describes neither
   future-risk prediction (the stated research question) nor existing-tumor
   *classification* (what is actually implemented). Flagged for mentor
   discussion, not silently resolved.

## IXI normal-only anomaly detector (src/models/train_anomaly.py)

A separate, additional experiment: an IsolationForest trained **only** on
normal-brain features extracted from the public IXI dataset
(https://brain-development.org/ixi-dataset/, healthy T1 volumes, no tumor
cases at all).

**Actual training run (2026-12-11):** the IXI-T1.tar download did not fully
complete before the deadline (~80% of ~4.8GB, network-limited). Because tar
is an uncompressed, sequential format, every file written before the cutoff
is still a complete, valid volume, so training proceeded on the **465
complete subject volumes** that had already downloaded (1,392 extracted
slices) rather than waiting further — a deliberate, documented choice, not
a hidden shortcut. Sanity-checked on 60 further held-out normal IXI slices
the model never trained on: **3/60 (5%) flagged as anomalous**, in line
with the default `contamination="auto"` setting — i.e. the model isn't
degenerate (flagging everything or nothing), though this is a sanity check
on normal data only, not a validated detection rate (see point 2 below).

1. **It has never seen a tumor image.** Because IXI contains no tumor
   cases, this model cannot learn what a tumor looks like — it can only
   learn what *normal* feature values look like, then flag images whose
   features deviate from that. It is a one-class anomaly detector, not a
   tumor classifier, and the app's UI says so explicitly wherever it
   appears.
2. **Not evaluated against labeled tumor data in this environment.**
   `train_anomaly.py` includes an `evaluate_against_labeled_dataset()`
   function to score real Kaggle tumor/no-tumor images against this model
   (do tumor classes get flagged as anomalous more often than `notumor`?),
   but that requires the separately-licensed Kaggle dataset to be present
   locally, which it was not when this model was built. **Do not state an
   accuracy or detection-rate number for this model in the demo unless
   that evaluation has actually been run and you have the real numbers in
   front of you.**
3. **It reuses the exact same 12-feature extraction** as the primary
   Random Forest (`src/data/feature_extraction.py`), just fit to a
   different (normal-only) distribution — so everything in Section 4 of
   `docs/MASTER_EXPLAINER.md` about what each feature means still applies.

## Educational baseline demo limitations

1. **No patient identifiers.** The Kaggle "Brain Tumor MRI Dataset" ships as
   independent image files with no patient ID, so true patient-level
   train/test splitting (required by the master prompt for the real
   future-risk task) is not possible here. The demo uses the dataset's own
   Training/Testing split plus a stratified image-level validation split.
   If any images in this dataset are in fact multiple slices from the same
   patient, this could optimistically bias validation results. This is a
   property of the public dataset, not of our code.
2. **This classifies an already-visible tumor, not a future one.** A
   correct prediction here says nothing about whether an initially
   tumor-free scan predicts later tumor development.
3. **Feature set is intentionally small.** Intensity statistics + GLCM
   texture + simple morphology — not clinical-grade radiomics (no
   PyRadiomics), chosen for a 2-day timeline. Documented in
   `src/data/feature_extraction.py`.
4. **No calibration analysis performed** (master prompt Section 8) given
   the timeline — only accuracy, macro-F1, per-class precision/recall, and
   confusion matrix are reported. Treat any class-probability output as an
   uncalibrated model score, not a true probability.
5. **No clinical validation.** This is a software/ML-methodology
   demonstration only.

## What is genuinely tested as of this writing

- Image validation (corrupt file, wrong extension, too-small image): unit
  tested, **passing** (`tests/test_dataset.py`).
- Preprocessing determinism and normalization edge cases: unit tested,
  **passing** (`tests/test_preprocessing.py`).
- Feature extraction correctness on synthetic images: unit tested,
  **passing** (`tests/test_feature_extraction.py`).
- End-to-end training/evaluation on the real Kaggle dataset: **pending** —
  requires the dataset to be manually downloaded and placed under
  `data/raw/brain_tumor_mri/` (Kaggle requires account credentials Claude
  cannot and should not handle).
