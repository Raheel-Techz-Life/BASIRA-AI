# Evaluation Results — Educational Baseline Demo

**These are real results from an actual run**, `python -m src.models.train`,
2026-11-02 19:24–19:25. Raw output: `experiments/results/validation_results.json`,
`experiments/results/test_results.json`. Not from the future-risk task — see
`docs/dataset_feasibility.md`.

## Data

- Training: 5,600 images (1,400/class), Testing: 1,600 images (400/class).
- Stratified 80/20 image-level train/validation split within Training
  (4,480 train / 1,120 validation).
- Testing split held out entirely until final evaluation.

## Model comparison (validation set, n=1,120)

| Model | Accuracy | Macro F1 |
|---|---|---|
| Majority-class baseline | 0.250 | 0.100 |
| Logistic Regression | 0.679 | 0.681 |
| **Random Forest (200 trees)** | **0.886** | **0.885** |
| SVM (RBF kernel) | 0.799 | 0.799 |

Random Forest selected as best model by validation macro-F1.

## Final evaluation on held-out Testing split (n=1,600, Random Forest)

**Accuracy: 0.833 — Macro F1: 0.828**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| notumor | 0.846 | 1.000 | 0.916 |
| glioma | 0.826 | 0.627 | 0.713 |
| meningioma | 0.755 | 0.777 | 0.766 |
| pituitary | 0.903 | 0.927 | 0.915 |

## Honest read of these numbers

- All traditional-ML models clearly beat the majority-class baseline
  (0.100 macro-F1) — the 12 hand-engineered features carry real signal for
  this classification task.
- Random Forest generalizes reasonably from validation (0.885) to the truly
  held-out Testing split (0.828) — some drop, as expected, but not a
  collapse.
- **Glioma is the weak class**: 62.7% recall on Testing means over a third
  of glioma images are misclassified (mostly likely confused with
  meningioma, which is common in these datasets given overlapping texture).
  We have not performed a confusion-matrix deep-dive here due to the
  timeline — the raw confusion matrix is saved in
  `experiments/results/test_results.json` for anyone who wants to inspect it.
- `notumor` recall is a perfect 1.000 on Testing, the easiest class to
  separate given the feature set (texture/intensity features between tissue
  and no-tissue are a large, easy signal).
- **Confusion matrix breakdown** (rows = true, columns = predicted; order
  notumor/glioma/meningioma/pituitary):

  ```
                notumor  glioma  meningioma  pituitary
  notumor          400       0           0          0
  glioma            49     251          81         19
  meningioma        21      47         311         21
  pituitary          3       6          20        371
  ```

  Glioma and meningioma are mutually confused (81 glioma→meningioma, 47
  meningioma→glioma) — consistent with the literature review in
  `docs/references.md` (item 3), which found glioma/meningioma texture
  features overlap more than either does with pituitary. A secondary
  pattern: 49 of 400 glioma images were predicted `notumor`, suggesting
  some glioma slices have subtle/small lesions where the 128×128 downsample
  and our 12-feature set lose discriminative signal. `notumor` and
  `pituitary` are comparatively easy to separate.
- No calibration analysis was performed (master prompt Section 8) — the
  model's `predict_proba` output is an uncalibrated score, not a validated
  probability, and the app UI says so.
- These are detection-of-visible-tumor results. **They say nothing about
  future tumor risk prediction**, which remains unbuilt.

## CNN comparison (added later, per master prompt Phase 6)

The master prompt's own phasing says a neural network is only introduced
after a traditional-ML baseline exists and is evaluated (Section 6). That
baseline is the Random Forest above. A small CNN (`src/models/cnn.py`,
3 conv blocks + 2 FC layers, ~170K parameters) was then trained for
comparison — real run, `python -m src.models.train_cnn`, 2026-11-02,
6 epochs, ~9s/epoch on CPU. Raw output:
`experiments/results/cnn_test_results.json`,
`experiments/results/cnn_training_history.json`.

**Held-out Testing split (n=1,600):**

| Model | Accuracy | Macro F1 |
|---|---|---|
| **Random Forest (baseline)** | **0.833** | **0.828** |
| Simple CNN (6 epochs) | 0.824 | 0.820 |

| Class | RF recall | CNN recall |
|---|---|---|
| notumor | 1.000 | 0.978 |
| glioma | 0.627 | **0.718** |
| meningioma | 0.777 | 0.662 |
| pituitary | 0.927 | 0.938 |

## Data augmentation comparison (added later, per final-submission request)

A training-only augmentation step (`src/data/augmentation.py`: small
rotation ±12°, horizontal flip, brightness/contrast jitter, light Gaussian
noise) was added to `src/models/train.py` and compared honestly against
no augmentation, using the exact same validation split for both so the
comparison is fair. Augmentation is applied strictly after the
train/validation split (never to validation or Testing) to avoid leaking
near-duplicate augmented images across splits. Real run,
`python -m src.models.train`, 2026-12-02. Raw output:
`experiments/results/augmentation_comparison.json`.

| Configuration | Train images | Val Macro F1 | Val Accuracy |
|---|---|---|---|
| Without augmentation | 4,480 | **0.8852** | **0.8857** |
| With augmentation (2 extra variants/image) | 13,440 | 0.8840 | 0.8848 |

**Honest read:** augmentation did not help here — it gave a marginally
*worse* validation macro-F1 (−0.0011) despite 3x more training rows. This
makes sense in hindsight: the 12 features used here are hand-engineered
summary statistics (intensity percentiles, GLCM texture, coarse
morphology) that are already fairly invariant to small rotations and
brightness shifts, so augmenting the raw pixels mostly adds noise to
features that were already stable, rather than teaching the Random
Forest new discriminative structure the way it would for a CNN operating
on raw pixels. `src/models/train.py` picks whichever configuration
actually measured better on validation (never hardcoded) — here, that is
**without augmentation**, so the deployed model
(`models/checkpoints/tumor_classifier.joblib`) is unchanged from the
non-augmented run above. The augmentation code and comparison are kept
and documented because the comparison itself is the honest deliverable,
not a guaranteed accuracy win.

## C++ inference port (added later, per final-submission request)

A C++ re-implementation of inference (not training) was built in `cpp/`
and verified against this project's own Python outputs — see
`cpp/README.md` for the full method and honest numbers, including a real
intermittent-crash issue found and documented rather than hidden, and the
measured (not assumed) speed result: on the development machine, the
C++ build that could be verified stable (`-O0`) was slower than Python's
own pipeline, not faster, because scikit-image's GLCM computation is
itself a compiled C extension. Label-level agreement between the C++ and
Python pipelines on 60 real, randomly sampled validation images: 59/60
(98.3%).

**Honest read:** the CNN does not clearly outperform the Random Forest —
it's marginally worse overall (−0.9pp accuracy, −0.8pp macro-F1), and
trades errors around rather than reducing them: it improves glioma recall
(a real weak point of the RF) but makes meningioma recall meaningfully
worse. With only 6 epochs and no data augmentation, this is not a ceiling
on what a CNN could do on this dataset — more epochs, augmentation, or a
pretrained backbone would likely close or reverse the gap. But as actually
trained, there is no honest basis to claim the CNN is better, so **the
Random Forest remains the primary model** used by the live "Try it" demo in
`app.py`. The CNN's artifacts (`models/checkpoints/cnn_classifier.pt`,
`cnn_model_metadata.json`) are saved and the comparison is shown in the
app's Results tab, but nothing in the UI or docs claims it replaces the
baseline.
