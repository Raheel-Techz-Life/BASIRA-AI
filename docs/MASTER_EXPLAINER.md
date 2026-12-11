# Basira AI — Master Explainer (read this before the demo)

**Purpose of this document:** your guide said the project "looks AI
generated" — meaning it looks like nobody on the team can explain *why*
any of it works. This document exists so that is no longer true. It
walks through every real design decision in this project — what we built,
what algorithm does what, why we picked it over the alternatives, and the
actual math underneath — in enough depth that any team member can answer
a follow-up question in the demo without freezing.

Read it in order. Section 1 is the 2-minute version (memorize this).
Sections 2 onward go deep, one topic at a time. Nothing in this document
is invented — every number is from a real run of this project's own code,
every file path points at real code you can open and read right now.

---

## 1. The 2-minute version (say this if asked "what does your project do")

> "Basira AI investigates whether quantitative features from a brain MRI
> can flag a tumor. The *original* research question — predicting a
> *future* tumor from a scan that currently looks normal — turned out to
> have no usable public dataset: nobody publishes a dataset that links a
> verified tumor-free scan today to a verified tumor diagnosis years
> later. We proved that by actually searching (`docs/dataset_feasibility.md`),
> not by assuming it. So instead we built and fully validated an
> **Educational Baseline Demo**: a traditional machine-learning pipeline
> that takes an MRI slice, extracts 12 quantitative features (intensity
> statistics, texture, and shape), and classifies it into one of four
> classes — glioma, meningioma, pituitary tumor, or no tumor — using a
> Random Forest. It's trained and evaluated on a real public Kaggle
> dataset of 7,200 labeled MRI images, gets 83.3% accuracy / 0.828 macro-F1
> on a held-out test set we never touched during training, and we report
> its weaknesses honestly rather than hiding them (it confuses glioma and
> meningioma most often — we show you exactly how often, with the real
> confusion matrix)."

That's it. Everything below explains *why* each piece of that paragraph
is true and how it works.

---

## 2. The most important thing to get right: what this project is NOT

This is the single most important section for the demo, because this is
almost certainly what a sharp question will probe.

**This project does NOT predict future tumor risk.** Read that twice,
because the submitted project title — *"Reliable Brain Tumor Segmentation
from MRI Using Deep Learning"* — matches neither the original research
question (future-risk prediction) nor what we actually built (current-
tumor *classification*, not segmentation). This mismatch is real and we
are not hiding it (see `docs/limitations.md`, item 2). If your guide or an
examiner raises this, the honest answer is:

> "You're right, there's a naming mismatch between the formal title and
> the implemented system. We investigated the original future-risk
> question first — the title's premise — and found no dataset exists to
> build it responsibly. Rather than fabricate results against a task we
> can't actually validate, we built and thoroughly validated a related,
> provable task instead, and documented the gap rather than quietly
> papering over it. That gap is itself something we can discuss — it's
> a methodology lesson about dataset feasibility audits, which is exactly
> what `docs/dataset_feasibility.md` is."

This is a **strength**, not a weakness, if you present it as "we did a
feasibility audit before building, and were honest about what we found" —
that is literally what real research methodology looks like. Hiding it
and hoping nobody asks is what looks bad.

**"Segmentation" is also not quite what we do.** Segmentation means
drawing a pixel-level boundary around the tumor region. We do not do
that. What Otsu thresholding does in our pipeline (Section 5) is a much
coarser operation: separate brain tissue from black background, not
tumor from healthy tissue. The actual tumor/no-tumor decision is made by
the Random Forest on the *whole-image* feature vector, not on a
segmented tumor region. If asked "show me the segmentation," the honest
answer is: "we don't segment the tumor itself — we classify the whole
slice using texture and intensity statistics; the only threshold-based
step separates skull/background from brain tissue, for a shape feature."

---

## 3. The whole pipeline, step by step, with file references

```
Upload image → Validate → Preprocess → Extract 12 features → Scale → Random Forest → Predicted class + probabilities
```

| Step | File | What it actually does |
|---|---|---|
| 1. Validate | `src/data/dataset.py` | Opens the file, checks it's a real image (not corrupted), checks minimum size. Rejects bad files instead of crashing later. |
| 2. Preprocess | `src/data/preprocessing.py` | Converts to grayscale, resizes to 128×128, and **min-max normalizes** pixel intensities to the range [0, 1] per image. |
| 3. Extract features | `src/data/feature_extraction.py` | Turns the 128×128 image (16,384 numbers) into just **12 numbers** — see Section 4. |
| 4. Scale | `sklearn.preprocessing.StandardScaler`, fit in `src/models/train.py` | Rescales each of the 12 features to mean 0, standard deviation 1, using statistics computed **only from the training set** (never from validation/test — that would be data leakage). |
| 5. Classify | `src/models/train.py` → `models/checkpoints/tumor_classifier.joblib` | A trained Random Forest (200 trees) takes the 12 scaled numbers and outputs a class + a probability for each of the 4 classes. |

The exact same functions run at training time and at prediction time
(`src/models/predict.py` calls the identical `preprocess_image` /
`extract_features` used in `train.py`) — this matters because if training
and inference preprocessed images even slightly differently, the model
would silently perform worse in the real app than in evaluation, and
nobody would know why. Keeping one shared code path for both rules that
bug class out entirely.

---

## 4. The 12 features, explained one at a time

Why only 12 numbers instead of feeding the Random Forest the raw
16,384-pixel image? Because Random Forests split on individual features
one at a time; they don't understand spatial structure (which pixel is
next to which). Feeding it raw pixels would mean 16,384 nearly-meaningless
individual-pixel splits. Feeding it **hand-engineered, meaningful**
numbers — each one summarizing something a radiologist would actually look
at — lets a relatively simple, fast, interpretable model do real work. A
Convolutional Neural Network is the alternative that *can* use raw pixels
directly (Section 8 covers why we still didn't let it win).

### 4a. Intensity features (5 numbers)
`intensity_mean`, `intensity_std`, `intensity_p10`, `intensity_p50`
(median), `intensity_p90` — the mean, spread, and three percentiles of
every pixel's brightness in the normalized image. A large tumor mass
often shifts the overall brightness distribution of the slice relative
to normal tissue (edema, necrosis, or calcification regions read as
distinctly brighter or darker on MRI). This is the cheapest, crudest
signal in the feature set — it's also, perhaps surprisingly, often a
useful one (see Section 7's confusion-matrix discussion: the easiest
class, `notumor`, gets perfect recall partly because of a simple
intensity-distribution difference).

### 4b. GLCM texture features (4 numbers)
GLCM = **Gray-Level Co-occurrence Matrix**. This is the one most people
can't explain off the top of their head, so study this part closely.

**What it measures:** not individual pixel brightness, but how pairs of
*neighboring* pixel intensities co-occur — i.e., texture. A smooth, flat
region (like healthy white matter) has neighboring pixels with very
similar brightness. A heterogeneous, irregular region (tumor tissue
mixed with edema, necrosis, blood) has neighboring pixels whose
brightness differs a lot more unpredictably, in a specific statistical
pattern.

**How it's actually computed** (`src/data/feature_extraction.py`,
replicated faithfully in `cpp/src/feature_extraction.hpp` — see that
file for the from-scratch loop version if you want to trace every step):

1. Quantize the image to 256 gray levels (standard 8-bit: 0–255).
2. Build a 256×256 matrix `P`, where `P[i][j]` counts how many times a
   pixel with gray level `i` has its immediate right-hand neighbor (one
   pixel over, same row — "distance 1, angle 0°") at gray level `j`.
3. Make it symmetric (`P += Pᵀ`) and normalize so all entries sum to 1 —
   now `P[i][j]` is literally "the probability that two horizontally
   adjacent pixels have gray levels `i` and `j`."
4. Compute four summary statistics from that probability matrix:

| Feature | Formula | What it means |
|---|---|---|
| **Contrast** | Σ P(i,j)·(i−j)² | High when neighboring pixels often differ a lot in brightness → busy/irregular texture. Squares the difference, so it's extra-sensitive to big jumps. |
| **Homogeneity** | Σ P(i,j) / (1+(i−j)²) | The opposite emphasis — high when neighboring pixels are usually *similar*. Smooth tissue scores high; irregular tissue scores low. |
| **Energy** | √(Σ P(i,j)²) | High when a few specific (i,j) pairs dominate (an orderly, repetitive, uniform texture); low when many different pairs occur about equally often (a disordered texture). Also called "uniformity." |
| **Correlation** | Σ P(i,j)·(i−μᵢ)(j−μⱼ) / (σᵢσⱼ) | How *linearly predictable* one pixel's brightness is from its neighbor's. Near 1 for smoothly-varying regions, lower when brightness jumps around less predictably. |

If you only remember one sentence: **contrast and homogeneity are
opposite views of the same thing (how different neighboring pixels are),
energy measures how "patterned vs. chaotic" the texture is, and
correlation measures how linearly predictable neighboring pixels are
from each other.** Tumor tissue tends to disrupt the normally smooth
texture of brain parenchyma, so these four numbers, together, carry real
signal — which is exactly what the Results tab's **feature importance
chart** in the app confirms: GLCM features are not the single strongest
predictor family, but they are not negligible either.

### 4c. Shape / morphology features (3 numbers)
`foreground_area_fraction`, `centroid_offset_x`, `centroid_offset_y` —
these come from **Otsu thresholding** (full explanation in Section 5),
which separates brain tissue (foreground) from black background. The
fraction of the image that is "foreground" and how far its center of
mass sits from the image's geometric center are both coarse proxies for
mass effect / asymmetry — a large mass can genuinely shift brain tissue
off-center. These are deliberately simple, cheap-to-compute, and
cheap-to-sanity-check-by-eye features — not clinical-grade radiomics
(we don't use PyRadiomics; see `docs/limitations.md` item 3) — chosen
because the deadline didn't allow building and validating a heavier
feature-extraction library from scratch.

---

## 5. Otsu thresholding, in full detail (the "segmentation" question)

This is explicitly one of the references in `docs/references.md` and
the thing most likely to get a direct "explain this" question, so this
section is deliberately the most detailed in the whole document.

### 5a. The problem Otsu solves
Given a grayscale image, automatically pick **one brightness threshold**
that best separates it into two groups — "dark" and "bright" — with no
manual tuning and no training data. In our pipeline, that's background
(near-black, outside the skull) versus brain tissue (brighter).

### 5b. The key assumption
Otsu assumes the image's brightness **histogram is roughly bimodal** —
two humps, one for background, one for foreground, with a valley between
them. For a normalized MRI slice where the skull/background is black and
the brain fills much of the frame, this is usually a fair assumption.
**It would be a bad assumption for separating tumor from healthy brain
tissue**, because both are brain tissue with heavily overlapping
intensity ranges — which is exactly why we only ever use Otsu for the
coarse brain-vs-background split, never as the tumor detector itself.

### 5c. The algorithm, step by step
1. Build a histogram of pixel intensities: for 256 bins, count how many
   pixels fall into each brightness bin. Call bin `i`'s count `countᵢ`
   and its center brightness value `binᵢ`.
2. For **every possible threshold `t`** (every bin boundary, 255 of
   them), imagine splitting the image into "below `t`" (class 1) and
   "above `t`" (class 2). Compute:
   - `weight1(t)` = fraction of all pixels in class 1 (cumulative sum of
     counts up to `t`).
   - `weight2(t)` = fraction of all pixels in class 2 (the rest).
   - `mean1(t)` = average brightness of class-1 pixels.
   - `mean2(t)` = average brightness of class-2 pixels.
3. Compute the **between-class variance** at that threshold:
   ```
   variance(t) = weight1(t) · weight2(t) · (mean1(t) − mean2(t))²
   ```
   Intuitively: this is large when (a) both classes contain a meaningful
   chunk of pixels (neither `weight` is near zero), **and** (b) the two
   classes' average brightness are far apart. A threshold that puts
   almost no pixels in one class, or that splits the histogram in the
   middle of a single hump (so both halves have nearly the same average
   brightness), scores low.
4. **Pick the threshold `t` that maximizes `variance(t)`.** That's the
   whole algorithm — it's an exhaustive search over at most 255 candidate
   thresholds, each one a handful of arithmetic operations using running
   cumulative sums, so it's extremely fast: O(L) where L=256 gray levels,
   after an O(n) pass to build the histogram from the n pixels. No
   iteration, no gradient descent, no training data required.

### 5d. Tiny worked numeric example (so you can walk through it live if asked)
Imagine a toy 1-pixel-wide world with these 6 pixel brightness values:
`[10, 12, 11, 200, 210, 205]` (three dark "background" pixels, three
bright "foreground" pixels). Try threshold `t = 100`:
- Class 1 (≤100): `{10, 12, 11}` → weight1 = 3/6 = 0.5, mean1 = 11
- Class 2 (>100): `{200, 210, 205}` → weight2 = 3/6 = 0.5, mean2 = 205
- `variance(100) = 0.5 × 0.5 × (11 − 205)² = 0.25 × 37,636 ≈ 9,409`

Now try a bad threshold, `t = 11` (splits inside the dark cluster):
- Class 1 (≤11): `{10, 11}` → weight1 = 2/6 ≈ 0.33, mean1 = 10.5
- Class 2 (>11): `{12, 200, 210, 205}` → weight2 ≈ 0.67, mean2 ≈ 156.75
- `variance(11) ≈ 0.33 × 0.67 × (10.5 − 156.75)² ≈ 0.22 × 21,390 ≈ 4,750`

`t = 100` wins by a wide margin (9,409 vs. 4,750) — correctly landing in
the gap between the two clusters, exactly as intended. Otsu's algorithm
tries every candidate `t` this way and keeps the best one.

### 5e. Where this lives in the code
Python: `skimage.filters.threshold_otsu`, called from
`src/data/feature_extraction.py`. C++: hand-written from scratch
(because we couldn't depend on scikit-image there) in
`cpp/src/feature_extraction.hpp`, function `thresholdOtsu()` — read that
function if you want to see every step above as literal, runnable code
with no library doing it for you.

---

## 6. Why Random Forest (and not just "because it's popular")

### 6a. What a Random Forest actually is
A single decision tree asks a sequence of yes/no questions about the
features ("is `glcm_contrast` > 350? if yes, is `intensity_mean` >
0.2?...") until it reaches a leaf holding a class prediction. One tree,
grown deep, tends to overfit — it memorizes quirks of the exact training
images it saw. A **Random Forest** fixes this by training many trees
(**200**, in `src/models/train.py`) that each only see:
- a random **bootstrap sample** of the training images (sampled with
  replacement — some images repeated, some left out, for each tree), and
- a random **subset of features** considered at each split (so not every
  tree leans on the same 2–3 "easy" features).

Each tree ends up different and individually mediocre; averaging their
votes (`predict_proba` = fraction of the 200 trees voting for each
class) cancels out each tree's individual overfitting quirks and
produces a much more reliable, stable prediction. This is the literal
algorithm re-implemented from scratch in `cpp/src/random_forest.hpp` —
walk one tree to a leaf, read that leaf's per-class vote counts, repeat
for all 200 trees, average. Nothing more exotic is happening.

### 6b. Why it won here, concretely (real numbers, from `docs/evaluation.md`)

| Model | Validation accuracy | Validation macro-F1 |
|---|---|---|
| Majority-class baseline (always guess the most common class) | 25.0% | 0.100 |
| Logistic Regression | 67.9% | 0.681 |
| **Random Forest (200 trees)** | **88.6%** | **0.885** |
| SVM (RBF kernel) | 79.9% | 0.799 |

We didn't *assume* Random Forest would win — `train.py` trains **all
four** of these on the identical data split and picks whichever scores
best on validation. It happened to be Random Forest, by a clear margin.
Why, mechanically: our 12 features interact nonlinearly (e.g., "high
GLCM contrast *combined with* low intensity mean" might mean something
different from either alone) — tree-based models naturally capture that
kind of interaction through sequential splits, while Logistic Regression
assumes a single linear boundary and underperforms here. SVM with an RBF
kernel can also capture nonlinearity but needs more careful tuning to
match a Random Forest's out-of-the-box robustness on a feature set this
small (12 dimensions) — and, measured honestly, it just didn't.

### 6c. Why not a CNN, also with real numbers
We *did* actually build and train a small CNN (`src/models/cnn.py`, 3
convolutional blocks, ~170K parameters, 6 epochs) as an honest
comparison point (master-prompt-mandated: traditional ML first, deep
learning only as an addon once a baseline exists). Real result,
held-out test set:

| Model | Accuracy | Macro F1 |
|---|---|---|
| Random Forest (baseline) | 83.3% | 0.828 |
| Simple CNN (6 epochs) | 82.4% | 0.820 |

The CNN did **not** beat the Random Forest. This is not a surprising
result once you think about *why*: CNNs are data-hungry and need many
epochs/augmentation/a bigger architecture to outperform a strong
hand-engineered-feature baseline, especially on a training set of only
~4,480 images. With more epochs or a pretrained backbone the CNN could
plausibly close or reverse this gap — but **we report what we actually
measured**, not what a bigger model theoretically could do. The Random
Forest stays the primary/deployed model because that's what the real
numbers say to do.

---

## 7. Evaluation: train/validation/test split, and the honest weak spots

### 7a. The split, and why it's structured this way
- Kaggle's own **Training** folder (5,600 images) is split 80/20 into
  our **train** (4,480) and **validation** (1,120) sets — stratified by
  class, so each class is proportionally represented in both. This
  validation set is what we use to *pick* which model wins (Section 6b).
- Kaggle's own **Testing** folder (1,600 images, 400/class) is **never
  touched** until the very end — the single, final, honest measurement
  of how the chosen model generalizes to images it has never influenced
  in any way (not even via model-selection decisions). This is why our
  headline number (83.3% / 0.828) is slightly lower than the validation
  number (88.6% / 0.885) that was used to pick the model — a validation
  number is always a little optimistic because you used it to choose;
  the held-out test number is the trustworthy one. We report both,
  on purpose, rather than only publishing whichever number looks better.

### 7b. Known, stated limitation: no patient-level split
The Kaggle dataset ships as independent image files with **no patient
ID**. If the same patient contributed multiple slices to both train and
test (we cannot check — the information isn't provided), the test score
could be optimistically biased. We say this plainly in
`docs/limitations.md` rather than pretending our test split is perfectly
clean. If asked "how do you know there's no leakage," the honest answer
is "we don't, fully — this is a known, disclosed limitation of this
public dataset, not something our code could have prevented."

### 7c. The real confusion matrix (memorize this part — it's a favorite follow-up)
```
              notumor  glioma  meningioma  pituitary
notumor          400       0           0          0
glioma            49     251          81         19
meningioma        21      47         311         21
pituitary          3       6          20        371
```
Rows = true label, columns = predicted label. Read it as: "of all the
true glioma images (row), how many did we predict as each class
(column)?"

- **`notumor` is perfectly separated** (400/400 recall) — the easiest
  class, because "no tumor" differs from all three tumor types on
  intensity/texture in a fairly consistent way.
- **Glioma and meningioma are mutually confused** — 81 true gliomas
  predicted as meningioma, 47 true meningiomas predicted as glioma. This
  is the model's single biggest weakness, and it matches the literature
  (`docs/references.md`, item 3): these two tumor types have genuinely
  overlapping texture signatures in MRI, which is a real, explainable
  reason, not a mysterious bug.
- A smaller pattern: 49 true glioma slices predicted `notumor` —
  suggesting some glioma cases are subtle/small enough that, after
  downsizing to 128×128 and summarizing into 12 numbers, the signal gets
  lost. This is an honest resolution/feature-richness limitation, not
  something to hide.

If your guide asks "what's the weakest part of your model," **this is
the correct, confident, specific answer** — not "I don't know" and not
a vague "it's not perfect."

---

## 8. Language choice: why Python for the pipeline, why C++ only for inference, why not Java

This section directly answers "why this language and not C++ or Java,"
with actual algorithmic-complexity reasoning, not just preference.

### 8a. The complexity-theory answer (the part people usually get wrong)
**Big-O time/space complexity is a property of the *algorithm*, not the
programming language.** Otsu's threshold search is O(n + L) whether you
write it in Python, C++, or Java — same asymptotic class, every time. So
"why Python and not C++" is never actually a complexity-class question —
it's a **constant-factor and development-velocity** question. Get this
distinction right in the demo; conflating "Big-O" with "which language is
faster" is the kind of mistake that makes an answer sound memorized
rather than understood.

### 8b. Why Python for the actual ML pipeline
- The heavy numeric work (array math in `numpy`, the Random Forest's
  tree-building in `scikit-learn`, GLCM computation in `scikit-image`)
  is **not actually running as interpreted Python** — those libraries'
  inner loops are compiled C/Cython, the same category of code you'd
  hand-write in C++. Python code calls into them; it doesn't replace
  them. So the performance-critical 99% of the work already runs at
  near-C speed regardless of which "top-level" language orchestrates it.
- What Python *does* cost you is per-call interpreter overhead and
  dynamic-typing checks on the thin orchestration layer around those
  calls — negligible when each call does real work on a 128×128 image,
  and massively outweighed by the practical benefit: writing, debugging,
  and re-running an experiment (new feature, new model, new metric) in
  Python takes a fraction of the code and iteration time it would in
  hand-written C++, which matters enormously on a hard deadline with
  many model/feature iterations.
- The entire machine-learning ecosystem this project depends on
  (scikit-learn's trained-model format, PyTorch) is Python-native. A
  Java or C++ "from scratch" pipeline would mean re-implementing
  CART tree training and/or CNN backpropagation by hand, which is both
  far more error-prone to get right and far slower to validate under a
  deadline — not a reasonable trade for an academic project needing
  verified, trustworthy results, not just working code.

### 8c. Why we *also* built a C++ inference port — and the honest result
Once the algorithm is **fixed** (no longer iterating/experimenting), a
compiled language can remove the orchestration-layer overhead Python
still has, which matters for deployment scenarios doing *many* repeated
predictions (e.g., batch-scoring thousands of images, or running on a
resource-constrained device with no Python runtime available). So
`cpp/` re-implements **inference only** (preprocessing, feature
extraction, Random Forest tree-walking) in C++17, loading the
already-trained model exported from Python.

**The honestly reported result, not the assumed one:** measured on the
same machine, the shipped C++ build was **slower** than Python (~41 ms
vs. ~6 ms per image) — see `cpp/README.md`. Why: scikit-image's GLCM
computation (the single most expensive feature) is *itself* a compiled C
extension already, so Python calling it is not actually "Python speed" —
it's C speed with a thin Python wrapper. Our hand-rolled C++ GLCM loops,
built in a hurry and shipped unoptimized (`-O0`, for a documented
stability reason — a real, intermittent `-O1`/`-O2` crash we found and
chose not to ship unresolved; see `cpp/README.md`'s "Build" section) lost
that particular race. **This is a genuinely useful thing to say in the
demo**: it shows you understand that "C++ is faster than Python" is not
a blanket truth — it depends on whether the Python code in question is
*actually* a thin wrapper around compiled C, which ours mostly is.

### 8d. Why not Java
- No equivalent to numpy/scikit-learn/scikit-image with the same
  maturity, breadth, and direct interoperability with the exact trained
  model artifacts (`.joblib` files) this project produces — using Java
  would mean exporting the model to a different format and losing
  direct access to scikit-learn's own tooling (feature importances,
  `predict_proba`, metrics).
  - JVM startup/JIT warm-up overhead is a poor fit for a CLI tool meant
  to score single images quickly and exit (relevant to the same
  deployment scenario C++ targets) — the JVM needs a "warm" long-running
  process to amortize that cost, while our C++ binary and Python script
  both start and finish fast.
- Neither more "safety" nor more performance was actually needed here
  over C++ for the inference port's scope, so Java added verbosity
  without buying back anything concrete.

---

## 9. Data augmentation — what we tried, and the honest negative result

`src/data/augmentation.py` applies small rotations (±12°), horizontal
flips, brightness/contrast jitter, and light Gaussian noise — **to
training images only**, applied strictly *after* the train/validation
split (so an augmented near-duplicate of a training image can never leak
into the validation set and inflate the score). `train.py` trains every
model both with and without augmentation and automatically keeps
whichever one actually measured better on validation.

**Real result** (`experiments/results/augmentation_comparison.json`):

| Configuration | Training images | Validation macro-F1 |
|---|---|---|
| Without augmentation | 4,480 | **0.8852** |
| With augmentation (3× images) | 13,440 | 0.8840 |

Augmentation made things **very slightly worse**, despite tripling the
training data. If asked why, the honest, non-obvious answer is: our 12
features are hand-engineered *summary statistics* (percentiles, texture
ratios, coarse shape) that are already fairly **invariant** to small
rotations and brightness shifts — a slightly rotated or brighter image
produces nearly the same 12 numbers. So augmentation mostly added
training noise to features that were already stable, instead of teaching
the model new discriminative structure (which is the mechanism by which
augmentation genuinely helps a CNN operating on raw, un-summarized
pixels — a useful, specific contrast to draw if you're asked "doesn't
augmentation always help?"). The deployed model uses the
**non-augmented** configuration, because that's what the real comparison
says to use.

---

## 10. What's deliberately not built, and why that's honest, not lazy

From `docs/limitations.md` — have these ready, don't let them be a
surprise in Q&A:

1. **No future-tumor-risk model** — no dataset exists linking a
   verified tumor-free baseline scan to a verified later diagnosis. We
   searched for one (`docs/dataset_feasibility.md`) before deciding not
   to build it, rather than assuming one existed.
2. **No true patient-level split** — the public dataset provides no
   patient IDs (Section 7b).
3. **No clinical-grade radiomics feature set** — 12 features, not the
   hundreds a tool like PyRadiomics would compute; a deliberate scope
   decision under deadline, documented as such.
4. **No probability calibration analysis** — `predict_proba` outputs are
   model confidence scores, not statistically validated probabilities.
5. **No clinical validation whatsoever** — this is a software/ML
   methodology demonstration, explicitly not a medical device, and the
   app says so on every screen.

Presenting this list proactively, before you're asked, is itself part of
convincing an examiner the work is understood rather than generated.

---

## 11. Quick reference: file map

| What | Where |
|---|---|
| Image validation | `src/data/dataset.py` |
| Preprocessing (grayscale, resize, normalize) | `src/data/preprocessing.py` |
| 12-feature extraction (intensity, GLCM, Otsu/shape) | `src/data/feature_extraction.py` |
| Training-only augmentation | `src/data/augmentation.py` |
| Model training/selection (RF, LR, SVM, baseline) | `src/models/train.py` |
| CNN comparison model | `src/models/cnn.py`, `src/models/train_cnn.py` |
| Inference (same preprocessing as training) | `src/models/predict.py` |
| Evaluation metrics | `src/evaluation/metrics.py` |
| Streamlit app | `app.py` |
| C++ inference port (from-scratch Otsu/GLCM/RF) | `cpp/src/*.hpp`, `cpp/src/main.cpp` |
| Real evaluation numbers | `docs/evaluation.md`, `experiments/results/*.json` |
| Dataset feasibility investigation | `docs/dataset_feasibility.md` |
| Full honest limitations list | `docs/limitations.md` |
| Verified research references | `docs/references.md` |

**Before the demo:** open three or four of these files for real, on your
own machine, and read the actual code/numbers once. This document
explains them; it is not a substitute for having looked at them
yourself.
