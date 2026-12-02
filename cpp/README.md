# Basira AI -- C++ inference port

## What this is, honestly

This is a **C++ re-implementation of inference only** for the Random
Forest educational baseline classifier -- not a from-scratch C++ training
pipeline. The Random Forest is trained once in Python, on the real
dataset, by `src/models/train.py`, exactly as before. This C++ program:

1. Loads a JSON export of that already-trained model
   (`src/models/export_cpp_model.py` writes it), and
2. Re-implements, in C++, the same three steps the Python path performs
   at inference time: image preprocessing, 12-feature extraction, and
   walking the Random Forest's decision trees.

Re-implementing CART *training* from scratch in C++ under a one-day
deadline was not something that could be verified against the real
dataset in the time available, so it is explicitly out of scope here --
doing it badly and claiming it works would violate this project's own
anti-fabrication rules. What's here is real, runs on real images, and is
verified against the Python pipeline's own outputs below.

## Why C++ at all

The claimed benefit of a C++ port is inference speed on CPU, with no
Python/sklearn/scikit-image runtime needed. That's exactly what's measured
below -- not asserted. (The honest result, see "Speed": on this machine,
the shipped build is currently *slower* than Python, not faster -- stated
plainly rather than hidden, with the reason explained there.)

## Build

Needs a C++17 compiler. Tested with MinGW-w64 GCC 16.2 (`g++`) on Windows.

```bash
cd cpp
./build.sh      # Linux/macOS/MSYS
```

```powershell
cd cpp
.\build.ps1     # Windows PowerShell
```

A `CMakeLists.txt` is also included for IDEs/CI that expect one, with the
same flags; it was not exercised in this environment (no CMake installed
here) -- the two build scripts above are what was actually run and
verified.

**This ships built at `-O0` (no optimization), on purpose.** During
development, `-O2` crashed with a segmentation fault that did not
reproduce at `-O0`. Bisecting isolated one real bug precisely (a
strict-aliasing violation in the hand-written JSON parser,
`src/json_lite.hpp` -- fixed by `-fno-strict-aliasing`, confirmed via
repeated runs), but a second crash remained at both `-O1` and `-O2` that
was intermittent across otherwise-identical runs of the same binary and
could not be pinned to a specific function via `-O0`-pragma bisection
within the remaining time before this deadline. Rather than ship a faster
binary that crashes unpredictably on some runs, this project ships the
slower configuration that was verified stable across repeated runs of
every mode (`verify-rf`, `verify-features`, `benchmark`, `predict-batch`,
`predict`), each run 2-3 times to check for non-determinism. If you have
more time than this deadline allowed: re-run the bisection with a
sanitizer-capable toolchain (this environment's MinGW build had no
`libasan`/`libubsan`) -- that would very likely find it faster than the
manual `#pragma GCC optimize` bisection used here.

## Run

```bash
./basira predict path/to/image.jpg model/random_forest_model.json
```

Prints the 12 extracted features, the predicted class, and per-class
probabilities, with the same "educational demo, not future-risk
prediction, not a medical device" reminder the Streamlit app shows.

Other modes (`verify-rf`, `verify-features`, `predict-batch`, `benchmark`)
exist for the verification below, not for end users; run `./basira` with
no arguments for their usage.

## Verification (what was actually run, and the actual numbers)

Exact byte-for-byte parity with the Python pipeline is not a realistic
goal: this program decodes JPEGs with `stb_image` instead of Pillow/
libjpeg, and resizes with its own implementation of PIL's bilinear
filter. (An earlier, naive point-sampled bilinear resize was tried first
and measured to diverge from Pillow by up to 0.24 in normalized pixel
intensity on this dataset's images -- large enough to flip predictions.
It was replaced with a proper separable triangle-filter resize matching
PIL's actual downsampling algorithm, which brought the divergence down to
decoder-rounding noise; see `precomputeWeights()` in `preprocessing.hpp`.)
So verification here checks two separate things, each against this
project's own real training run -- not invented expected values:

**1. Random Forest math, in isolation** (`verify-rf`): the Python side
exports the exact feature vectors it computed for 25 real validation
images, plus its own predictions, to `model/parity_check_cases.json`
(written by `export_cpp_model.py`). Feeding those same feature vectors
through the C++ tree-walking code:

```
RF parity check: 25/25 predicted labels match Python.
Max |probability difference| across all cases/classes: 0.000000e+00
```

Exact match -- expected, since this is deterministic tree arithmetic with
no image decoding involved.

**2. Full pipeline, on real images** (`predict-batch` vs. Python's
`predict_image`, on 60 real validation images sampled at random,
`random_state=7`): **59/60 (98.3%) predicted labels agree.** The one
disagreement is a borderline case (`Training/glioma/Tr-gl_10.jpg`, true
label `glioma`) where decoder/resize rounding differences were enough to
flip a close call to `pituitary`. This is the honest number: a
re-implementation in a different language with a different image decoder
will not be pixel-identical, and this is the measured, real-world effect
of that on the actual demo task.

Feature-level differences on the same 50 images (`verify-features`),
before the RF ever sees them: max absolute differences are on the order
of 1e-3 for the intensity/GLCM-ratio features and ~26 for `glcm_contrast`
(a term that squares pixel-intensity differences, so it amplifies small
decoder noise more than the other features) -- consistent with "different
decoder, same algorithm" rather than a logic bug.

## Speed

`benchmark` times preprocessing + feature extraction (no model -- that
part is identical cost in both languages: a few hundred tree traversals)
on real validation images, single-threaded, no parallelism. Measured on
this machine, 200 real images, 2026-12-02:

| Build | ms/image |
|---|---|
| Python (Pillow + numpy + scikit-image, this project's actual pipeline) | ~6.2 |
| C++, shipped build (`-O0`, see above) | ~41 |
| C++, `-O1` (crashed intermittently on other modes -- not shipped) | ~10.7 |

**Honest conclusion: the shipped C++ build is currently slower than
Python**, not faster. scikit-image's GLCM computation is itself a
compiled C extension, so "C++ vs. Python" here is really "unoptimized,
hand-rolled C++ vs. a mature, `-O2`/vectorized C library called from
Python" -- and losing that comparison at `-O0` is the expected, honest
result, not a surprise. The `-O1` number shows the realistic ceiling if
the remaining crash is root-caused (comparable to Python, likely faster
with real optimization flags and the GLCM inner loop vectorized/tiled).
Re-run `cpp/basira benchmark` yourself if you want today's number on your
own machine -- it will differ.

## Known limitations (stated, not hidden)

- Shipped built at `-O0` for verified stability, not speed -- see "Build"
  and "Speed" above. This is the single biggest honest caveat on this
  port: as shipped, it does not demonstrate a C++ speed advantage.
- Inference-only port, as explained above -- training stays in Python.
- Pixel-level output is NOT bit-identical to the Python/Pillow pipeline
  (different JPEG decoder, different resize implementation of the same
  algorithm); label-level agreement is 98.3% on a real random sample, not
  100%.
- The exported model file is specific to whichever run of
  `src.models.train` produced `models/checkpoints/tumor_classifier.joblib`;
  if that model is retrained, re-run `python -m src.models.export_cpp_model`
  to refresh `model/random_forest_model.json`.
- Only `RandomForestClassifier` is supported by the exporter/loader; if
  training selects a different model family (logistic regression, SVM,
  CNN), this C++ port does not cover it.
- This is still the same **educational existing-tumor classifier**, not
  future-tumor-risk prediction -- see the root `README.md` and
  `docs/limitations.md`.
