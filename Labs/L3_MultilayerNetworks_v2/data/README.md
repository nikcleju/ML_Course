# Bundled data

All student data are local. No download or Python installation is needed.
The files are produced by `../prepare_data.py` and checked by `../test_data.py`.

## `wedge_2d.csv` (Part 1)

Synthetic, 200 rows: `x1`, `x2` uniform in [-3, 3], and `class`.
Class 1 lies inside the wedge `x2 < x1 + 0.3` and `x2 > -0.5*x1 - 0.8`
(two lines, so two hidden neurons are enough). Each label is flipped with
probability 0.05 (12 noisy rows), so a large network visibly overfits.
Fixed seed; regenerated bit-for-bit by `prepare_data.py`.

## `seeds_lab.csv` (Part 2, optional app)

Wheat kernel measurements, three varieties (1 = Kama, 2 = Rosa, 3 = Canadian).

| Column | Content |
|---|---|
| 1–7 | area, perimeter, compactness, kernel length, kernel width, asymmetry coefficient, groove length |
| 8 | `variety`: 1, 2 or 3 |
| 9 | `split`: 1 = training, 2 = validation, 3 = test |
| 10 | `source_row`: row number in `source/seeds.csv` |

Values are unchanged from the source. The split is stratified by variety
(training 40/40/39, validation 13/14/13, test 13/14/13), with a fixed seed.

The split seed was chosen among 16 candidates so that validation and test accuracy are
close to the average over all candidates, i.e. to avoid an unusually easy or hard
test set. This was checked with an independent NumPy reimplementation of the network, not with MATLAB.

**Source.** `source/seeds.csv` is copied unchanged from the original Lab 3 folder.
It derives from the UCI *Seeds* dataset (M. Charytanowicz, J. Niewczas, P. Kulczycki,
P. A. Kowalski, S. Łukasik, S. Żak, "Complete gradient clustering algorithm for features
analysis of X-ray images", 2010; UCI Machine Learning Repository, CC BY 4.0).
The UCI original has 210 rows (70 per variety); this copy has 199 (66/68/65)
and column names typical of a Kaggle redistribution. Which rows were removed upstream, and why, is not documented.

## `mnist_digits.mat` (Part 3)

| Variable | Size | Content |
|---|---|---|
| `XtrainDigits` | 4000 × 784 uint8 | training images, one per row |
| `ytrainDigits` | 4000 × 1 uint8 | digit 0–9 |
| `XvalDigits` | 1000 × 784 uint8 | validation images |
| `yvalDigits` | 1000 × 1 uint8 | digit 0–9 |
| `XtestDigits` | 1000 × 784 uint8 | test images |
| `ytestDigits` | 1000 × 1 uint8 | digit 0–9 |

Each row is a 28 × 28 image stored **row by row**. Pixel values 0–255, white digit on black background.

Random subsets (fixed seeds) of the 60000 training and 10000 test images: 5000 training images
are sampled, then split at random into 4000 training and 1000 validation; 1000 test images are sampled
from the test set. Drawn from
the CSV version (`MNISTdata.zip`) used in the original Lab 3 and the MATLAB File Exchange
tutorial it cites. The MAT-file is written by `prepare_data.py` with the Python standard library
(MAT v5, compressed). The CSV archive is not duplicated here: regeneration reads it from
`../L3_MultilayerNetworks/MNISTdata.zip`.

MNIST: Y. LeCun, C. Cortes, C. J. C. Burges. It is commonly redistributed under
CC BY-SA 3.0. Confirm the terms before redistributing it more widely.
