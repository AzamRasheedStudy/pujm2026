# pujm2026

Code and derived data for the paper

> M. A. Rasheed, *Stability and Perturbation Bounds for Generalized Conformable Fractional Mask Operators with Application to Feature Extraction in H&E Histopathology Images* (2026, manuscript under review).

The repository holds everything needed to repeat the numerical checks and the image experiments: the mask implementation, the data preparation, the evaluation pipeline, the patient-wise fold assignments, the estimated stain matrices and the outputs of the run reported in the paper. The histology images themselves are not included (see [Data](#data)).

## Contents

| Folder | What it holds |
| --- | --- |
| `02_P2_formulation/` | `p2_checks.py`: numerical checks of the operator's definition and of the discrete mask (zero sum, closed-form ℓ¹ norm). |
| `03_P3_proofs/` | `p3_checks.py`: numerical checks of the constants that appear in the proofs. |
| `04_P4_prototype/` | `fracmask.py`, the mask and operator implementation used everywhere else; scripts for the identity and bound checks, the edge-shift and stain-drift experiments and the figures; unit tests; their results in `results/` and `figures/`. |
| `05_P5_data/` | Loaders and checks for BreakHis and PatchCamelyon, Macenko stain estimation (`stain.py`), the preparation script `p5_prepare.py`, tests, and the outputs listed below. |
| `06_P6_evaluation/` | Feature extraction for every method and configuration, nested patient-wise cross-validation, statistical tests, the perturbation (robustness) experiment and the report; Windows batch files used for the run; the run logs; all outputs. |
| `get_data_and_run.bat` | Windows one-click script: downloads both datasets into `data/` and runs P5 and P6. |

### Fold assignments and stain matrices

| File | Content |
| --- | --- |
| `05_P5_data/outputs/breakhis_folds.csv` | One row per BreakHis patient: label, tumour type, number of images, outer cross-validation fold (0–4) and the train/test role in each of the five repeated hold-out splits. Folds are patient-wise, so no patient appears in both training and test data. |
| `05_P5_data/outputs/breakhis_fold_summary.csv` | Patients, images and class balance per fold. |
| `05_P5_data/outputs/breakhis_stain_per_patient.csv` | Macenko hematoxylin and eosin vectors (RGB optical-density unit vectors) for each patient, their angles to the Ruifrok–Johnston reference vectors, and the pixel counts used. |
| `05_P5_data/outputs/breakhis_stain_per_fold.csv` | Stain vectors estimated from the training patients of each fold. |
| `05_P5_data/outputs/pcam_stain_per_slide.csv` | Stain vectors for each PatchCamelyon source slide. |
| `05_P5_data/outputs/pcam_subset.csv` | The PatchCamelyon patches used (split, index in the HDF5 file, label, source slide). |
| `05_P5_data/outputs/breakhis_manifest.csv` | Every BreakHis image with its label, patient, magnification, size and MD5 checksum. |
| `05_P5_data/outputs/*_checks.csv`, `pcam_checksums.csv` | Integrity checks of both downloads against their published descriptions. |

### Results

| File | Content |
| --- | --- |
| `06_P6_evaluation/outputs/P6_results.xlsx` | Workbook with all metrics, tests and verdicts. |
| `06_P6_evaluation/outputs/breakhis/` | Per-block metrics (`summary.csv`), out-of-fold predictions, selected configurations, Wilcoxon tests with Holm correction, bootstrap comparisons and pre-registered verdicts (`decisions.csv`), hold-out results and the perturbation experiment (`robust_results.csv`). |
| `06_P6_evaluation/outputs/pcam/` | The same for PatchCamelyon (single train/validation/test split, so no Wilcoxon tests). |
| `06_P6_evaluation/outputs/figures/` | Figures produced by the report stage. |
| `06_P6_evaluation/features/*/configs.json` | The feature configurations that were extracted. |
| `06_P6_evaluation/run_log*.txt` | Logs of the run (17–18 December 2026, Windows, 8 logical processors, Python 3.13.5). |

Main outcomes of that run: on BreakHis the primary pre-registered comparison (proposed two-sided mask against Sobel, SVM, image-level AUC) gave ΔAUC −0.010 with 95% bootstrap interval [−0.027, 0.008] and Holm-corrected p = 0.120, an inconclusive result. On the PatchCamelyon test set the same comparison gave ΔAUC +0.001 [−0.003, 0.006], non-inferior at the pre-registered margin of 0.01. Everything else is in the workbook.

### Not included

- The BreakHis and PatchCamelyon images (redistribution is up to their owners; see [Data](#data)).
- The extracted feature files (`06_P6_evaluation/features/*/chunk_*.npz`, about 160 MB) and the per-image perturbed features (`robust_features.csv`, 28 MB). Both are rebuilt by the `extract` and `robust` stages.

## Reproducing the results

Python 3.10 or later; each folder's `requirements.txt` lists the minimum package versions. The run in the paper used Python 3.13.5 (Anaconda) on Windows, and the tests also pass on Linux with Python 3.13, numpy 2.5, pandas 3.1 and scikit-learn 1.10. Random seeds are fixed (2026).

```
# numerical checks of the theory
python 02_P2_formulation/p2_checks.py
python 03_P3_proofs/p3_checks.py

# prototype: identities, bounds, figures
cd 04_P4_prototype
pip install -r requirements.txt
python -m pytest -q test_fracmask.py
python p4_constants.py
python p4_tests.py
python p4_figures.py
python p4_workbook.py
cd ..
```

Data and evaluation, Windows: double-click `get_data_and_run.bat`. It downloads about 12 GB into `data/`, checks it, and runs every stage. It can be stopped and restarted; finished downloads and feature chunks are kept.

Data and evaluation, any system: download the data as described in `05_P5_data/DOWNLOAD.md`, then

```
cd 05_P5_data
pip install -r requirements.txt
python -m pytest -q test_p5.py
python p5_prepare.py --data ../data

cd ../06_P6_evaluation
pip install -r requirements.txt
python -m pytest -q test_p6.py
python p6_run.py all --dataset breakhis --data ../data
python p6_run.py all --dataset pcam --data ../data
python p6_run.py report
```

The full evaluation takes about 13 CPU-hours (about 14 hours on an 8-thread PC, downloads included). `python p6_run.py --help` lists the options, including `--jobs` (number of processes) and `--grid mini`, a very small configuration grid for a quick trial run. BreakHis uses the full pre-registered grid (138 configurations) and PatchCamelyon the core grid (57).

## Data

- **BreakHis** (Spanhol et al., *IEEE Transactions on Biomedical Engineering* 63(7), 1455–1462, 2016): distributed by the Federal University of Paraná for research use at https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/. The release used here has 7,909 images; `breakhis_checks.csv` lists where it differs from the published description (for example, 81 distinct patient identifiers instead of 82).
- **PatchCamelyon** (Veeling et al., MICCAI 2018, LNCS 11071, 210–218), derived from CAMELYON16 (Ehteshami Bejnordi et al., *JAMA* 318(22), 2199–2210, 2017): CC0, from https://github.com/basveeling/pcam (Zenodo record 2546921). The published MD5 checksums of the validation and test files appear to be interchanged; `05_P5_data/pcam.py` explains this and checks the files accordingly.

## Licence

The code and the derived files in this repository are released under the MIT licence (`LICENSE`). The datasets remain under their own terms.

## AI assistance

The code in this repository was written with the assistance of Claude (Anthropic). The author reviewed it and takes responsibility for it.
