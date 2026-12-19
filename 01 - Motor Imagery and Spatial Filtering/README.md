# Motor imagery and spatial filtering

Common spatial patterns (CSP) and statistical classifiers for binary motor imagery EEG on BCI Competition IV Dataset 1. The published analysis covers data preparation, signal conditioning, classical CSP, and covariance and spatial-filter regularization under different calibration sizes. The classifiers are evaluated on held-out trials within each recording. Notebooks 00–03 are accompanied by five Python modules, five test files, 51 result files and 37 figures.

## Dataset and preprocessing

The dataset contains 59 EEG channels and 200 labeled calibration trials per recording, with 100 trials per class. Four recordings (a, b, f, g) come from human participants, and three (c, d, e) are artificial. Participants a and f perform left-hand and foot imagery; b and g perform left- and right-hand imagery. The 100 Hz and 1000 Hz files contain paired versions of the calibration recordings.

Each trial is extracted over four seconds from the cue. Notebook 01 converts the integer EEG counts to microvolts and applies an 8–30 Hz Butterworth bandpass with a prototype order of two (fourth-order bandpass). Forward-backward filtering gives an eighth-order effective response, with one second of recorded context on either side of the trial. Common average referencing follows filtering. Amplitude flags are recorded for human trials; all labeled trials are retained.

For decoding, the 0.5–3.5 s interval is used at 100 Hz. The 1000 Hz signal is resampled to 100 Hz for the paired sampling-rate comparison in Notebook 02. Trace-normalized trial covariances are projected onto the 58-dimensional subspace orthogonal to the common-average direction before spatial filtering.

## Notebook series

| Notebook | Analysis | Status |
| --- | --- | --- |
| [00](Notebooks/00-%20BCI%20Motor%20Imagery%20Data%20Ingestion%20And%20Quality%20Control.ipynb) | Data preparation, trial quality and nested cross-validation splits | Available |
| [01](Notebooks/01-%20BCI%20Motor%20Imagery%20EEG%20Preprocessing%20And%20Artifact%20Quality%20Control.ipynb) | EEG preprocessing, artifact screening and filter comparison | Available |
| [02](Notebooks/02-%20BCI%20Motor%20Imagery%20CSP%20Baseline%20And%20Calibration%20Sensitivity.ipynb) | Classical CSP, calibration sensitivity and 30 classifiers | Available |
| [03](Notebooks/03-%20BCI%20Motor%20Imagery%20Regularized%20CSP%20And%20Classifier%20Benchmark.ipynb) | R-CSP, TRCSP, WTRCSP, trial covariance shrinkage and R-CSP-A | Available |
| 04 | Spectral and filter-bank CSP | - |
| 05 | Sparse CSP and channel selection | - |
| 06 | Covariance and stationarity-based CSP | - |
| 07 | Transfer and multitask CSP | - |
| 08 | Geometry-aware CSP | - |

## Evaluation

The main decoding analyses in Notebooks 02 and 03 use five stratified outer folds, each with 160 training and 40 test trials, and four inner folds for model selection. Notebook 00 also saves a chronological blockwise split with a one-trial boundary embargo; the published main classifier comparisons use the stratified splits.

Notebook 02 compares classical CSP against channel log-variance features and uses shrinkage LDA as the classifier reference. Its 30-classifier comparison fixes the number of CSP filter pairs at two. Notebook 03 uses that same representation as the reference for the four regularized CSP methods and evaluates R-CSP-A separately. The calibration experiments examine training sizes from 10 to 80 trials per class. Donor-label controls and training-label permutations provide additional checks on the effect of spatial regularization.

The numerical tables are under [Results](Results/) and the corresponding figures under [Figures](Figures/), divided into N00, N01, N02 and N03.

## Data and execution

Download the calibration recordings from the [official competition dataset page](https://www.bbci.de/competition/iv/desc_1.html). Keep the two sampling rates in separate folders beneath the project directory:

```text
Data/
    100 Hz/
        BCICIV_calib_ds1a.mat
        ...
        BCICIV_calib_ds1g.mat
    1000 Hz/
        BCICIV_calib_ds1a_1000Hz.mat
        ...
        BCICIV_calib_ds1g_1000Hz.mat
```

The loader accepts file names with or without the sampling-rate suffix. Run Notebooks 00 and 01 first to regenerate the epoch caches; then run 02 and 03 to reproduce the decoding comparisons. The raw recordings and generated epoch caches are excluded from the repository.

Set the environment variable `BCI_PROJECT_ROOT` to the project directory on a local installation or in Colab. The classifier notebooks include installation cells for CatBoost 1.2.10 and interpret-core 0.7.8. The other dependencies are NumPy, SciPy, pandas, Matplotlib, scikit-learn, tqdm, XGBoost and LightGBM. For local tests, install pytest as well and run the following from the project directory after generating the N00 and N01 caches:

```bash
python -m pytest Tests/
```

## Limitations

The four human recordings provide a small sample for evaluating participant-level differences. The reported decoding results describe offline, within-session performance; the zero-phase filtering and trial partitions do not establish causal decoding or cross-session generalization. The donor-assisted models use additional labeled recordings from matching task pairs, so their results are not independent leave-one-subject-out estimates. Classifier rankings and permutation diagnostics are descriptive.

## References

- Blankertz, B., Dornhege, G., Krauledat, M., Müller, K.-R., & Curio, G. (2007). The non-invasive Berlin brain-computer interface: fast acquisition of effective performance in untrained subjects. *NeuroImage*, 37(2), 539–550. [DOI](https://doi.org/10.1016/j.neuroimage.2007.01.051).
- Tangermann, M., et al. (2012). Review of the BCI Competition IV. *Frontiers in Neuroscience*, 6, 55. [DOI](https://doi.org/10.3389/fnins.2012.00055).
- Ramoser, H., Müller-Gerking, J., & Pfurtscheller, G. (2000). Optimal spatial filtering of single trial EEG during imagined hand movement. *IEEE Transactions on Rehabilitation Engineering*, 8(4), 441–446. [DOI](https://doi.org/10.1109/86.895946).
- Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365–411. [DOI](https://doi.org/10.1016/S0047-259X(03)00096-4).
- Lu, H., Eng, H.-L., Guan, C., Plataniotis, K. N., & Venetsanopoulos, A. N. (2010). Regularized common spatial pattern with aggregation for EEG classification in small-sample setting. *IEEE Transactions on Biomedical Engineering*, 57(12), 2936–2947. [DOI](https://doi.org/10.1109/TBME.2010.2082540).
- Lotte, F., & Guan, C. (2011). Regularizing common spatial patterns to improve BCI designs: unified theory and new algorithms. *IEEE Transactions on Biomedical Engineering*, 58(2), 355–362. [DOI](https://doi.org/10.1109/TBME.2010.2082539).
