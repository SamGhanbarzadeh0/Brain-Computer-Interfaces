# Motor imagery and spatial filtering

Common spatial patterns (CSP) extract motor imagery information from changes in the spatial distribution of EEG variance. The study examines how covariance estimation, frequency selection, temporal filtering and the number of electrodes affect decoding on BCI Competition IV Dataset 1. Notebooks 00–05 include seven Python modules, seven test files, 75 result files and 72 PNG figures.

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
| [04](Notebooks/04-%20BCI%20Motor%20Imagery%20Spectral%20And%20Filter-Bank%20CSP%20Benchmark.ipynb) | FBCSP, SBCSP, delayed CSSP, FIR-based CSSSP, and trial-shrinkage filter-bank CSP | Available |
| [05](Notebooks/05-%20BCI%20Motor%20Imagery%20Sparse%20CSP%20Channel%20Selection%20And%20Classifier%20Benchmark.ipynb) | Electrode ranking, recursive elimination, group-IRLS and L1/L2 spatial penalties | Available |
| 06 | Covariance and stationarity-based CSP | - |
| 07 | Transfer and multitask CSP | - |
| 08 | Geometry-aware CSP | - |

## Evaluation

The main decoding analyses in Notebooks 02–05 use five stratified outer folds, each with 160 training and 40 test trials, and four inner folds for model selection. Notebook 00 also saves a chronological blockwise split with a one-trial boundary embargo; the published main classifier comparisons use the stratified splits.

Notebook 02 compares classical CSP against channel log-variance features and uses shrinkage LDA as the classifier reference. Its 30-classifier comparison fixes the number of CSP filter pairs at two. Notebook 03 uses that same representation as the reference for the four regularized CSP methods and evaluates R-CSP-A separately. The calibration experiments examine training sizes from 10 to 80 trials per class. Donor-label controls and training-label permutations provide additional checks on the effect of spatial regularization.

Notebook 04 extends CSP to six overlapping frequency bands between 8 and 30 Hz. It compares mutual-information feature selection across filter banks, cross-fitted sub-band classifier scores, delayed and FIR-extended spatial filters, and shrinkage of class covariances within each band. Band features and the temporal hyperparameters are selected on training partitions. The spectral bank uses the unfiltered four-second epochs from Notebook 00; the temporal branches use the broadband epochs from Notebook 01.

Notebook 05 asks how much of the original 59-electrode montage is needed for decoding. Five channel-selection methods compare budgets of 8, 16 and 32 electrodes. The selected montage is referenced again before CSP, so held-out features do not depend on discarded electrodes. Training-label shuffles, random 16-electrode subsets and Jaccard overlap across folds help distinguish decoding performance from the reproducibility of the channel selections.

## Selected results

Across the 30 classifiers, the five spectral and temporal methods have mean human-recording balanced accuracies between 82.04% and 89.06%; the five sparse and channel-selection methods range from 84.61% to 86.12%. These are descriptive averages across classifiers and participants, not estimates of performance for a model chosen after inspecting the test data.

![Balanced accuracy profiles of spectral and temporal CSP methods](Figures/N04/N04_BCI_MI_Human_All30_Profiles.png)

![Frequency of selected electrode counts across folds](Figures/N05/N05_BCI_MI_Selected_K_Frequency.png)

The complete [numerical tables](Results/) and [figures](Figures/) are organized by notebook from N00 through N05. Fold-wise predictions, model selections, calibration experiments and controls are retained alongside the summary metrics.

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

The loader accepts file names with or without the sampling-rate suffix. Run Notebooks 00 and 01 first to regenerate the epoch caches, followed by Notebook 02 to create the classical CSP benchmark and matched calibration subsets. Notebooks 03–05 use those inputs for their respective extensions. The raw recordings and generated epoch caches are excluded from the repository.

Set the environment variable `BCI_PROJECT_ROOT` to the project directory on a local installation or in Colab. The classifier notebooks include installation cells for CatBoost 1.2.10 and interpret-core 0.7.8. The other dependencies are NumPy, SciPy, pandas, Matplotlib, scikit-learn, tqdm, threadpoolctl, XGBoost and LightGBM. For local tests, install pytest as well and run the following from the project directory after generating the N00 and N01 caches:

```bash
python -m pytest Tests/
```

## Limitations

The four human recordings provide a small sample for evaluating participant-level differences. The reported decoding results describe offline, within-session performance; the zero-phase filtering and trial partitions do not establish causal decoding or cross-session generalization. The donor-assisted models use additional labeled recordings from matching task pairs, so their results are not independent leave-one-subject-out estimates. Classifier rankings and permutation diagnostics are descriptive. The spectral filter bank differs from the original FBCSP filter design; the FIR and sparse methods are bounded implementations rather than exact reproductions of every published solver. Channel selection in Notebook 05 uses the full montage during calibration and a reduced montage at inference. The selected electrodes should not be interpreted as anatomical source locations.

## References

- Blankertz, B., Dornhege, G., Krauledat, M., Müller, K.-R., & Curio, G. (2007). The non-invasive Berlin brain-computer interface: fast acquisition of effective performance in untrained subjects. *NeuroImage*, 37(2), 539–550. [DOI](https://doi.org/10.1016/j.neuroimage.2007.01.051).
- Tangermann, M., et al. (2012). Review of the BCI Competition IV. *Frontiers in Neuroscience*, 6, 55. [DOI](https://doi.org/10.3389/fnins.2012.00055).
- Ramoser, H., Müller-Gerking, J., & Pfurtscheller, G. (2000). Optimal spatial filtering of single trial EEG during imagined hand movement. *IEEE Transactions on Rehabilitation Engineering*, 8(4), 441–446. [DOI](https://doi.org/10.1109/86.895946).
- Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365–411. [DOI](https://doi.org/10.1016/S0047-259X(03)00096-4).
- Lu, H., Eng, H.-L., Guan, C., Plataniotis, K. N., & Venetsanopoulos, A. N. (2010). Regularized common spatial pattern with aggregation for EEG classification in small-sample setting. *IEEE Transactions on Biomedical Engineering*, 57(12), 2936–2947. [DOI](https://doi.org/10.1109/TBME.2010.2082540).
- Lotte, F., & Guan, C. (2011). Regularizing common spatial patterns to improve BCI designs: unified theory and new algorithms. *IEEE Transactions on Biomedical Engineering*, 58(2), 355–362. [DOI](https://doi.org/10.1109/TBME.2010.2082539).

- Lemm, S., Blankertz, B., Curio, G., & Müller, K.-R. (2005). Spatio-spectral filters for improving the classification of single-trial EEG. *IEEE Transactions on Biomedical Engineering*, 52(9), 1541–1548. [DOI](https://doi.org/10.1109/TBME.2005.851521).
- Dornhege, G., et al. (2006). Combined optimization of spatial and temporal filters for improving brain-computer interfacing. *IEEE Transactions on Biomedical Engineering*, 53(11), 2274–2281. [DOI](https://doi.org/10.1109/TBME.2006.883649).
- Novi, Q., Guan, C., Dat, T. H., & Xue, P. (2007). Sub-band common spatial pattern (SBCSP) for brain-computer interface. *IEEE/EMBS Conference on Neural Engineering*, 204–207. [DOI](https://doi.org/10.1109/CNE.2007.369647).
- Ang, K. K., Chin, Z. Y., Wang, C., Guan, C., & Zhang, H. (2012). Filter bank common spatial pattern algorithm on BCI Competition IV datasets 2a and 2b. *Frontiers in Neuroscience*, 6, 39. [DOI](https://doi.org/10.3389/fnins.2012.00039).
- Arvaneh, M., Guan, C., Ang, K. K., & Quek, C. (2011). Optimizing the channel selection and classification accuracy in EEG-based BCI. *IEEE Transactions on Biomedical Engineering*, 58(6), 1865–1873. [DOI](https://doi.org/10.1109/TBME.2011.2131142).
