# Motor imagery and spatial filtering

Common spatial patterns (CSP) extract motor imagery information from changes in the spatial distribution of EEG variance. The study examines how covariance estimation, frequency selection, temporal filtering, electrode selection and transfer between recordings affect decoding on BCI Competition IV Dataset 1. The nine notebooks include ten Python modules and ten unit-test files. Recorded trial diagnostics, classifier outputs and figures accompany each analysis.

## Dataset and preprocessing

The dataset contains 59 EEG channels and 200 labeled calibration trials per recording, with 100 trials per class. Four recordings (a, b, f, g) come from human participants, and three (c, d, e) are artificial. Participants a and f perform left-hand and foot imagery; b and g perform left- and right-hand imagery. The 100 Hz and 1000 Hz files contain paired versions of the calibration recordings.

Each trial is extracted over four seconds from the cue. Notebook 01 converts the integer EEG counts to microvolts and applies an 8-30 Hz Butterworth bandpass with a prototype order of two (fourth-order bandpass). Forward-backward filtering gives an eighth-order effective response, with one second of recorded context on either side of the trial. Common average referencing follows filtering. Amplitude flags are recorded for human trials; all labeled trials are retained.

For decoding, the 0.5-3.5 s interval is used at 100 Hz. The 1000 Hz signal is resampled to 100 Hz for the paired sampling-rate comparison in Notebook 02. Trace-normalized trial covariances are projected onto the 58-dimensional subspace orthogonal to the common-average direction before spatial filtering.

## Notebook series

| Notebook | Analysis | Status |
| --- | --- | --- |
| [00](Notebooks/00-%20BCI%20Motor%20Imagery%20Data%20Ingestion%20And%20Quality%20Control.ipynb) | Data preparation, trial quality and nested cross-validation splits | Available |
| [01](Notebooks/01-%20BCI%20Motor%20Imagery%20EEG%20Preprocessing%20And%20Artifact%20Quality%20Control.ipynb) | EEG preprocessing, artifact screening and filter comparison | Available |
| [02](Notebooks/02-%20BCI%20Motor%20Imagery%20CSP%20Baseline%20And%20Calibration%20Sensitivity.ipynb) | Classical CSP, calibration sensitivity and 30 classifiers | Available |
| [03](Notebooks/03-%20BCI%20Motor%20Imagery%20Regularized%20CSP%20And%20Classifier%20Benchmark.ipynb) | R-CSP, TRCSP, WTRCSP, trial covariance shrinkage and R-CSP-A | Available |
| [04](Notebooks/04-%20BCI%20Motor%20Imagery%20Spectral%20And%20Filter-Bank%20CSP%20Benchmark.ipynb) | FBCSP, SBCSP, delayed CSSP, FIR-based CSSSP, and trial-shrinkage filter-bank CSP | Available |
| [05](Notebooks/05-%20BCI%20Motor%20Imagery%20Sparse%20CSP%20Channel%20Selection%20And%20Classifier%20Benchmark.ipynb) | Electrode ranking, recursive elimination, group-IRLS and L1/L2 spatial penalties | Available |
| [06](Notebooks/06-%20BCI%20Motor%20Imagery%20Robust%20And%20Stationary%20CSP%20Benchmark.ipynb) | Huber covariance, block geometric median and chronological stationarity penalty | Available |
| [07](Notebooks/07-%20BCI%20Motor%20Imagery%20Transfer%20Learning%20And%20Multitask%20CSP%20Benchmark.ipynb) | Task-matched donor transfer, covariance shrinkage, Euclidean alignment and subspace regularization | Available |
| [08](Notebooks/08-%20BCI%20Motor%20Imagery%20Geometry-Aware%20CSP%20Extensions%20And%20Classifier%20Benchmark.ipynb) | Log-Euclidean and affine-invariant covariance means, ridge and shrinkage controls | Available |

## Evaluation

The main decoding analyses in Notebooks 02-08 use five stratified outer folds, each with 160 training and 40 test trials, and four inner folds for model selection. Notebook 00 also saves a chronological blockwise split with a one-trial boundary embargo; the published main classifier comparisons use the stratified splits.

Notebook 02 compares classical CSP against channel log-variance features and uses shrinkage LDA as the classifier reference. Its 30-classifier comparison fixes the number of CSP filter pairs at two. Notebook 03 uses that same representation as the reference for the four regularized CSP methods and evaluates R-CSP-A separately. The calibration experiments examine training sizes from 10 to 80 trials per class. Donor-label controls and training-label permutations provide additional checks on the effect of spatial regularization.

Notebook 04 extends CSP to six overlapping frequency bands between 8 and 30 Hz. It compares mutual-information feature selection across filter banks, cross-fitted sub-band classifier scores, delayed and FIR-extended spatial filters, and shrinkage of class covariances within each band. Band features and the temporal hyperparameters are selected on training partitions. The spectral bank uses the unfiltered four-second epochs from Notebook 00; the temporal branches use the broadband epochs from Notebook 01.

Notebook 05 asks how much of the original 59-electrode montage is needed for decoding. Five channel-selection methods compare budgets of 8, 16 and 32 electrodes. The selected montage is referenced again before CSP, so held-out features do not depend on discarded electrodes. Training-label shuffles, random 16-electrode subsets and Jaccard overlap across folds help distinguish decoding performance from the reproducibility of the channel selections.

Notebook 06 compares alternative covariance location estimates and a penalty derived from chronological halves of the training trials. Notebook 07 adds task-matched donor recordings, with calibrated pairwise methods and a donor-only condition. Notebook 08 compares covariance geometry against arithmetic, ridge-matched and isotropic controls. The covariance estimates and transfer weights are calculated within training partitions.

## Results

The tables below are calculated from the numerical results included in the repository. Unless stated otherwise, decoding results refer to the four human participants at 100 Hz. The three artificial recordings have separate summaries in the result directories, except in N07, which uses task-matched human recordings only. Balanced accuracy (BAcc) is the mean of the two class recalls. Values from the 30-classifier comparisons are descriptive averages over classifiers, not estimates for a classifier selected after examining the outer test folds.

### Data quality and preprocessing (N00-N01)

Each of the seven recordings provides 200 balanced trials, with 100 trials in each class. All 1,400 trials at each source rate are retained for the main analysis. At 100 Hz, the epoch checks find no non-finite samples, flat channels or integer-extreme trials. The amplitude screening at 1,000 Hz flags 14 human trials, without excluding them from the main comparisons.

| Recording | Imagery pair | Retained trials per source rate | Flags at 100 Hz | Flags at 1,000 Hz |
| --- | --- | ---: | ---: | ---: |
| a | Left hand / foot | 200 | 0 | 6 |
| b | Left hand / right hand | 200 | 0 | 1 |
| f | Left hand / foot | 200 | 0 | 0 |
| g | Left hand / right hand | 200 | 0 | 7 |
| c, d, e (artificial) | Left hand / right hand | 600 | 0 | 0 |

Numerical sources: [recording qualification](Results/N00/N00_BCI_MI_Subject_Qualification.csv) and [preprocessing quality control](Results/N01/N01_BCI_MI_Subject_QC.csv).

![Source recording qualification](Figures/N00/N00_BCI_MI_Source_Qualification.png)

![Amplitude screening by recording and source rate](Figures/N01/N01_BCI_MI_Artifact_Flags.png)

![Spectral quality control after preprocessing](Figures/N01/N01_BCI_MI_Spectral_QC.png)

### Classical CSP and the calibration budget (N02)

CSP with shrinkage LDA is compared with channel log-variance features. The 1,000 Hz column uses the same 8-30 Hz passband and resampling protocol rather than a wider frequency range.

| Participant | Log-variance + LDA, 100 Hz (%) | CSP + LDA, 100 Hz (%) | CSP + LDA, 1,000 Hz source (%) |
| --- | ---: | ---: | ---: |
| a | 86.00 | 91.00 | 88.50 |
| b | 76.50 | 82.50 | 83.50 |
| f | 85.00 | 92.00 | 92.00 |
| g | 89.50 | 96.00 | 96.50 |

Source: [outer-fold subject summaries](Results/N02/N02_BCI_MI_Subject_Summary.csv). The separate 30-classifier experiment uses two fixed CSP filter pairs and has a mean human BAcc of 86.79%.

![Thirty-classifier comparison using classical CSP](Figures/N02/N02_BCI_MI_Classifier_Benchmark_All30_Human.png)

The calibration analysis fixes two CSP filter pairs and repeats each smaller training subset three times in each outer fold. Spatial-filter and spatial-pattern overlap are measured relative to a full-training-set estimate, not to an anatomical ground truth.

| Trials per class | Mean BAcc (%) | Filter subspace overlap | Pattern subspace overlap |
| ---: | ---: | ---: | ---: |
| 10 | 69.25 | 0.292 | 0.506 |
| 20 | 75.92 | 0.386 | 0.564 |
| 40 | 81.46 | 0.552 | 0.662 |
| 60 | 84.13 | 0.746 | 0.809 |
| 80 | 87.50 | 1.000 | 1.000 |

Source: [calibration curves](Results/N02/N02_BCI_MI_Calibration_Curves.csv). The overlap values at 80 trials per class are identities by construction. The fixed-pair calibration protocol differs from the tuned-pair baseline above.

![Decoding performance as the calibration set increases](Figures/N02/N02_BCI_MI_CSP_Calibration_Curves.png)

![Spatial-pattern subspace overlap with the full training estimate](Figures/N02/N02_BCI_MI_CSP_Pattern_Subspace_Overlap.png)

### Regularized spatial filters (N03)

Covariance regularization changes either the class covariance estimates or the spatial-filter objective. The table averages each method over all 30 classifiers; the classical CSP reference is the one used inside Notebook 03.

| Spatial-filter method | Balanced accuracy (%) | Macro-F1 (%) | ROC-AUC | Average precision |
| --- | ---: | ---: | ---: | ---: |
| Classical CSP reference | 86.85 | 86.79 | 0.927 | 0.919 |
| R-CSP (Lu et al.) | 87.64 | 87.55 | 0.934 | 0.929 |
| TRCSP | 85.90 | 85.74 | 0.925 | 0.921 |
| WTRCSP | 86.33 | 86.24 | 0.927 | 0.924 |
| Trial-covariance shrinkage | 87.58 | 87.51 | 0.933 | 0.927 |

Source: [human diagnostic summary](Results/N03/N03_BCI_MI_Diagnostics_Human_Summary.csv).

![Balanced accuracy across regularized CSP and classifier combinations](Figures/N03/N03_BCI_MI_Human_CSP_Classifier_Heatmap.png)

![Regularized decoding under different calibration sizes](Figures/N03/N03_BCI_MI_Nested_LowCalibration_BAcc.png)

The donor-transfer analysis distinguishes the use of correctly labeled donor trials from sham-label transfer and from training without transfer. The following averages use the four human participants and the two classifier choices in the donor control.

| Method | No transfer BAcc (%) | Sham labels BAcc (%) | True donor BAcc (%) | True minus sham (pp) |
| --- | ---: | ---: | ---: | ---: |
| R-CSP (Lu et al.) | 87.44 | 87.57 | 88.63 | 1.05 |
| WTRCSP | 86.56 | 87.14 | 87.94 | 0.80 |

Source: [donor-transfer subject contrasts](Results/N03/N03_BCI_MI_Donor_Transfer_Subject_Contrasts.csv).

![Donor transfer and label controls](Figures/N03/N03_BCI_MI_Donor_Transfer_Controls.png)

### Spectral and temporal CSP (N04)

The filter-bank methods combine evidence from overlapping frequency bands. The delayed and FIR methods instead expand the temporal representation before fitting spatial filters. The trial-shrinkage filter-bank variant has the largest mean BAcc in this table; the result alone does not establish a statistical advantage.

| Spatial-filter method | Balanced accuracy (%) | Macro-F1 (%) | ROC-AUC | Average precision |
| --- | ---: | ---: | ---: | ---: |
| FBCSP (MIBIF) | 87.91 | 87.90 | 0.940 | 0.940 |
| SBCSP | 88.58 | 88.56 | 0.943 | 0.945 |
| Delayed CSSP | 82.04 | 82.00 | 0.875 | 0.868 |
| FIR CSSSP (8 taps) | 84.35 | 84.29 | 0.900 | 0.898 |
| Trial-shrinkage FBCSP | 89.06 | 89.05 | 0.951 | 0.946 |

Source: [human classifier summary](Results/N04/N04_BCI_MI_Human_Classifier_Summary.csv). The ROC and precision-recall scores are calculated within held-out folds before averaging.

![Classifier profiles for the five spectral and temporal CSP methods](Figures/N04/N04_BCI_MI_Human_All30_Profiles.png)

![Receiver operating characteristic curves for eight primary classifiers](Figures/N04/N04_BCI_MI_Primary8_ROC.png)

![Training-fold feature selections across overlapping frequency bands](Figures/N04/N04_BCI_MI_TrainingOnly_Selected_Bands.png)

### Sparse CSP and electrode selection (N05)

Electrode selection evaluates whether classification can be maintained after reducing the sensor montage. Each training fold selects among 8, 16 and 32 electrodes. Re-referencing on the selected montage allows the retained sensors to supply the held-out features without using discarded electrodes.

| Spatial-filter method | Balanced accuracy (%) | Macro-F1 (%) | ROC-AUC | Average precision |
| --- | ---: | ---: | ---: | ---: |
| Univariate ranking | 86.13 | 86.00 | 0.917 | 0.911 |
| CSP filter ranking | 85.85 | 85.76 | 0.918 | 0.909 |
| Recursive elimination | 84.92 | 84.78 | 0.908 | 0.903 |
| Group-IRLS | 85.65 | 85.57 | 0.919 | 0.910 |
| Smooth L1/L2 CSP | 84.61 | 84.51 | 0.909 | 0.909 |

Source: [human classifier summary](Results/N05/N05_BCI_MI_Human_All30_Summary.csv).

The table below separates the sensor budget chosen by inner validation from the fixed 16-electrode control. Budget counts use 20 human outer-training folds per method. Selection stability is the average pairwise Jaccard overlap, with a matched random-set expectation. The fixed-budget comparison uses shrinkage LDA and five random 16-electrode sets per outer fold.

| Selection method | K = 8 | K = 16 | K = 32 | Jaccard | Random expectation | Selected K = 16 BAcc (%) | Random K = 16 BAcc (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Univariate ranking | 3 | 8 | 9 | 0.526 | 0.217 | 87.13 | 81.75 |
| CSP filter ranking | 3 | 1 | 16 | 0.572 | 0.299 | 85.50 | 81.75 |
| Recursive elimination | 4 | 6 | 10 | 0.452 | 0.216 | 85.50 | 81.75 |
| Group-IRLS | 3 | 7 | 10 | 0.446 | 0.232 | 85.50 | 81.75 |
| Smooth L1/L2 CSP | 1 | 6 | 13 | 0.409 | 0.281 | 77.13 | 81.75 |

Sources: [selected electrodes](Results/N05/N05_BCI_MI_Selected_Sensors.csv), [selection stability](Results/N05/N05_BCI_MI_Subspace_Selection_Stability.csv) and [random-channel control](Results/N05/N05_BCI_MI_Random_Channel_Control.csv).

![Frequency of the selected channel budgets](Figures/N05/N05_BCI_MI_Selected_K_Frequency.png)

![Electrode selection frequencies for human recordings](Figures/N05/N05_BCI_MI_Human_Selected_Channel_Frequencies.png)

![Observed and random-expected selection stability](Figures/N05/N05_BCI_MI_Selection_Stability_vs_Random.png)

![Selected compared with random 16-electrode montages](Figures/N05/N05_BCI_MI_Selected_vs_Random_Channels_K16.png)

![Sensitivity to calibration size with the classical CSP reference](Figures/N05/N05_BCI_MI_LowCalibration_With_N02_Reference.png)

### Covariance estimation and stationarity (N06)

The geometric median of five training-block means and the Huber trial estimator change the way class covariances are estimated. The stationarity term penalizes the difference between early and late training covariance estimates. All five methods retain four CSP features.

| Estimator | BAcc (%) | Participant SD (pp) | Macro-F1 (%) | AUC | AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classical CSP | 86.88 | 6.83 | 86.81 | 0.927 | 0.919 |
| Huber trial covariance | 87.02 | 6.95 | 86.95 | 0.930 | 0.924 |
| Geometric median of blocks | 87.15 | 5.64 | 87.10 | 0.933 | 0.927 |
| Stationarity penalty | 85.85 | 5.92 | 85.79 | 0.921 | 0.917 |
| Huber + stationarity | 86.33 | 6.45 | 86.25 | 0.926 | 0.926 |

The covariance median gives a mean BAcc of 87.15%, 0.28 percentage points above the internal arithmetic CSP control. The penalty alone reduces the mean to 85.85%. With the stronger simulated rank-one contamination of training covariances, the Huber-plus-stationarity method loses 0.29 points, compared with 2.08 points for the arithmetic control and 5.12 for the block median. This distinction matters: the estimator with the highest clean mean is not the one least sensitive to that intervention.

Sources: [subject diagnostics](Results/N06/N06_BCI_MI_Subject_Diagnostics.csv) and [contamination experiment](Results/N06/N06_BCI_MI_Training_Contamination.csv).

![Human classifier comparison](Figures/N06/N06_BCI_MI_Human_All30_BAcc_Heatmap.png)

![Change in BAcc after training covariance contamination](Figures/N06/N06_BCI_MI_Train_Contamination_BAcc_Delta.png)

### Task-matched transfer and multitask CSP (N07)

Each target receives the other recording with the same imagery pair as a donor (a/f or b/g). The donor-only estimator uses no target labels. Covariance shrinkage, Euclidean alignment and the donor subspace penalty use the target training partition and labeled donor data. The human cohort is the same four participants.

| Estimator | BAcc (%) | Participant SD (pp) | Macro-F1 (%) | AUC | AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Target-only CSP | 86.88 | 6.83 | 86.81 | 0.927 | 0.919 |
| Donor-only CSP | 65.75 | 10.96 | 61.05 | 0.752 | 0.761 |
| Donor covariance shrinkage | 87.37 | 7.87 | 87.30 | 0.930 | 0.926 |
| Euclidean alignment | 87.85 | 6.25 | 87.79 | 0.938 | 0.936 |
| Donor subspace penalty | 85.60 | 8.82 | 85.51 | 0.917 | 0.912 |

Euclidean alignment gives a mean of 87.85%, compared with 86.88% for the target-only control. Its gain is uneven across participants: 4.10 points for b and 3.13 for g, while a loses 3.30 points. Forty of 120 participant-classifier comparisons are negative. The donor-only condition performs much worse on these task-matched recordings, with mean BAcc of 65.75%.

Sources: [subject diagnostics](Results/N07/N07_BCI_MI_Subject_Diagnostics.csv), [paired transfer contrasts](Results/N07/N07_BCI_MI_Transfer_Delta_vs_TargetOnly.csv) and [calibration results](Results/N07/N07_BCI_MI_LowCalibration.csv).

![Donor-only versus target-trained decoding](Figures/N07/N07_BCI_MI_ZeroShot_vs_Target.png)

![Calibration performance across transfer methods](Figures/N07/N07_BCI_MI_LowCalibration.png)

### Covariance geometry (N08)

The seven estimators use the same CAR subspace and four log-variance features. Ridge-matched arithmetic covariance separates the effect of adding a positive-definite ridge from that of computing a matrix mean in logarithmic or affine-invariant coordinates. The geodesic and isotropic controls distinguish shrinkage along a covariance path from shrinkage toward the identity.

| Estimator | BAcc (%) | Participant SD (pp) | Macro-F1 (%) | AUC | AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classical CSP | 86.88 | 6.83 | 86.81 | 0.927 | 0.919 |
| Ridge-matched CSP | 87.08 | 6.96 | 87.01 | 0.928 | 0.920 |
| Log-Euclidean mean | 87.47 | 8.51 | 87.38 | 0.928 | 0.922 |
| Huber log mean | 87.35 | 8.64 | 87.26 | 0.927 | 0.921 |
| Affine-invariant block mean | 87.87 | 7.72 | 87.81 | 0.935 | 0.927 |
| Geodesic shrinkage | 86.97 | 6.96 | 86.91 | 0.928 | 0.920 |
| Isotropic shrinkage | 86.86 | 8.93 | 86.75 | 0.928 | 0.923 |

The affine-invariant block mean gives 87.87% BAcc, 1.00 point above the arithmetic control and 0.80 points above ridge-matched arithmetic covariance. The log-Huber estimator has a different calibration profile: with ten trials per class and shrinkage LDA, it gives 73.54%, while the arithmetic control gives 69.25%. At 80 trials per class, these values are 88.25% and 87.50%. The four participants show substantial variation; the gain in the cohort mean does not establish a general advantage of one covariance geometry.

Sources: [subject diagnostics](Results/N08/N08_BCI_MI_Subject_Diagnostics.csv), [matched classical and ridge contrasts](Results/N08/N08_BCI_MI_Mechanism_Control_Deltas.csv) and [calibration curves](Results/N08/N08_BCI_MI_LowCalibration.csv).

![Human geometry-aware CSP classifier comparison](Figures/N08/N08_BCI_MI_Human_All30_BAcc_Heatmap.png)

![Calibration sensitivity across covariance geometries](Figures/N08/N08_BCI_MI_LowCalibration_With_N02_Reference.png)

### Comparison across participants (N06-N08)

![Participant-level performance for covariance, transfer and geometry methods](Figures/Comparison/Participant_Balanced_Accuracy.png)

Each dot represents the mean BAcc of 30 classifiers for one human recording; the diamond is the mean of the four recordings. The dashed line marks the 86.875% target-only CSP mean and the dotted line marks the nominal 50% binary chance level. The [comparative report](Report/Decoding_Comparison.md) discusses the calibration and control experiments across Notebooks 02-08.

All fold-wise metrics, predictions, selected parameters, and additional diagnostic plots are retained in [Results](Results/) and [Figures](Figures/), organized by notebook (N00-N08). The trial-level prediction tables for N06-N08 are stored as lossless gzip-compressed CSV files; pandas reads them directly with `pd.read_csv(path)`.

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

The loader accepts file names with or without the sampling-rate suffix. Run Notebooks 00 and 01 first to regenerate the epoch caches, followed by Notebook 02 to create the classical CSP benchmark and matched calibration subsets. Notebooks 03-08 use those inputs for their respective extensions. The raw recordings and generated epoch caches are excluded from the repository.

Set the environment variable `BCI_PROJECT_ROOT` to the project directory on a local installation or in Colab. The classifier notebooks include installation cells for CatBoost and interpret-core; the versions used for the local unit tests were 1.2.10 and 0.7.8, respectively. The other dependencies are NumPy, SciPy, pandas, Matplotlib, scikit-learn, tqdm, threadpoolctl, XGBoost and LightGBM. For local tests, install pytest as well and run the following from the project directory:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider Tests/
```

Two tests require the epoch caches generated by Notebooks 00 and 01; they are skipped when the corresponding cache directories are absent.

## Limitations

The four human recordings provide a small sample for evaluating participant-level differences. The reported decoding results describe offline, within-session performance; the zero-phase filtering and trial partitions do not establish causal decoding or cross-session generalization. The donor-assisted models use additional labeled recordings from matching task pairs, so their results are not independent leave-one-subject-out estimates. Classifier rankings and permutation diagnostics are descriptive. The spectral filter bank differs from the original FBCSP filter design; the FIR and sparse methods are bounded implementations rather than exact reproductions of every published solver. Channel selection in Notebook 05 uses the full montage during calibration and a reduced montage at inference. The selected electrodes should not be interpreted as anatomical source locations. The chronological halves in N06 are drawn from a single session, and its rank-one covariance contamination is simulated. The N07 comparisons represent four directed transfers from two task pairs. The N08 affine-invariant mean uses a bounded iteration count; the relative performance of these estimators remains descriptive.

## References

- Blankertz, B., Dornhege, G., Krauledat, M., Müller, K.-R., & Curio, G. (2007). The non-invasive Berlin brain-computer interface: fast acquisition of effective performance in untrained subjects. *NeuroImage*, 37(2), 539-550. [DOI: 10.1016/j.neuroimage.2007.01.051](https://doi.org/10.1016/j.neuroimage.2007.01.051)
- Tangermann, M., et al. (2012). Review of the BCI Competition IV. *Frontiers in Neuroscience*, 6, 55. [DOI: 10.3389/fnins.2012.00055](https://doi.org/10.3389/fnins.2012.00055)
- Ramoser, H., Müller-Gerking, J., & Pfurtscheller, G. (2000). Optimal spatial filtering of single trial EEG during imagined hand movement. *IEEE Transactions on Rehabilitation Engineering*, 8(4), 441-446. [DOI: 10.1109/86.895946](https://doi.org/10.1109/86.895946)
- Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365-411. [DOI: 10.1016/S0047-259X(03)00096-4](https://doi.org/10.1016/S0047-259X(03)00096-4)
- Lu, H., Eng, H.-L., Guan, C., Plataniotis, K. N., & Venetsanopoulos, A. N. (2010). Regularized common spatial pattern with aggregation for EEG classification in small-sample setting. *IEEE Transactions on Biomedical Engineering*, 57(12), 2936-2946. [DOI: 10.1109/TBME.2010.2082540](https://doi.org/10.1109/TBME.2010.2082540)
- Lotte, F., & Guan, C. (2011). Regularizing common spatial patterns to improve BCI designs: unified theory and new algorithms. *IEEE Transactions on Biomedical Engineering*, 58(2), 355-362. [DOI: 10.1109/TBME.2010.2082539](https://doi.org/10.1109/TBME.2010.2082539)
- Lemm, S., Blankertz, B., Curio, G., & Müller, K.-R. (2005). Spatio-spectral filters for improving the classification of single trial EEG. *IEEE Transactions on Biomedical Engineering*, 52(9), 1541-1548. [DOI: 10.1109/TBME.2005.851521](https://doi.org/10.1109/TBME.2005.851521)
- Dornhege, G., et al. (2006). Combined optimization of spatial and temporal filters for improving brain-computer interfacing. *IEEE Transactions on Biomedical Engineering*, 53(11), 2274-2281. [DOI: 10.1109/TBME.2006.883649](https://doi.org/10.1109/TBME.2006.883649)
- Novi, Q., Guan, C., Dat, T. H., & Xue, P. (2007). Sub-band common spatial pattern (SBCSP) for brain-computer interface. *IEEE/EMBS Conference on Neural Engineering*, 204-207. [DOI: 10.1109/CNE.2007.369647](https://doi.org/10.1109/CNE.2007.369647)
- Ang, K. K., Chin, Z. Y., Wang, C., Guan, C., & Zhang, H. (2012). Filter bank common spatial pattern algorithm on BCI Competition IV datasets 2a and 2b. *Frontiers in Neuroscience*, 6, 39. [DOI: 10.3389/fnins.2012.00039](https://doi.org/10.3389/fnins.2012.00039)
- Arvaneh, M., Guan, C., Ang, K. K., & Quek, C. (2011). Optimizing the channel selection and classification accuracy in EEG-based BCI. *IEEE Transactions on Biomedical Engineering*, 58(6), 1865-1873. [DOI: 10.1109/TBME.2011.2131142](https://doi.org/10.1109/TBME.2011.2131142)
- Yong, X., Ward, R. K., & Birch, G. E. (2008). Robust Common Spatial Patterns for EEG signal preprocessing. *Annual International Conference of the IEEE Engineering in Medicine and Biology Society*, 2087-2090. [DOI: 10.1109/IEMBS.2008.4649604](https://doi.org/10.1109/IEMBS.2008.4649604)
- Samek, W., Vidaurre, C., Müller, K.-R., & Kawanabe, M. (2012). Stationary common spatial patterns for brain-computer interfacing. *Journal of Neural Engineering*, 9(2), 026013. [DOI: 10.1088/1741-2560/9/2/026013](https://doi.org/10.1088/1741-2560/9/2/026013)
- Kawanabe, M., Samek, W., Müller, K.-R., & Vidaurre, C. (2014). Robust common spatial filters with a max-min approach. *Neural Computation*, 26(2), 349-376. [DOI: 10.1162/NECO_a_00544](https://doi.org/10.1162/NECO_a_00544)
- Minsker, S. (2015). Geometric median and robust estimation in Banach spaces. *Bernoulli*, 21(4), 2308-2335. [DOI: 10.3150/14-BEJ645](https://doi.org/10.3150/14-BEJ645)
- Devlaminck, D., Wyns, B., Grosse-Wentrup, M., Otte, G., & Santens, P. (2011). Multisubject learning for common spatial patterns in motor-imagery BCI. *Computational Intelligence and Neuroscience*, 2011, Article 217987. [DOI: 10.1155/2011/217987](https://doi.org/10.1155/2011/217987)
- He, H., & Wu, D. (2020). Transfer learning for brain-computer interfaces: a Euclidean space data alignment approach. *IEEE Transactions on Biomedical Engineering*, 67(2), 399-410. [DOI: 10.1109/TBME.2019.2913914](https://doi.org/10.1109/TBME.2019.2913914)
- Arsigny, V., Fillard, P., Pennec, X., & Ayache, N. (2006). Log-Euclidean metrics for fast and simple calculus on diffusion tensors. *Magnetic Resonance in Medicine*, 56(2), 411-421. [DOI: 10.1002/mrm.20965](https://doi.org/10.1002/mrm.20965)
- Moakher, M. (2005). A differential geometric approach to the geometric mean of symmetric positive-definite matrices. *SIAM Journal on Matrix Analysis and Applications*, 26(3), 735-747. [DOI: 10.1137/S0895479803436937](https://doi.org/10.1137/S0895479803436937)
- Barachant, A., Bonnet, S., Congedo, M., & Jutten, C. (2012). Multiclass brain-computer interface classification by Riemannian geometry. *IEEE Transactions on Biomedical Engineering*, 59(4), 920-928. [DOI: 10.1109/TBME.2011.2172210](https://doi.org/10.1109/TBME.2011.2172210)
