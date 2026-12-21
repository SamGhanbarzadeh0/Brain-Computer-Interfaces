# Comparison of motor imagery decoders

BCI Competition IV Dataset 1 contains four human recordings and three artificial recordings. The comparisons below concern two-class EEG decoding on the four human recordings. The outer test folds contain 40 trials (20 per class); each of the five outer folds uses 160 training trials. Four inner folds select spatial-filter settings and classifier variants. Balanced accuracy is averaged across the five outer folds, 30 classifiers and four participants, giving each participant equal weight. The nominal binary chance level is 50%. The repeated classifiers are not independent observations.

## Spatial, temporal and spectral representation

The 100 Hz classical CSP benchmark in N02 gives 86.79% mean balanced accuracy across 30 classifiers. The regularized CSP analysis in N03 gives 87.64% for the R-CSP estimator and 87.58% for trial-covariance shrinkage; both changes are small relative to the differences among recordings. In N04, trial-shrinkage filter-bank CSP gives 89.06%, whereas delayed CSSP gives 82.04%. This pattern is consistent with useful frequency-specific spatial structure in these trials, but the different filter implementations also differ in feature construction and tuning. A comparison of held-out means cannot isolate a single physiological mechanism.

N05 addresses electrode count. With a fixed budget of 16 sensors, univariate training-fold selection gives 87.13% for shrinkage LDA, compared with 81.75% for random sets of the same size. The channel budget experiment tests a reduced montage after full-montage calibration. It does not establish that the selected electrodes correspond to the anatomical sources of motor imagery.

## Covariance location and within-recording drift

| Estimator | BAcc (%) | Participant SD (pp) | Macro-F1 (%) | AUC | AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classical CSP | 86.88 | 6.83 | 86.81 | 0.927 | 0.919 |
| Huber trial covariance | 87.02 | 6.95 | 86.95 | 0.930 | 0.924 |
| Geometric median of blocks | 87.15 | 5.64 | 87.10 | 0.933 | 0.927 |
| Stationarity penalty | 85.85 | 5.92 | 85.79 | 0.921 | 0.917 |
| Huber + stationarity | 86.33 | 6.45 | 86.25 | 0.926 | 0.926 |

The arithmetic control and the block median give similar clean performance. The combined Huber and stationarity method has a lower mean on the unperturbed recordings but a smaller loss under the stronger training-covariance perturbation. This result concerns a defined numerical contamination experiment, in which a rank-one artifact is mixed with selected training covariances. A label-shuffle control gives mean BAcc between 49.60% and 50.38% across the five N06 methods. The chronological penalty uses early and late training trials from the same recording.

## Donor information and calibration

| Estimator | BAcc (%) | Participant SD (pp) | Macro-F1 (%) | AUC | AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Target-only CSP | 86.88 | 6.83 | 86.81 | 0.927 | 0.919 |
| Donor-only CSP | 65.75 | 10.96 | 61.05 | 0.752 | 0.761 |
| Donor covariance shrinkage | 87.37 | 7.87 | 87.30 | 0.930 | 0.926 |
| Euclidean alignment | 87.85 | 6.25 | 87.79 | 0.938 | 0.936 |
| Donor subspace penalty | 85.60 | 8.82 | 85.51 | 0.917 | 0.912 |

The donor-only condition has a mean BAcc of 65.75%, with a participant SD of 10.96 points. Euclidean alignment improves the average over target-only CSP by 0.98 points, but one participant (a) loses 3.30 points. At ten target training trials per class, the mean BAcc with shrinkage LDA is 69.25% for target-only CSP, 72.75% for covariance shrinkage, 72.12% for Euclidean alignment and 75.17% for the subspace penalty. The ordering changes as the calibration set increases. At 80 trials per class, Euclidean alignment gives 88.12% and target-only CSP 87.50%. The donor-only and calibrated conditions answer different questions because the latter use labeled target trials.

## Geometry and ridge matching

| Estimator | BAcc (%) | Participant SD (pp) | Macro-F1 (%) | AUC | AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classical CSP | 86.88 | 6.83 | 86.81 | 0.927 | 0.919 |
| Ridge-matched CSP | 87.08 | 6.96 | 87.01 | 0.928 | 0.920 |
| Log-Euclidean mean | 87.47 | 8.51 | 87.38 | 0.928 | 0.922 |
| Huber log mean | 87.35 | 8.64 | 87.26 | 0.927 | 0.921 |
| Affine-invariant block mean | 87.87 | 7.72 | 87.81 | 0.935 | 0.927 |
| Geodesic shrinkage | 86.97 | 6.96 | 86.91 | 0.928 | 0.920 |
| Isotropic shrinkage | 86.86 | 8.93 | 86.75 | 0.928 | 0.923 |

With full calibration the affine-invariant block estimator has the largest mean among the seven N08 methods. Ridge-matched arithmetic covariance alone gives 87.08%, so the difference between the affine-invariant and ridge-matched means is 0.80 points. At low calibration, the log-Huber estimator gives 73.54% with shrinkage LDA and ten training trials per class, compared with 69.12% for ridge-matched arithmetic covariance. The separation is smaller at 80 trials per class (88.25% versus 87.62%). Both the cohort size and the variability between participants limit the interpretation of these contrasts. The fixed-weight label-shuffle means range from 48.72% to 50.70% across the seven methods.

![Participant-level balanced accuracy](../Figures/Comparison/Participant_Balanced_Accuracy.png)

## Numerical sources

The tables for N06-N08 use the mean of the 30 subject-classifier rows per participant and estimator, followed by the mean and sample SD across the four participants. Macro-F1, AUC and average precision use the same participant weighting; AUC and average precision are computed within outer test folds. Earlier results are taken from the corresponding [N02-N05 sections](../README.md#results).

- [N06 subject diagnostics](../Results/N06/N06_BCI_MI_Subject_Diagnostics.csv), [calibration](../Results/N06/N06_BCI_MI_LowCalibration.csv), [contamination](../Results/N06/N06_BCI_MI_Training_Contamination.csv).
- [N07 subject diagnostics](../Results/N07/N07_BCI_MI_Subject_Diagnostics.csv), [transfer contrasts](../Results/N07/N07_BCI_MI_Transfer_Delta_vs_TargetOnly.csv), [calibration](../Results/N07/N07_BCI_MI_LowCalibration.csv).
- [N08 subject diagnostics](../Results/N08/N08_BCI_MI_Subject_Diagnostics.csv), [paired N02 comparison](../Results/N08/N08_BCI_MI_Paired_N02_Comparison.csv), [mechanism contrasts](../Results/N08/N08_BCI_MI_Mechanism_Control_Deltas.csv), [calibration](../Results/N08/N08_BCI_MI_LowCalibration.csv).

## Limitations

The cohort comprises four independent human recordings. The classifier and calibration repetitions cannot substitute for additional participants, and differences between methods are descriptive. The nominal chance level is a reference, not a finite-sample significance threshold. The calibration trials and zero-phase preprocessing concern offline within-recording classification. Task-matched donor transfer does not establish cross-session or cross-task performance; the covariance contamination is simulated, and the bounded affine-invariant iteration is not guaranteed to reach the intrinsic mean.
