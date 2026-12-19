# Riemannian geometry and adaptive EEG decoding

Four-class motor imagery classification and session transfer based on the covariance geometry of multichannel EEG. The central question is whether alignment of trial covariance distributions reduces the amount of target-session calibration required for a useful decoder.

## Dataset

[BCI Competition IV Dataset 2a](https://www.bbci.de/competition/iv/) contains recordings from nine participants across two sessions. The task consists of left-hand, right-hand, both-feet and tongue imagery. EEG was recorded from 22 channels at 250 Hz, with three additional EOG channels. Each session nominally includes six runs and 288 trials before exclusions. The dataset is accessible through MOABB as [BNCI2014_001](https://moabb.neurotechx.com/docs/generated/moabb.datasets.BNCI2014_001.html).

## Methods

Trial covariances will be estimated in a common sensor coordinate system, with trace normalization and shrinkage considered separately. Classification will use affine-invariant, log-Euclidean and Bures–Wasserstein distances between symmetric positive definite (SPD) matrices. Minimum distance to mean (MDM) provides a direct geometric reference. Tangent-space features will be compared with multiclass logistic regression, shrinkage LDA and CSP-based features.

Adaptation will compare Euclidean alignment, Riemannian recentering, Riemannian Procrustes analysis and CORAL. The distinction between fitting CSP filters to class covariances and classifying the covariance matrices themselves separates this study from Project 01.

## Notebook series

| Notebook | Analysis |
| --- | --- |
| 00 | Data, session partitions and covariance estimation |
| 01 | SPD distances, means and four-class decoding |
| 02 | Cross-session alignment and calibration-size curves |
| 03 | Leave-one-subject-out transfer and negative transfer |
| 04 | Representation geometry and generalization report |

The first session will serve as a training source for the later session. Target-only, source-only, unlabeled calibration and labeled calibration will be evaluated separately, on common held-out trial sets. Covariance reference matrices, adaptation transforms and classifiers will be estimated using the training data and only the permitted calibration subset. The primary metric is subject-level balanced accuracy, with macro-F1 and the calibration-size curves as additional measures.

## Limitations

The comparison assumes compatible EEG channel definitions across participants. Performance may vary across sessions and imagery classes; all nine participants will be accounted for. Methods that use an entire unlabeled target batch will be reported as transductive experiments, separately from inductive transfer.

## References

- Barachant et al. (2012). Multiclass brain-computer interface classification by Riemannian geometry.
- Rodrigues, Jutten and Congedo (2019). Riemannian Procrustes analysis: transfer learning for brain-computer interfaces.
- He and Wu (2020). Transfer learning for brain-computer interfaces: a Euclidean space data alignment approach.
