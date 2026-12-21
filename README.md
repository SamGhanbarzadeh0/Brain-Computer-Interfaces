# Brain-computer interfaces

Studies in brain-computer interfaces using EEG, electrocorticography and intracortical recordings. The motor imagery study uses a common EEG dataset to compare spatial filters, spectral features, electrode selection, covariance estimators and transfer learning. The nine notebooks include numerical results and figures.

## Projects

| Project | Data | Methods and scope | Status |
| --- | --- | --- | --- |
| [01 - Motor Imagery and Spatial Filtering](01%20-%20Motor%20Imagery%20and%20Spatial%20Filtering/) | BCI Competition IV-1 | CSP, regularized and spectral filters, electrode selection, covariance geometry and transfer | Notebooks 00-08 available |
| [02 - Riemannian Geometry and Adaptive EEG Decoding](02%20-%20Riemannian%20Geometry%20and%20Adaptive%20EEG%20Decoding/) | BCI Competition IV-2a | SPD covariance geometry, tangent-space models, session and subject transfer | - |
| [03 - Event Related Potentials and P300 Communication](03%20-%20Event%20Related%20Potentials%20and%20P300%20Communication/) | BNCI2014_009 | ERP discrimination, xDAWN, character selection and sequential stopping | - |
| [04 - SSVEP and Frequency Encoded Brain Interfaces](04%20-%20SSVEP%20and%20Frequency%20Encoded%20Brain%20Interfaces/) | Wang2016 | Harmonic reference signals, CCA, filter-bank CCA and TRCA | - |
| [05 - Electrocorticography and Continuous Motor Decoding](05%20-%20Electrocorticography%20and%20Continuous%20Motor%20Decoding/) | BCI Competition IV-4 | High-gamma features, lagged regression and finger flexion reconstruction | - |
| [06 - Intracortical Neural Decoding and Motor Neuroprosthetics](06%20-%20Intracortical%20Neural%20Decoding%20and%20Motor%20Neuroprosthetics/) | DANDI 000128 | Population activity, Kalman decoding and preparatory versus movement-related subspaces | - |
| [07 - Neural Manifold Alignment and Decoder Stability](07%20-%20Neural%20Manifold%20Alignment%20and%20Decoder%20Stability/) | DANDI 000688 | Latent dynamics, cross-day alignment, recording drift and calibration efficiency | - |
| [08 - Speech Neuroprosthetics](08%20-%20Speech%20Neuroprosthetics/) | Willett et al. (2023), Dryad | Phoneme and articulatory representation in human intracortical features | - |
| [09 - Asynchronous BCI and Closed Loop Neural Control](09%20-%20Asynchronous%20BCI%20and%20Closed%20Loop%20Neural%20Control/) | BCI Competition IV-1; Project 06 | Sequential state inference, idle detection and simulated cursor control | - |

## Motor imagery

[Project 01](01%20-%20Motor%20Imagery%20and%20Spatial%20Filtering/) examines how the choice of spatial filter, frequency band and electrode set affects binary motor imagery decoding. Classical CSP serves as the reference for regularization, spectral and sparse filters, covariance estimation and transfer. The comparisons use nested within-recording trial splits and a common registry of 30 classifiers. The four human recordings are reported separately from the three artificial recordings.

The table gives selected method means from the seven classifier benchmarks. Each value averages 30 classifiers across four human recordings at 100 Hz using nested within-recording binary trial splits (nominal chance: 50%). The largest observed means within a notebook are descriptive, not independently selected models.

| Notebook | Method | Mean BAcc (%) |
| --- | --- | ---: |
| 02 | Classical CSP | 86.79 |
| 03 | R-CSP (Lu et al.) | 87.64 |
| 04 | Trial-shrinkage filter-bank CSP | 89.06 |
| 05 | Univariate electrode selection | 86.13 |
| 06 | Geometric median of training blocks | 87.15 |
| 07 | Pairwise Euclidean alignment | 87.85 |
| 08 | Affine-invariant block mean | 87.87 |

![Participant-level comparison of covariance and transfer methods](01%20-%20Motor%20Imagery%20and%20Spatial%20Filtering/Figures/Comparison/Participant_Balanced_Accuracy.png)

![Frequency-band selection in filter-bank CSP](01%20-%20Motor%20Imagery%20and%20Spatial%20Filtering/Figures/N04/N04_BCI_MI_TrainingOnly_Selected_Bands.png)

![Electrode selection frequencies](01%20-%20Motor%20Imagery%20and%20Spatial%20Filtering/Figures/N05/N05_BCI_MI_Human_Selected_Channel_Frequencies.png)

![Effect of training covariance contamination](01%20-%20Motor%20Imagery%20and%20Spatial%20Filtering/Figures/N06/N06_BCI_MI_Train_Contamination_BAcc_Delta.png)

![Calibration sensitivity across covariance geometries](01%20-%20Motor%20Imagery%20and%20Spatial%20Filtering/Figures/N08/N08_BCI_MI_LowCalibration_With_N02_Reference.png)

The [project results](01%20-%20Motor%20Imagery%20and%20Spatial%20Filtering/#results) contain per-method tables, participant comparisons and fold-level ROC and precision-recall curves. The [comparative report](01%20-%20Motor%20Imagery%20and%20Spatial%20Filtering/Report/Decoding_Comparison.md) discusses the observed differences and the calibration and control experiments.

## Related repositories

- [Electrophysiology](https://github.com/SamGhanbarzadeh0/Electrophysiology)
- [Computational Neuroscience](https://github.com/SamGhanbarzadeh0/Computational-Neuroscience)
- [Machine Learning](https://github.com/SamGhanbarzadeh0/Machine-Learning)
