# Electrocorticography and continuous motor decoding

Reconstruction of finger flexion from electrocorticographic activity. The study will examine the contribution of high-gamma power and lower-frequency cortical signals to continuous movement prediction.

## Dataset

[BCI Competition IV Dataset 4](https://www.bbci.de/competition/iv/desc_4.pdf) provides ECoG and synchronized data-glove measurements of finger movement from three participants. Recordings contain 48–64 cortical channels sampled at 1000 Hz. The official evaluation measures Pearson correlation of predicted and recorded finger flexion using the designated fingers.

## Methods

Frequency-resolved features will be extracted from the continuous recordings, including power in the 70–150 Hz high-gamma range and lower-frequency bands. Band-specific envelopes and their past time lags will be used for Wiener filtering, ridge regression, partial least squares and reduced-rank regression. Comparing single-band and combined-band models will help characterize the contribution of each spectral range.

The prescribed training and evaluation intervals will be retained. Raw time will be partitioned before lagged features are constructed, with boundary gaps accounting for filtering and window support. A causal feature branch will be compared with retrospective processing separately.

## Notebook series

| Notebook | Analysis |
| --- | --- |
| 00 | ECoG data and glove timing |
| 01 | Spectral and high-gamma feature extraction |
| 02 | Wiener, ridge and reduced-rank movement reconstruction |
| 03 | Finger-specific errors and frequency contribution |

The official correlation metric will be accompanied by per-finger RMSE and coefficient of determination on held-out samples. Temporal-shift controls and training-mean predictions will help distinguish neural prediction from simple autocorrelation in the recorded movements.

## Limitations

Three participants provide limited evidence for generalization to other individuals. Electrode locations cannot be inferred when the original channel ordering does not retain anatomical correspondence. Recorded movement reconstruction does not measure feedback-dependent prosthetic control.

## References

- [BCI Competition IV, Dataset 4 description and scoring](https://www.bbci.de/competition/iv/desc_4.pdf).
- [BCI Competition IV results](https://www.bbci.de/competition/iv/results/).
