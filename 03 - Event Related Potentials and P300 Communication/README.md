# Event-related potentials and P300 communication

Visual target detection and character selection from EEG in a P300 speller. Repeated flash responses provide sequential evidence about the intended character, but each additional flash also increases selection time. The comparison will examine this trade-off under fixed-repetition and adaptive stopping rules.

## Dataset

[BNCI2014_009](https://moabb.neurotechx.com/docs/generated/moabb.datasets.BNCI2014_009.html) contains P300 recordings from ten participants over three sessions, using 16 EEG channels at 256 Hz. The grid-speller condition targets one of 36 characters. Character-level evaluation requires original flash-group, repetition and target identities alongside the binary target/non-target labels.

## Methods

Time-domain features and shrinkage LDA will provide the flash-level reference. xDAWN spatial filters will be compared with conventional temporal features, regularized logistic regression and an xDAWN covariance representation on the SPD manifold. The evaluation will retain the target prevalence of the recorded stream.

Calibrated flash likelihood ratios will be accumulated for each candidate character according to the flashed group. A sequential policy will stop when the confidence and score separation reach thresholds estimated from development selections. Fixed-repetition decoding provides a reference at comparable character accuracy.

## Notebook series

| Notebook | Analysis |
| --- | --- |
| 00 | Flash timing, event labels and ERP waveforms |
| 01 | Spatiotemporal features, xDAWN and classification |
| 02 | Character evidence accumulation and stopping policies |
| 03 | Communication accuracy, duration and information transfer rate |

All flashes belonging to a character selection will stay in the same partition. The flash-level measures will include ROC-AUC, average precision and balanced accuracy. Character selection will be assessed separately using accuracy, coverage, selection duration and information transfer rate, including cue and inter-selection time where documented.

## Limitations

The character and stopping analyses depend on recovering the original stimulus-group identifiers and timing. A binary epoch loader alone cannot establish speller performance. The design uses recorded EEG rather than testing an interactive human speller.

## References

- Farwell and Donchin (1988). Talking off the top of your head: toward a mental prosthesis utilizing event-related brain potentials.
- Rivet et al. (2009). xDAWN algorithm to enhance evoked potentials: application to brain-computer interface.
