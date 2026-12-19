# Speech neuroprosthetics

The neural representation of attempted phoneme production and articulatory movements in human intracortical recordings. The analysis will examine the information available in short neural observation windows and the structure of phoneme classification errors.

## Dataset

The public [Dryad dataset](https://doi.org/10.5061/dryad.x69p8czpq) accompanying Willett et al. (2023) includes recordings from a participant in an implanted speech neuroprosthesis study. The tuning-task archive contains derived intracortical features, including 20 ms binned threshold crossings and spike-band power where supplied. Features associated with ventral area 6 and area 44 will be analyzed using the documented array assignments.

The tuning tasks will form the initial dataset. Phoneme and instructed orofacial movements will be treated as distinct experimental tasks.

## Methods

Trial-level features and temporal windows will be compared using Gaussian naive Bayes, shrinkage LDA and multinomial logistic regression. Population geometry will be examined with PCA and cross-validated distances between class representations. Area comparisons will use matched channel counts where the recordings support them, and neural error structure will be related to predefined articulatory categories.

A hidden Markov model may extend the analysis to temporal sequences if verified ordered labels and timing are available. Isolated phoneme discrimination will be reported separately from speech sequence decoding.

## Notebook series

| Notebook | Analysis |
| --- | --- |
| 00 | Tuning-task labels, recording blocks and feature definitions |
| 01 | Articulatory tuning and representation geometry |
| 02 | Phoneme and orofacial movement classification |
| 03 | Temporal analysis and cross-session transfer |

Training and evaluation will use disjoint recording blocks or sessions. The primary measures are balanced accuracy, macro-F1 and class confusion under held-out evaluation. Comparisons across windows and cortical arrays will control for feature dimension and calibration size.

## Limitations

The source contains one human participant and derived channel-level features. It does not provide identified spike-sorted neurons. Claims about sentence transcription would require suitable sequence-level reference labels and a separate evaluation protocol.

## References

- Willett et al. (2023). A high-performance speech neuroprosthesis. Nature. [DOI](https://doi.org/10.1038/s41586-023-06377-x).
- [Original data and analysis implementation](https://github.com/fwillett/speechBCI).
