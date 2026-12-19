# Neural manifold alignment and decoder stability

Longitudinal motor decoding with variance-based and behavior-aware latent representations across recording days. The principal outcome is calibration efficiency: how much labeled activity from a later session is needed to recover a useful decoder under changes in the recorded neural population?

## Dataset

[DANDI 000688](https://dandiarchive.org/dandiset/000688) contains longitudinal motor and premotor cortical spiking recordings and behavioral data from macaques performing reaching tasks. The study will select sessions with compatible tasks and documented recording dates. Sorted unit identifiers will be treated as session-specific unless electrode or unit correspondence is established.

## Methods

PCA and factor analysis will provide variance-based representations; reduced-rank regression and preferential subspace identification (PSID) will provide behavior-aware alternatives. Paired latent anchors from eligible calibration trials will be aligned using orthogonal Procrustes and canonical correlation analysis.

For centered paired source and target representations $Z_s$ and $Z_t$, orthogonal alignment minimizes

$$
\min_{R^\top R=I}\left\|Z_t R-Z_s\right\|_F^2.
$$

The representation families will be compared at matched latent rank, decoder class and access to target calibration labels. A PCA decoder recalibrated with the same behavioral labels will provide an additional reference. Natural between-session changes will be reported separately from simulated unit dropout, changes in feature gain and controlled latent transformations.

## Notebook series

| Notebook | Analysis |
| --- | --- |
| 00 | Session inventory, task correspondence and chronological partitions |
| 01 | PCA, reduced-rank regression and behavior-relevant dynamics |
| 02 | Cross-day alignment and matched-calibration curves |
| 03 | Natural recording changes and simulated unit loss |
| 04 | Decoder stability and longitudinal evaluation |

Calibration prefixes will be disjoint from the hidden evaluation portion of each target session. The primary comparison will summarize held-out motor decoding $R^2$ across a common calibration-budget grid. Secondary analyses will examine the trial budget needed to reach a specified score, the effect of session separation and the proportion of negative-transfer cases.

## Limitations

CCA based on condition-matched anchors may require target task labels; this access must enter the stated calibration budget. The available recordings alone cannot establish the physical cause of recording drift. Between-day comparisons sharing an animal or recording session will be treated as dependent observations.

## References

- Gallego et al. (2020). Long-term stability of cortical population dynamics underlying consistent behavior. Nature Neuroscience, 23, 260–270. [DOI](https://doi.org/10.1038/s41593-019-0555-4).
- Sani et al. (2021). Modeling behaviorally relevant neural dynamics enabled by preferential subspace identification. Nature Neuroscience, 24, 140–149. [DOI](https://doi.org/10.1038/s41593-020-00733-0).
- [DANDI 000688, published release](https://doi.org/10.48324/dandi.000688/0.250122.1735).
