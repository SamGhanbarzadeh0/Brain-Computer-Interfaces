# Brain-computer interfaces

The first study uses scalp EEG from BCI Competition IV Dataset 1 to compare common spatial patterns (CSP) and statistical classifiers for binary motor imagery. Its four completed notebooks, supporting Python code, numerical results and figures are available below. The table lists the datasets and methods for each study.

## Projects

| Project | Data | Methods and scope | Status |
| --- | --- | --- | --- |
| [01 - Motor Imagery and Spatial Filtering](01%20-%20Motor%20Imagery%20and%20Spatial%20Filtering/) | BCI Competition IV-1 | CSP, covariance regularization, calibration size and classifier comparison | Notebooks 00–03 available |
| [02 - Riemannian Geometry and Adaptive EEG Decoding](02%20-%20Riemannian%20Geometry%20and%20Adaptive%20EEG%20Decoding/) | BCI Competition IV-2a | SPD covariance geometry, tangent-space models, session and subject transfer | - |
| [03 - Event Related Potentials and P300 Communication](03%20-%20Event%20Related%20Potentials%20and%20P300%20Communication/) | BNCI2014_009 | ERP discrimination, xDAWN, character selection and sequential stopping | - |
| [04 - SSVEP and Frequency Encoded Brain Interfaces](04%20-%20SSVEP%20and%20Frequency%20Encoded%20Brain%20Interfaces/) | Wang2016 | Harmonic reference signals, CCA, filter-bank CCA and TRCA | - |
| [05 - Electrocorticography and Continuous Motor Decoding](05%20-%20Electrocorticography%20and%20Continuous%20Motor%20Decoding/) | BCI Competition IV-4 | High-gamma features, lagged regression and finger flexion reconstruction | - |
| [06 - Intracortical Neural Decoding and Motor Neuroprosthetics](06%20-%20Intracortical%20Neural%20Decoding%20and%20Motor%20Neuroprosthetics/) | DANDI 000128 | Population activity, Kalman decoding and preparatory versus movement-related subspaces | - |
| [07 - Neural Manifold Alignment and Decoder Stability](07%20-%20Neural%20Manifold%20Alignment%20and%20Decoder%20Stability/) | DANDI 000688 | Latent dynamics, cross-day alignment, recording drift and calibration efficiency | - |
| [08 - Speech Neuroprosthetics](08%20-%20Speech%20Neuroprosthetics/) | Willett et al. (2023), Dryad | Phoneme and articulatory representation in human intracortical features | - |
| [09 - Asynchronous BCI and Closed Loop Neural Control](09%20-%20Asynchronous%20BCI%20and%20Closed%20Loop%20Neural%20Control/) | BCI Competition IV-1; Project 06 | Sequential state inference, idle detection and simulated cursor control | - |

## Motor imagery

[Project 01](01%20-%20Motor%20Imagery%20and%20Spatial%20Filtering/) includes calibration data preparation, EEG preprocessing and quality control, classical CSP, and regularized CSP. The analyses use nested within-recording trial splits, with results from the four human participants reported separately from the three artificial recordings. Notebooks 04–08 are not yet published.

## Related repositories

- [Electrophysiology](https://github.com/SamGhanbarzadeh0/Electrophysiology)
- [Computational Neuroscience](https://github.com/SamGhanbarzadeh0/Computational-Neuroscience)
- [Machine Learning](https://github.com/SamGhanbarzadeh0/Machine-Learning)
