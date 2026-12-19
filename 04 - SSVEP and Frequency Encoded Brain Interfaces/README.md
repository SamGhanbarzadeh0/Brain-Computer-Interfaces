# SSVEP and frequency-encoded brain interfaces

EEG decoding of steady-state visual evoked potentials (SSVEPs). The study will compare frequency- and phase-sensitive reference models with learned spatial templates, with particular attention to short observation windows and the number of labeled training blocks.

## Dataset

The [Wang2016 benchmark](https://moabb.neurotechx.com/docs/generated/moabb.datasets.Wang2016.html) was recorded from 35 participants using 64 EEG channels at 250 Hz. The original experiment uses 40 frequency-coded targets from 8.0 to 15.8 Hz at 0.2 Hz intervals. The analysis will use the documented block, stimulus phase and onset information.

## Methods

Sinusoidal reference matrices at each target frequency and its harmonics will be used for canonical correlation analysis (CCA). Filter-bank CCA combines correlations across spectral bands, whereas task-related component analysis (TRCA) learns spatial directions from repeated labeled trials. The comparisons will include spectral power, individual templates and ensemble TRCA where the training budget supports them.

The signal window, harmonic count, visual response latency and number of calibration blocks will be varied within development partitions. Short-window replay will use causal signal conditioning so that later samples do not enter an earlier decision.

## Notebook series

| Notebook | Analysis |
| --- | --- |
| 00 | Signal timing, frequency/phase labels and harmonic responses |
| 01 | Reference-based CCA and filter-bank decoding |
| 02 | Individual templates, TRCA and calibration requirements |
| 03 | Selection accuracy, observation duration and information transfer rate |

Complete recording blocks will be held out for evaluation. In addition to 40-target selection accuracy, the study will examine errors between neighboring frequencies and the effect of stimulus and selection duration on communication throughput.

## Limitations

Calibration-free reference decoding and labeled template methods have different data requirements. The evaluation will use the recorded stimulus timing; it cannot measure interactive user adaptation or display-device latency.

## References

- Wang, Chen, Gao and Gao (2017). A benchmark dataset for SSVEP-based brain-computer interfaces. IEEE Transactions on Neural Systems and Rehabilitation Engineering, 25, 1746–1752. [DOI](https://doi.org/10.1109/TNSRE.2016.2627556).
- Chen et al. (2015). Filter bank canonical correlation analysis for implementing a high-speed SSVEP-based brain-computer interface.
- Nakanishi et al. (2018). Enhancing detection of SSVEPs for a high-speed brain speller using task-related component analysis.
