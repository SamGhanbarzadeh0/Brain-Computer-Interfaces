# Intracortical neural decoding and motor neuroprosthetics

Population activity in motor and premotor cortex during delayed reaching. The study combines continuous hand-kinematic decoding with a question about preparatory activity: does the component orthogonal to a fitted movement readout predict subsequent trial-to-trial movement variability beyond the instructed target and task context?

## Dataset

[DANDI 000128, MC_Maze](https://dandiarchive.org/dandiset/000128) contains sorted spiking activity from M1 and dorsal premotor cortex together with behavioral and hand-kinematic recordings of a macaque performing a delayed maze reaching task. The analysis is based on sorted spike times, task variables and kinematics, without additional spike sorting.

## Methods

Spike-count features will be used to compare linear and lagged population readouts, Wiener filtering and a Gaussian Kalman decoder. A Poisson encoding model will characterize the relation between unit activity and measured movement, while low-dimensional representations will be estimated using training-fitted population data.

For the preparatory analysis, let $z$ denote a latent population state and $B$ a movement readout fitted on execution samples. The row space of $B$ defines the movement-readout-potent subspace; its orthogonal complement defines the corresponding null subspace:

$$
P_{\mathrm{pot}}=B^\dagger B,\qquad
P_{\mathrm{null}}=I-P_{\mathrm{pot}}.
$$

Preparatory states from fixed pre-go time windows will be evaluated for their contribution to predicting reaction time after accounting for the known target and maze condition. Peak hand speed and path deviation are secondary outcomes. The comparison will include condition-only, potent, null and combined latent-feature models, with matched-dimensional random subspaces as controls.

## Notebook series

| Notebook | Analysis |
| --- | --- |
| 00 | Sorted units, trial events and movement qualification |
| 01 | Population encoding and continuous kinematic decoders |
| 02 | Preparatory and movement-readout subspaces |
| 03 | Trialwise prediction of reaction time and movement variability |
| 04 | Kinematic reconstruction and decoder export for Project 09 |

All observations from a trial will remain in the same partition; chronological blocks will be used to test temporal sensitivity. The latent representation, movement readout and behavioral predictor will be estimated within training folds. The primary research contrast is the held-out increment in reaction-time prediction $R^2$ when null-space features are added to the condition and potent-feature model. The continuous decoder will be evaluated separately on hand velocity and trajectory reconstruction.

## Limitations

MC_Maze contains one macaque in the cited release. Repeated target and obstacle conditions and reliable go-cue timing are prerequisites for the preparatory analysis. The fitted kinematic null space describes a statistical readout, not the complete neural-to-muscle pathway.

## References

- Kaufman et al. (2014). Cortical activity in the null space: permitting preparation without movement. Nature Neuroscience, 17, 440–448. [DOI](https://doi.org/10.1038/nn.3643).
- [Neural Latents Benchmark: MC_Maze](https://neurallatents.github.io/datasets).
- [DANDI 000128, published release](https://doi.org/10.48324/dandi.000128/0.220113.0400).
