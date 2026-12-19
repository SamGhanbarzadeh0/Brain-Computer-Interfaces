# Asynchronous BCI and closed-loop neural control

Continuous neural decoding with idle-state detection and uncertainty-aware command selection. An asynchronous decoder must distinguish periods of intentional control from rest while limiting false activations, missed commands and decision delay.

## Data and control task

The continuous evaluation recordings of [BCI Competition IV Dataset 1](https://www.bbci.de/competition/iv/desc_1.html) contain two motor imagery states and intervening idle intervals. The organizer evaluates a continuous signed output using mean squared error relative to the target states, with the specified transient periods excluded. Human and artificial recordings will be reported separately.

A second application will use the causal velocity decoder developed in [Project 06](../06%20-%20Intracortical%20Neural%20Decoding%20and%20Motor%20Neuroprosthetics/) in a simulated two-dimensional cursor-control task.

## Methods

A memoryless classifier will serve as the reference for a discrete hidden Markov model (HMM), sequential likelihood-ratio decisions and selective command issuance. The same sequential decision layer will be evaluated in the EEG and simulated cursor settings. The EEG branch will use trailing windows and causal filtering; the cursor simulation will use an explicit observation and plant model so that the generated neural observations respond to the simulated cursor state.

The policy will issue a command only when there is sufficient evidence of intentional control. Activation and release thresholds, dwell time and confidence calibration will be selected using development data. If independent idle calibration labels are unavailable, alternative rejection and labeled development protocols will be distinguished from the organizer's calibration-only evaluation.

## Notebook series

| Notebook | Analysis |
| --- | --- |
| 00 | Continuous EEG and causal feature construction |
| 01 | HMM filtering and idle detection |
| 02 | Selective decisions and official continuous scoring |
| 03 | Feedback-coupled cursor simulation |
| 04 | Command errors, latency and noise sensitivity |

The recorded EEG measures will include the official MSE, false activation episodes per minute of idle time, active coverage and detection delay. The simulated controller will be evaluated on target acquisition, trajectory error and displacement during idle periods under matched observations and disturbance conditions.

## Limitations

EEG replay uses archived observations. The cursor model will simulate feedback, not record a person controlling a device. Since the calibration recordings have binary cued imagery labels, the idle-state evaluation must state how its independent training examples were obtained.

## References

- [BCI Competition IV, Dataset 1](https://www.bbci.de/competition/iv/desc_1.html).
- [BCI Competition IV results and evaluation labels](https://www.bbci.de/competition/iv/results/).
- Rabiner (1989). A tutorial on hidden Markov models and selected applications in speech recognition.
