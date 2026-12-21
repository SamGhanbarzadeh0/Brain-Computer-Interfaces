import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import sosfiltfilt

ROOT = Path(os.getenv("BCI_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "Code"))

from BCI_MI_Data_Prep import (
    EXPECTED_CLASSES, FS_100HZ, FS_1000HZ, N_CHANNELS, N_TRIALS, SUBJECTS,
)
from BCI_MI_Preprocessing import (
    BANDPASS_HZ, BANDPASS_ORDER, PREPOST_PAD_S,
    compute_trial_qc, compute_marker_alignment, extract_padded_context,
    make_bandpass_sos, make_qc_highpass_sos, preprocess_context,
    validate_context_margins,
)


RATES = (FS_100HZ, FS_1000HZ)
RESULTS = ROOT / "Results" / "N01"


def test_car_commutes_with_bandpass():
    rng = np.random.default_rng(1101)
    for fs in RATES:
        raw = rng.standard_normal((N_CHANNELS, 6 * fs)) + np.linspace(-900, 900, N_CHANNELS)[:, None]
        sos = make_bandpass_sos(fs)
        car_first = sosfiltfilt(sos, raw - raw.mean(axis=0, keepdims=True), axis=1)
        filter_first = sosfiltfilt(sos, raw, axis=1)
        filter_first -= filter_first.mean(axis=0, keepdims=True)
        assert np.max(np.abs(car_first - filter_first)) < 1e-6


def test_bandpass_response():
    for fs in RATES:
        t = np.arange(6 * fs) / fs
        source = np.zeros((N_CHANNELS, len(t)))
        source[0] = 100 * np.sin(2 * np.pi * 10 * t) + 100 * np.sin(2 * np.pi * 40 * t)
        sos = make_bandpass_sos(fs)
        assert sos.shape[0] == BANDPASS_ORDER
        filtered = preprocess_context(source, fs, sos)
        assert filtered.shape == (N_CHANNELS, 4 * fs)
        assert filtered.dtype == np.float32
        core_t = np.arange(4 * fs) / fs
        sel = (core_t >= 1) & (core_t < 3)
        amp10 = abs(np.mean(filtered[0, sel] * np.exp(-2j * np.pi * 10 * core_t[sel]))) * 2
        amp40 = abs(np.mean(filtered[0, sel] * np.exp(-2j * np.pi * 40 * core_t[sel]))) * 2
        assert amp10 > 0.1
        assert amp40 < 0.4 * amp10


def test_highpass_removes_constant_offset():
    for fs in RATES:
        dc = np.full((N_CHANNELS, 6 * fs), 12000.0)
        filtered = preprocess_context(dc, fs, make_qc_highpass_sos(fs), car=False)
        assert np.max(np.abs(filtered)) < 1e-3


def test_context_extraction_and_bounds():
    fs = FS_100HZ
    cnt = np.arange(1600 * N_CHANNELS).reshape(1600, N_CHANNELS)
    context = extract_padded_context(cnt, 200, fs)
    np.testing.assert_array_equal(context, cnt[100:700].T)
    for start in (0, 1200):
        try:
            extract_padded_context(cnt, start, fs)
        except ValueError:
            continue
        raise AssertionError("Missing context was accepted.")


def test_context_margins():
    fs = FS_100HZ
    row = validate_context_margins([101, 701], 1200, fs, "a")
    assert row["min_intertrial_gap_seconds"] == 2.0
    for markers in ([100, 701], [101, 600], [101, 700], [101, 702]):
        try:
            validate_context_margins(markers, 1200, fs, "a")
        except ValueError:
            continue
        raise AssertionError("Invalid trial margins were accepted.")


def test_nonfinite_and_missing_context():
    fs = FS_100HZ
    context = np.zeros((N_CHANNELS, 6 * fs))
    context[0, 1] = np.nan
    for bad in (context, context[:, fs:5 * fs]):
        try:
            preprocess_context(bad, fs, make_bandpass_sos(fs))
        except ValueError:
            continue
        raise AssertionError("Invalid context was accepted.")
    try:
        extract_padded_context(context.T, fs, fs)
    except ValueError:
        return
    raise AssertionError("Nonfinite recording samples were accepted.")


def test_artifact_screening_keeps_trials():
    fs = FS_100HZ
    context = np.zeros((N_CHANNELS, 6 * fs))
    raw = context[:, fs:5 * fs]
    sos = make_qc_highpass_sos(fs)
    human = compute_trial_qc(raw, context, "a", 0, fs, -1, sos)
    artificial = compute_trial_qc(raw, context, "c", 0, fs, -1, sos)
    assert human["n_flat_channels_heuristic"] == N_CHANNELS
    assert human["qc_flag_screening_only"]
    assert not artificial["qc_flag_screening_only"]
    assert human["trial_retained"] and artificial["trial_retained"]


def test_marker_alignment():
    row = compute_marker_alignment("a", np.array([1, 101]), np.array([1, 1031]))
    np.testing.assert_allclose(row["marker_offset_ms_median"], 15.0)
    np.testing.assert_allclose(row["marker_offset_ms_max"], 30.0)
    assert row["marker_offset_gt_20ms"] == 1


def test_saved_preprocessed_caches():
    if not (RESULTS / "Cached Epochs").is_dir():
        import pytest
        pytest.skip("Run Notebook 01 to create preprocessed epochs.")
    subject_qc = pd.read_csv(RESULTS / "N01_BCI_MI_Subject_QC.csv")
    rates = sorted(subject_qc.sampling_hz.unique())
    assert FS_100HZ in rates
    assert len(subject_qc) == len(SUBJECTS) * len(rates)
    assert (subject_qc.trials_retained == N_TRIALS).all()
    for fs in rates:
        for subject in SUBJECTS:
            name = f"N01_BCI_MI_Subject_{subject}_8-30Hz_CAR_{fs}Hz.npz"
            with np.load(RESULTS / "Cached Epochs" / name, allow_pickle=False) as data:
                assert data["X"].shape == (N_TRIALS, N_CHANNELS, 4 * fs)
                assert data["X"].dtype == np.float32
                assert np.isfinite(data["X"]).all()
                assert data["y"].dtype == np.int8
                np.testing.assert_array_equal(np.unique(data["y"], return_counts=True)[1], [100, 100])
                assert tuple(data["task_names"]) == EXPECTED_CLASSES[subject]
                assert data["fs"].tolist() == [fs]
                assert data["unit"].tolist() == ["uV"]
                np.testing.assert_array_equal(data["filter_hz"], BANDPASS_HZ)
                assert data["filter_order"].tolist() == [BANDPASS_ORDER]
                assert data["context_pad_seconds"].tolist() == [PREPOST_PAD_S]
                assert data["car_applied"].tolist() == [True]
                assert data["marker_matlab_1based"].dtype == np.int64
    trial_qc = pd.read_csv(RESULTS / "N01_BCI_MI_Trial_Artifact_QC.csv")
    assert len(trial_qc) == N_TRIALS * len(SUBJECTS) * len(rates)
    assert trial_qc.trial_retained.all()
    counts = trial_qc.groupby(["sampling_hz", "subject"]).qc_flag_screening_only.sum()
    np.testing.assert_array_equal(counts, subject_qc.screening_flags)
    for name, count in (("PSD_QC", 20), ("Filter_Ablation", 160), ("Context_Margins", 1)):
        table = pd.read_csv(RESULTS / f"N01_BCI_MI_{name}.csv")
        assert len(table) == count * len(SUBJECTS) * len(rates)
    if FS_1000HZ in rates:
        assert len(pd.read_csv(RESULTS / "N01_BCI_MI_Marker_Alignment.csv")) == len(SUBJECTS)
