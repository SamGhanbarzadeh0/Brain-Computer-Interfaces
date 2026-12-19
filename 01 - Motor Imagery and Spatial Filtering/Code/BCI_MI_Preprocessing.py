import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, welch

from BCI_MI_Data_Prep import (
    ARTIFICIAL_SUBJECTS,
    EPOCH_DURATION_S,
    EXPECTED_CLASSES,
    FS_100HZ,
    FS_1000HZ,
    N_CHANNELS,
    N_TRIALS,
    SUBJECTS,
    UV_PER_COUNT,
    find_subject_mat,
    load_subject_100hz,
)


HUMAN_SUBJECTS = set(SUBJECTS) - ARTIFICIAL_SUBJECTS
BANDPASS_HZ = (8.0, 30.0)
BANDPASS_ORDER = 2
PREPOST_PAD_S = 1.0
QC_HIGHPASS_HZ = 0.5
QC_HIGHPASS_ORDER = 2
PTP_FLAT_UV = 0.5
PTP_HIGH_UV = 500.0
ABS_HIGH_UV = 500.0
PSD_BANDS = {"mu": (8.0, 13.0), "beta": (13.0, 30.0)}
PSD_QC_TRIALS = 20


def load_subject_recording(folder, subject, fs):
    """Read calibration data and marker information at the requested rate."""
    if fs == FS_100HZ:
        return load_subject_100hz(folder, subject)
    if fs != FS_1000HZ:
        raise ValueError("Expected a 100 or 1000 Hz recording.")

    path = find_subject_mat(folder, subject, fs)
    mat = loadmat(
        path, squeeze_me=True, struct_as_record=False,
        variable_names=["cnt", "mrk", "nfo"],
    )
    cnt = np.asarray(mat["cnt"])
    nfo = mat["nfo"]
    markers = np.asarray(mat["mrk"].pos, dtype=np.int64).ravel()
    labels = np.asarray(mat["mrk"].y, dtype=np.int64).ravel()
    channels = [str(ch).strip() for ch in np.asarray(nfo.clab).ravel()]
    classes = tuple(str(name).strip().lower() for name in np.asarray(nfo.classes).ravel())

    if float(nfo.fs) != fs or cnt.ndim != 2 or cnt.shape[1] != N_CHANNELS:
        raise ValueError(f"Unexpected recording shape or sample rate: {subject}")
    if not np.issubdtype(cnt.dtype, np.number):
        raise ValueError("Expected numeric EEG samples.")
    if len(channels) != N_CHANNELS or len(set(channels)) != N_CHANNELS:
        raise ValueError(f"Unexpected channel names: {subject}")
    if classes != EXPECTED_CLASSES[subject]:
        raise ValueError(f"Unexpected task pair: {subject}")
    if len(markers) != N_TRIALS or len(labels) != N_TRIALS:
        raise ValueError(f"Expected {N_TRIALS} markers and labels.")
    if (labels == -1).sum() != 100 or (labels == 1).sum() != 100:
        raise ValueError(f"Expected balanced binary labels: {subject}")

    return {
        "subject": subject, "path": path, "cnt": cnt,
        "positions_1based": markers, "labels": labels,
        "fs_hz": fs, "channel_names": channels, "classes": classes,
    }


def make_bandpass_sos(fs, order=BANDPASS_ORDER):
    if fs not in (FS_100HZ, FS_1000HZ):
        raise ValueError("Expected 100 or 1000 Hz.")
    return butter(order, BANDPASS_HZ, btype="bandpass", fs=fs, output="sos")


def make_qc_highpass_sos(fs):
    return butter(QC_HIGHPASS_ORDER, QC_HIGHPASS_HZ, btype="highpass", fs=fs, output="sos")


def extract_padded_context(cnt, start, fs):
    """Extract real samples around a zero-based trial onset."""
    n_samples = int(EPOCH_DURATION_S * fs)
    pad = int(PREPOST_PAD_S * fs)
    if cnt.ndim != 2 or cnt.shape[1] != N_CHANNELS:
        raise ValueError("Expected samples by EEG channels.")
    if start - pad < 0 or start + n_samples + pad > len(cnt):
        raise ValueError("Not enough recording samples around the trial.")

    context = np.asarray(cnt[start - pad:start + n_samples + pad].T, dtype=np.float64)
    if not np.isfinite(context).all():
        raise ValueError("Nonfinite EEG samples.")
    return context


def validate_context_margins(markers, n_samples, fs, subject):
    """Check that padded segments stay within the recording and do not overlap."""
    starts = np.asarray(markers, dtype=np.int64) - 1
    trial_samples = int(EPOCH_DURATION_S * fs)
    pad = int(PREPOST_PAD_S * fs)
    if starts.ndim != 1 or len(starts) < 2:
        raise ValueError("Expected at least two trial markers.")
    gaps = np.diff(starts) - trial_samples
    if gaps.min() < 2 * pad:
        raise ValueError(f"Padded segments overlap: {subject}")
    if starts[0] < pad or starts[-1] + trial_samples + pad > n_samples:
        raise ValueError(f"Missing real context: {subject}")
    return {
        "subject": subject,
        "sampling_hz": fs,
        "min_intertrial_gap_seconds": float(gaps.min() / fs),
        "first_precontext_seconds": float(starts[0] / fs),
        "last_postcontext_seconds": float((n_samples - starts[-1] - trial_samples) / fs),
        "context_pad_seconds": PREPOST_PAD_S,
        "overlaps_annotated_trials": False,
    }


def preprocess_context(context, fs, sos, car=True):
    """Filter a six-second raw-count segment and return its central four seconds."""
    pad = int(PREPOST_PAD_S * fs)
    n_samples = int(EPOCH_DURATION_S * fs)
    if context.shape != (N_CHANNELS, n_samples + 2 * pad):
        raise ValueError("Expected a trial with real pre- and post-context.")
    if not np.isfinite(context).all():
        raise ValueError("Nonfinite EEG context.")

    signal = np.asarray(context, dtype=np.float64) * UV_PER_COUNT
    filtered = sosfiltfilt(sos, signal, axis=1)
    if car:
        filtered -= filtered.mean(axis=0, keepdims=True)
    return np.asarray(filtered[:, pad:pad + n_samples], dtype=np.float32)


def compute_trial_qc(raw, context, subject, trial_id, fs, label, qc_sos):
    """Measure amplitude on the high-pass signal without dropping trials."""
    qc = preprocess_context(context, fs, qc_sos, car=False)
    raw_uv = np.asarray(raw, dtype=np.float64) * UV_PER_COUNT
    if not np.isfinite(raw_uv).all():
        raise ValueError("Nonfinite source samples.")

    ptp = np.ptp(qc, axis=1)
    flat = int((ptp < PTP_FLAT_UV).sum())
    high_ptp = int((ptp > PTP_HIGH_UV).sum())
    max_abs = float(np.max(np.abs(qc)))
    flag = subject in HUMAN_SUBJECTS and (flat > 0 or high_ptp > 0 or max_abs > ABS_HIGH_UV)
    return {
        "subject": subject,
        "recording_type": "human" if subject in HUMAN_SUBJECTS else "synthetic",
        "sampling_hz": fs, "trial_id": trial_id, "label_code": int(label),
        "min_channel_ptp_uV": float(ptp.min()),
        "median_channel_ptp_uV": float(np.median(ptp)),
        "max_channel_ptp_uV": float(ptp.max()),
        "max_absolute_uV": max_abs,
        "raw_max_absolute_uV_before_HP": float(np.max(np.abs(raw_uv))),
        "n_flat_channels_heuristic": flat,
        "n_high_ptp_channels_heuristic": high_ptp,
        "qc_flag_screening_only": bool(flag), "trial_retained": True,
    }


def compute_spectral_qc(context, fs, subject, trial_id, qc_sos):
    """Summarize the median channel Welch spectrum in the mu and beta bands."""
    qc = preprocess_context(context, fs, qc_sos, car=False)
    freq, psd = welch(qc, fs=fs, nperseg=min(int(fs * 2), qc.shape[-1]), axis=-1)
    psd = np.median(psd, axis=0)
    row = {"subject": subject, "sampling_hz": int(fs), "trial_id": int(trial_id)}
    for name, (low, high) in PSD_BANDS.items():
        band = (freq >= low) & (freq < high)
        row[f"{name}_median_PSD_uV2_per_Hz"] = float(np.median(psd[band]))

    ratio = np.nan
    if fs == FS_1000HZ:
        line = (freq >= 49) & (freq <= 51)
        flank = ((freq >= 45) & (freq <= 47)) | ((freq >= 53) & (freq <= 55))
        ratio = float(np.mean(psd[line]) / (np.mean(psd[flank]) + 1e-20))
    row["line50_to_flank_ratio"] = ratio
    return row


def compute_filter_ablation(raw, context, fs, subject, trial_id):
    """Compare filter order and real context using float64 RMS differences."""
    pad = int(PREPOST_PAD_S * fs)
    n_samples = int(EPOCH_DURATION_S * fs)
    raw_uv = np.asarray(raw, dtype=np.float64) * UV_PER_COUNT
    raw_car = raw_uv - raw_uv.mean(axis=0, keepdims=True)
    methods = {}

    for order in (2, 4):
        sos = make_bandpass_sos(fs, order)
        padded = sosfiltfilt(sos, np.asarray(context, dtype=np.float64) * UV_PER_COUNT, axis=1)
        padded -= padded.mean(axis=0, keepdims=True)
        methods[f"padded_order{order}"] = padded[:, pad:pad + n_samples]
        methods[f"epoch_order{order}"] = sosfiltfilt(sos, raw_car, axis=1)

    reference = methods["padded_order2"]
    edge = np.r_[np.arange(fs // 2), np.arange(int(3.5 * fs), n_samples)]
    interior = np.arange(fs // 2, int(3.5 * fs))
    rows = []
    for name in ("epoch_order4", "epoch_order2", "padded_order4", "padded_order2"):
        values = methods[name]
        for zone, indices in (("edge", edge), ("interior", interior)):
            rms = float(np.sqrt(np.mean((values[:, indices] - reference[:, indices]) ** 2)))
            scale = float(np.sqrt(np.mean(reference[:, indices] ** 2)) + 1e-12)
            rows.append({
                "subject": subject, "sampling_hz": fs, "trial_id": trial_id,
                "method": name, "zone": zone, "rms_diff_uV": rms,
                "relative_rms_diff": rms / scale,
            })
    return rows


def compute_marker_alignment(subject, markers_100hz, markers_1000hz):
    offset = np.abs((markers_1000hz - 1) / FS_1000HZ - (markers_100hz - 1) / FS_100HZ) * 1000
    return {
        "subject": subject,
        "marker_offset_ms_median": float(np.median(offset)),
        "marker_offset_ms_max": float(offset.max()),
        "marker_offset_gt_20ms": int((offset > 20).sum()),
    }


def process_subject(record, reference_100hz_epochs=None):
    """Process one recording and return its epochs, QC tables and context margins."""
    subject = record["subject"]
    fs = record["fs_hz"]
    cnt = record["cnt"]
    markers = record["positions_1based"]
    labels = record["labels"]
    margins = validate_context_margins(markers, len(cnt), fs, subject)
    n_samples = int(EPOCH_DURATION_S * fs)
    pad = int(PREPOST_PAD_S * fs)
    sos = make_bandpass_sos(fs)
    qc_sos = make_qc_highpass_sos(fs)
    selected = set(np.linspace(0, N_TRIALS - 1, PSD_QC_TRIALS, dtype=int))
    epochs = np.empty((N_TRIALS, N_CHANNELS, n_samples), dtype=np.float32)
    qc_rows = []
    spectral_rows = []
    ablation_rows = []

    for i, marker in enumerate(markers):
        context = extract_padded_context(cnt, int(marker - 1), fs)
        raw = context[:, pad:pad + n_samples]
        if reference_100hz_epochs is not None:
            if not np.array_equal(raw, reference_100hz_epochs[i]):
                raise ValueError(f"N00 epoch mismatch: {subject}, trial {i}")
        qc_rows.append(compute_trial_qc(raw, context, subject, i, fs, labels[i], qc_sos))
        if i in selected:
            spectral_rows.append(compute_spectral_qc(context, fs, subject, i, qc_sos))
            ablation_rows.extend(compute_filter_ablation(raw, context, fs, subject, i))
        epochs[i] = preprocess_context(context, fs, sos)

    qc = pd.DataFrame(qc_rows)
    summary = {
        "subject": subject,
        "recording_type": "human" if subject in HUMAN_SUBJECTS else "synthetic",
        "sampling_hz": fs, "trials_total": N_TRIALS, "trials_retained": N_TRIALS,
        "screening_flags": int(qc.qc_flag_screening_only.sum()),
        "max_ptp_uV": float(qc.max_channel_ptp_uV.max()),
    }
    return epochs, qc_rows, spectral_rows, ablation_rows, summary, margins


def save_preprocessed_cache(folder, record, epochs):
    """Save filtered epochs and the acquisition and filter parameters."""
    fs = record["fs_hz"]
    if epochs.shape != (N_TRIALS, N_CHANNELS, int(EPOCH_DURATION_S * fs)):
        raise ValueError("Unexpected number of epochs, channels or samples.")
    if epochs.dtype != np.float32 or not np.isfinite(epochs).all():
        raise ValueError("Expected finite float32 epochs.")
    path = folder / f"N01_BCI_MI_Subject_{record['subject']}_8-30Hz_CAR_{fs}Hz.npz"
    np.savez_compressed(
        path, X=epochs, y=np.asarray(record["labels"], dtype=np.int8),
        marker_matlab_1based=np.asarray(record["positions_1based"], dtype=np.int64),
        channel_names=np.asarray(record["channel_names"], dtype="U32"),
        task_names=np.asarray(record["classes"], dtype="U32"),
        fs=np.array([fs], dtype=np.int16), unit=np.array(["uV"]),
        filter_hz=np.asarray(BANDPASS_HZ, dtype=np.float32),
        car_applied=np.array([True], dtype=np.bool_),
        filter_order=np.array([BANDPASS_ORDER], dtype=np.int16),
        context_pad_seconds=np.array([PREPOST_PAD_S]),
    )
    return path
