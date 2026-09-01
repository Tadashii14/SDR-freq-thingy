"""Shared IQ feature extraction helpers for Pluto signal classification."""

from __future__ import annotations

from scipy.io import loadmat
from pathlib import Path

import numpy as np


FEATURE_NAMES = [
    "mean_i",
    "mean_q",
    "std_i",
    "std_q",
    "rms",
    "peak_to_rms",
    "mean_power",
    "std_power",
    "power_skew",
    "power_kurtosis",
    "phase_std",
    "phase_diff_mean",
    "phase_diff_std",
    "spectral_centroid",
    "spectral_spread",
    "spectral_flatness",
    "spectral_entropy",
    "occupied_bandwidth_ratio",
    "iq_correlation",
]

SAMPLE_EXTENSIONS = {".npy", ".npz", ".csv", ".txt", ".mat"}


def is_sample_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in SAMPLE_EXTENSIONS


def _power_stats(power: np.ndarray) -> tuple[float, float, float, float]:
    mean_power = float(np.mean(power))
    std_power = float(np.std(power))
    centered = power - mean_power
    variance = float(np.mean(centered**2))
    if variance <= 0.0:
        return mean_power, std_power, 0.0, 0.0
    normalized = centered / np.sqrt(variance)
    skew = float(np.mean(normalized**3))
    kurtosis = float(np.mean(normalized**4) - 3.0)
    return mean_power, std_power, skew, kurtosis


def load_iq_samples(sample_path: Path) -> np.ndarray:
    suffix = sample_path.suffix.lower()
    if suffix == ".npy":
        data = np.load(sample_path, allow_pickle=False)
    elif suffix == ".npz":
        archive = np.load(sample_path, allow_pickle=False)
        first_key = archive.files[0]
        data = archive[first_key]
    elif suffix == ".mat":
        mat_data = loadmat(sample_path, squeeze_me=True, struct_as_record=False)
        data = None
        for key, value in mat_data.items():
            if key.startswith("__"):
                continue
            if isinstance(value, np.ndarray) and value.size > 0:
                data = value
                break
        if data is None:
            raise ValueError(f"No numeric arrays found in {sample_path}")
    elif suffix in {".csv", ".txt"}:
        rows: list[list[float]] = []
        for raw_line in sample_path.read_text(encoding="utf-8", errors="ignore").replace(",", " ").splitlines():
            parts = raw_line.strip().split()
            if not parts:
                continue
            try:
                rows.append([float(part) for part in parts])
            except ValueError:
                continue
        if not rows:
            raise ValueError(f"No numeric rows found in {sample_path}")
        data = np.asarray(rows, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported sample format: {sample_path.suffix}")

    array = np.asarray(data)
    if np.iscomplexobj(array):
        return array.astype(np.complex64).ravel()

    if array.ndim == 2 and array.shape[1] >= 2:
        if array.shape[1] == 2:
            return (array[:, 0] + 1j * array[:, 1]).astype(np.complex64)
        pairs = []
        for index in range(0, array.shape[1] - 1, 2):
            pairs.append((array[:, index] + 1j * array[:, index + 1]).astype(np.complex64).ravel())
        return np.concatenate(pairs)

    if array.ndim == 1:
        if array.size % 2 == 0 and array.dtype.kind in {"f", "i", "u"}:
            half = array.size // 2
            return (array[:half] + 1j * array[half:]).astype(np.complex64)
        return array.astype(np.complex64).ravel()

    raise ValueError(f"Could not interpret {sample_path} as IQ samples")


def _safe_normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    values = values - float(np.mean(values))
    scale = float(np.std(values))
    if scale <= 0.0:
        return values
    return values / scale


def extract_signal_features(samples: np.ndarray, sample_rate: float) -> np.ndarray:
    iq = np.asarray(samples, dtype=np.complex64).ravel()
    if iq.size < 8:
        raise ValueError("At least 8 IQ samples are required")

    iq = iq - np.mean(iq)
    i = np.real(iq)
    q = np.imag(iq)
    magnitude = np.abs(iq)
    power = magnitude**2

    rms = float(np.sqrt(np.mean(power)))
    peak_to_rms = float(np.max(magnitude) / (rms + 1e-12))
    mean_power, std_power, power_skew, power_kurtosis = _power_stats(power)

    phase = np.unwrap(np.angle(iq))
    phase_diff = np.diff(phase)
    phase_std = float(np.std(phase))
    phase_diff_mean = float(np.mean(phase_diff)) if phase_diff.size else 0.0
    phase_diff_std = float(np.std(phase_diff)) if phase_diff.size else 0.0

    if sample_rate <= 0:
        sample_rate = 1.0

    spectrum = np.fft.fftshift(np.fft.fft(iq))
    spectrum_power = np.abs(spectrum) ** 2
    freqs = np.fft.fftshift(np.fft.fftfreq(iq.size, d=1.0 / sample_rate))
    total_power = float(np.sum(spectrum_power)) + 1e-12
    spectral_centroid = float(np.sum(freqs * spectrum_power) / total_power)
    spectral_spread = float(np.sqrt(np.sum(((freqs - spectral_centroid) ** 2) * spectrum_power) / total_power))
    normalized_spectrum = spectrum_power / (np.sum(spectrum_power) + 1e-12)
    spectral_entropy = float(-np.sum(normalized_spectrum * np.log2(normalized_spectrum + 1e-12)) / np.log2(normalized_spectrum.size + 1e-12))
    spectral_flatness = float(np.exp(np.mean(np.log(spectrum_power + 1e-12))) / (np.mean(spectrum_power) + 1e-12))

    cumulative = np.cumsum(spectrum_power)
    if cumulative[-1] > 0:
        lower = float(freqs[np.searchsorted(cumulative, 0.05 * cumulative[-1])])
        upper = float(freqs[np.searchsorted(cumulative, 0.95 * cumulative[-1])])
    else:
        lower = 0.0
        upper = 0.0
    occupied_bandwidth_ratio = float((upper - lower) / sample_rate) if sample_rate else 0.0

    iq_corr = float(np.corrcoef(i, q)[0, 1]) if np.std(i) > 0 and np.std(q) > 0 else 0.0

    features = np.array(
        [
            float(np.mean(i)),
            float(np.mean(q)),
            float(np.std(i)),
            float(np.std(q)),
            rms,
            peak_to_rms,
            mean_power,
            std_power,
            power_skew,
            power_kurtosis,
            phase_std,
            phase_diff_mean,
            phase_diff_std,
            spectral_centroid,
            spectral_spread,
            spectral_flatness,
            spectral_entropy,
            occupied_bandwidth_ratio,
            iq_corr,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


def capture_pluto_block(device, num_samples: int) -> np.ndarray:
    rx_raw = device.rx()
    rx_signal = rx_raw[0] if isinstance(rx_raw, (tuple, list)) else rx_raw
    samples = np.asarray(rx_signal, dtype=np.complex64).ravel()
    if samples.size >= num_samples:
        return samples[:num_samples]
    if samples.size == 0:
        raise ValueError("Pluto returned no IQ samples")
    repeats = int(np.ceil(num_samples / samples.size))
    return np.tile(samples, repeats)[:num_samples]


def segment_iq_samples(samples: np.ndarray, window_size: int = 4096, hop_size: int | None = None) -> list[np.ndarray]:
    iq = np.asarray(samples, dtype=np.complex64).ravel()
    if hop_size is None:
        hop_size = max(window_size // 2, 1)
    if iq.size < window_size:
        return []

    windows: list[np.ndarray] = []
    for start in range(0, iq.size - window_size + 1, hop_size):
        windows.append(iq[start:start + window_size])
    return windows
