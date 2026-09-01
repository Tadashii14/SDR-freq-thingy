"""Train a Pluto signal classifier from labeled IQ sample files.

Expected dataset layout:

dataset_root/
  fm/
    sample_001.npy
    sample_002.npy
  am/
    sample_001.npy
  qpsk/
    ...

Each sample file should contain a complex IQ array, or real/imag pairs that can
be interpreted by signal_ml.load_iq_samples.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from signal_ml import FEATURE_NAMES, extract_signal_features, is_sample_file, load_iq_samples, segment_iq_samples


DEFAULT_OUTPUT_DIR = Path("artifacts") / "signal_classifier"
DEFAULT_ALLOWED_LABELS = {"qpsk", "qam16", "msk", "lte", "chirp", "sinewave"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an IQ-feature signal classifier.")
    parser.add_argument("--data-root", required=True, help="Folder containing class subfolders.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Where to save the model.")
    parser.add_argument("--sample-rate", type=float, default=1_000_000.0, help="Sample rate used for feature extraction.")
    parser.add_argument("--window-size", type=int, default=4096, help="Samples per training window.")
    parser.add_argument("--hop-size", type=int, default=2048, help="Hop size between windows.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction used for evaluation.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    parser.add_argument("--limit-per-class", type=int, default=None, help="Optional cap per class.")
    parser.add_argument(
        "--label-mode",
        choices=("folder", "filename", "auto"),
        default="auto",
        help="How to infer the signal label when files are not already arranged in class folders.",
    )
    parser.add_argument(
        "--allowed-labels",
        nargs="+",
        default=sorted(DEFAULT_ALLOWED_LABELS),
        help="Whitelist of signal labels to keep during training.",
    )
    return parser.parse_args()


def normalize_label(raw_label: str) -> str:
    label = raw_label.lower()
    if re.match(r"qpsk.*", label):
        return "qpsk"
    if re.match(r"modem_qpsk.*", label):
        return "qpsk"
    if re.match(r"qam16.*", label):
        return "qam16"
    if re.match(r"msk.*", label):
        return "msk"
    if re.match(r"lte.*", label):
        return "lte"
    if re.match(r"sinewave.*", label):
        return "sinewave"
    if re.match(r"chirp.*", label):
        return "chirp"
    if re.match(r"tx.*", label):
        return "tx"
    return label


def infer_label(sample_file: Path, data_root: Path, label_mode: str) -> str | None:
    if label_mode in {"folder", "auto"}:
        parent = sample_file.parent
        if parent != data_root and parent.is_dir():
            label = normalize_label(parent.name)
            if label:
                return label

    if label_mode in {"filename", "auto"}:
        label = normalize_label(sample_file.stem)
        if label and not label.isdigit():
            return label

    return None


def infer_sample_rate(sample_file: Path, default_sample_rate: float) -> float:
    stem = sample_file.stem.lower()
    matches = list(re.finditer(r"(\d+(?:\.\d+)?)(m|g|k)?(?:hz|sps|s/s)?", stem))
    for match in reversed(matches):
        value = float(match.group(1))
        unit = match.group(2)
        if unit == "g":
            return value * 1e9
        if unit == "m":
            return value * 1e6
        if unit == "k":
            return value * 1e3
        if unit is None and value > 1000:
            return value
    return default_sample_rate


def collect_dataset(
    data_root: Path,
    sample_rate: float,
    window_size: int,
    hop_size: int,
    limit_per_class: int | None,
    label_mode: str,
    allowed_labels: set[str],
) -> tuple[np.ndarray, np.ndarray]:
    features: list[np.ndarray] = []
    labels: list[str] = []
    per_label_counts: Counter[str] = Counter()

    for sample_file in sorted([path for path in data_root.rglob("*") if is_sample_file(path)], key=lambda path: str(path).lower()):
        label = infer_label(sample_file, data_root, label_mode)
        if label is None:
            continue
        if label not in allowed_labels:
            continue
        if limit_per_class is not None and per_label_counts[label] >= limit_per_class:
            continue

        file_sample_rate = infer_sample_rate(sample_file, sample_rate)
        samples = load_iq_samples(sample_file)
        windows = segment_iq_samples(samples, window_size=window_size, hop_size=hop_size)
        if not windows:
            continue
        for window in windows:
            features.append(extract_signal_features(window, file_sample_rate))
            labels.append(label)
        per_label_counts[label] += 1

    if not features:
        raise SystemExit(f"No sample files were found under {data_root}")

    return np.stack(features, axis=0), np.asarray(labels)


def train_model(x_train: np.ndarray, y_train: np.ndarray, random_state: int) -> Pipeline:
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    class_weight="balanced_subsample",
                    random_state=random_state,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    return model


def save_artifacts(model: Pipeline, class_names: list[str], output_dir: Path, sample_rate: float) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "signal_classifier.joblib")
    metadata = {
        "class_names": class_names,
        "feature_names": FEATURE_NAMES,
        "sample_rate": sample_rate,
        "model_path": str(output_dir / "signal_classifier.joblib"),
    }
    (output_dir / "signal_classifier.metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    x, y = collect_dataset(
        data_root,
        args.sample_rate,
        args.window_size,
        args.hop_size,
        args.limit_per_class,
        args.label_mode,
        set(args.allowed_labels),
    )

    class_counts = Counter(y.tolist())
    print("Class distribution:")
    for class_name, count in sorted(class_counts.items()):
        print(f"  {class_name}: {count}")

    if len(class_counts) < 2:
        raise SystemExit("At least two classes are required.")
    if not 0.0 < args.test_size < 1.0:
        raise SystemExit("--test-size must be between 0 and 1.")

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    model = train_model(x_train, y_train, args.random_state)
    predictions = model.predict(x_test)

    print(f"\nTest accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("\nClassification report:\n")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix:\n")
    print(confusion_matrix(y_test, predictions))

    save_artifacts(model, sorted(class_counts), Path(args.output_dir), args.sample_rate)
    print(f"\nSaved artifacts to: {args.output_dir}")


if __name__ == "__main__":
    main()