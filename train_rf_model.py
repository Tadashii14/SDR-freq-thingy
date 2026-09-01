"""Download the Kaggle RF image dataset and train a baseline classifier.

The script is intentionally standalone so it can be run without the SDR
hardware. It downloads the Kaggle dataset through kagglehub, finds the image
folder that contains class subdirectories, trains a lightweight baseline image
classifier, and saves the fitted model plus metadata for later inference.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
from PIL import Image
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DEFAULT_DATASET_SLUG = "halcy0nic/radio-frequecy-rf-signal-image-classification"
DEFAULT_IMAGE_SIZE = 96
DEFAULT_OUTPUT_DIR = Path("artifacts") / "rf_signal_classifier"
IMAGE_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an RF signal image classifier.")
    parser.add_argument(
        "--dataset-slug",
        default=DEFAULT_DATASET_SLUG,
        help="Kaggle dataset slug used by kagglehub.dataset_download",
    )
    parser.add_argument(
        "--dataset-path",
        default=None,
        help="Use an already-downloaded dataset folder instead of fetching from Kaggle.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory where the trained model and metadata will be written.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=DEFAULT_IMAGE_SIZE,
        help="Square image size used for feature extraction.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of the dataset reserved for evaluation.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed used for splitting the data.",
    )
    parser.add_argument(
        "--limit-per-class",
        type=int,
        default=None,
        help="Optional cap on the number of images loaded per class.",
    )
    parser.add_argument(
        "--predict",
        default=None,
        help="Optional image path to classify after training.",
    )
    return parser.parse_args()


def download_dataset(dataset_slug: str) -> Path:
    try:
        import kagglehub
    except ImportError as exc:
        raise SystemExit(
            "kagglehub is not installed. Run setup.bat or install kagglehub first."
        ) from exc

    print(f"Downloading dataset: {dataset_slug}")
    dataset_path = Path(kagglehub.dataset_download(dataset_slug))
    print(f"Dataset downloaded to: {dataset_path}")
    return dataset_path


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def find_first_image(directory: Path) -> Path | None:
    for path in directory.rglob("*"):
        if is_image_file(path):
            return path
    return None


def candidate_class_roots(dataset_root: Path) -> list[Path]:
    candidates: list[Path] = []
    seen: set[Path] = set()

    search_roots = [dataset_root]
    search_roots.extend([child for child in dataset_root.iterdir() if child.is_dir()])
    search_roots.extend(
        [grandchild for child in dataset_root.iterdir() if child.is_dir() for grandchild in child.iterdir() if grandchild.is_dir()]
    )

    for root in search_roots:
        if root in seen:
            continue
        seen.add(root)
        class_dirs = [child for child in root.iterdir() if child.is_dir() and not child.name.startswith(".")]
        image_classes = [child for child in class_dirs if find_first_image(child) is not None]
        if len(image_classes) >= 2:
            candidates.append(root)
    return candidates


def resolve_image_root(dataset_root: Path) -> Path:
    named_roots = [
        dataset_root / "train",
        dataset_root / "training",
        dataset_root / "Train",
        dataset_root / "Training",
    ]
    for root in named_roots:
        if root.exists() and candidate_class_roots(root):
            return root

    candidates = candidate_class_roots(dataset_root)
    if candidates:
        return max(
            candidates,
            key=lambda root: sum(1 for child in root.iterdir() if child.is_dir() and find_first_image(child) is not None),
        )

    raise SystemExit(
        f"Could not find an image classification root under {dataset_root}. "
        "Expected a folder containing class subdirectories with images."
    )


def iter_class_files(image_root: Path, limit_per_class: int | None) -> tuple[list[Path], list[str]]:
    image_paths: list[Path] = []
    labels: list[str] = []

    class_dirs = [child for child in image_root.iterdir() if child.is_dir() and not child.name.startswith(".")]
    for class_dir in sorted(class_dirs, key=lambda path: path.name.lower()):
        files = [path for path in class_dir.rglob("*") if is_image_file(path)]
        if not files:
            continue
        if limit_per_class is not None:
            files = files[:limit_per_class]
        for file_path in files:
            image_paths.append(file_path)
            labels.append(class_dir.name)

    if not image_paths:
        raise SystemExit(f"No images were found under {image_root}.")

    return image_paths, labels


def load_image_features(image_path: Path, image_size: int) -> np.ndarray:
    with Image.open(image_path) as image:
        image = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.float32).reshape(-1) / 255.0


def build_feature_matrix(image_paths: Iterable[Path], image_size: int) -> np.ndarray:
    features = [load_image_features(path, image_size) for path in image_paths]
    return np.stack(features, axis=0)


def train_model(x_train: np.ndarray, y_train: np.ndarray, random_state: int) -> Pipeline:
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                SGDClassifier(
                    loss="log_loss",
                    alpha=1e-4,
                    class_weight="balanced",
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=10,
                    max_iter=1000,
                    tol=1e-3,
                    random_state=random_state,
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)
    return pipeline


def save_artifacts(model: Pipeline, class_names: list[str], image_size: int, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "rf_signal_classifier.joblib"
    metadata_path = output_dir / "rf_signal_classifier.metadata.json"

    joblib.dump(model, model_path)
    metadata = {
        "class_names": class_names,
        "image_size": image_size,
        "model_path": str(model_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return model_path


def predict_single_image(model: Pipeline, image_path: Path, image_size: int) -> None:
    features = load_image_features(image_path, image_size).reshape(1, -1)
    prediction = model.predict(features)[0]
    score = None
    classifier = model.named_steps["classifier"]
    if hasattr(classifier, "predict_proba"):
        proba = classifier.predict_proba(model.named_steps["scaler"].transform(features))[0]
        class_index = int(np.where(classifier.classes_ == prediction)[0][0])
        score = float(proba[class_index])
    if score is None:
        print(f"Prediction: {prediction}")
    else:
        print(f"Prediction: {prediction} (confidence: {score:.3f})")


def main() -> None:
    args = parse_args()

    if args.dataset_path:
        dataset_root = Path(args.dataset_path)
    else:
        dataset_root = download_dataset(args.dataset_slug)

    image_root = resolve_image_root(dataset_root)
    print(f"Using image root: {image_root}")

    image_paths, labels = iter_class_files(image_root, args.limit_per_class)
    class_counts = Counter(labels)
    print("Class distribution:")
    for class_name, count in sorted(class_counts.items()):
        print(f"  {class_name}: {count}")

    x = build_feature_matrix(image_paths, args.image_size)
    y = np.asarray(labels)

    test_size = args.test_size
    if len(set(labels)) < 2:
        raise SystemExit("At least two classes are required to train a classifier.")
    if test_size <= 0.0 or test_size >= 1.0:
        raise SystemExit("--test-size must be between 0 and 1.")

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=args.random_state,
        stratify=y,
    )

    model = train_model(x_train, y_train, args.random_state)
    predictions = model.predict(x_test)

    accuracy = accuracy_score(y_test, predictions)
    print(f"\nTest accuracy: {accuracy:.4f}")
    print("\nClassification report:\n")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix:\n")
    print(confusion_matrix(y_test, predictions))

    class_names = sorted(class_counts)
    output_dir = Path(args.output_dir)
    model_path = save_artifacts(model, class_names, args.image_size, output_dir)
    print(f"\nSaved model to: {model_path}")
    print(f"Saved metadata to: {output_dir / 'rf_signal_classifier.metadata.json'}")

    if args.predict:
        predict_single_image(model, Path(args.predict), args.image_size)


if __name__ == "__main__":
    main()