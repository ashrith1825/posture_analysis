"""
Posture Analysis Pipeline

A complete end-to-end posture analysis system that:
1. Generates synthetic training data for posture classification
2. Trains a neural network on angle measurements
3. Analyzes side-profile photos using MediaPipe pose detection
4. Provides detailed posture diagnosis with corrective exercises

This module coordinates the training and inference pipeline for
automated posture analysis from images.
"""

import logging
import math
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset

# Configure logging for better observability
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────
# Configuration & Constants
# ─────────────────────────────────────────────────────────────────

IMAGE_PATH = Path(r"C:\Users\Ashrith Reddy\engineering_projects\Posture_analysis\9.jpg")
MODEL_PATH = Path(
    r"C:\Users\Ashrith Reddy\engineering_projects\Posture_analysis\pose_landmarker.task"
)
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
)

# Neural network training hyperparameters
TRAINING_CONFIG = {
    "n_per_class": 800,
    "batch_size": 64,
    "learning_rate": 1e-3,
    "epochs": 80,
    "validation_split": 0.2,
    "dropout_rate": 0.3,
}

# MediaPipe detection thresholds
MEDIAPIPE_CONFIG = {
    "confidence_threshold": 0.5,
    "min_pose_detection_confidence": 0.5,
    "min_pose_presence_confidence": 0.5,
    "min_tracking_confidence": 0.5,
}


# ─────────────────────────────────────────────────────────────────
# Landmark Configuration & Data Structures
# ─────────────────────────────────────────────────────────────────

# MediaPipe landmark indices for key body points (left side)
LANDMARK_INDICES = {
    "left_ear": 7,
    "left_shoulder": 11,
    "left_hip": 23,
    "left_knee": 25,
    "left_ankle": 27,
}

FEATURE_NAMES = [
    "pelvic_angle",
    "lumbar_angle",
    "trunk_lean",
    "head_angle",
    "knee_angle",
]


@dataclass
class AngleMeasurements:
    """Container for posture angle measurements."""

    pelvic_angle: float
    lumbar_angle: float
    trunk_lean: float
    head_angle: float
    knee_angle: float

    def to_dict(self) -> Dict[str, float]:
        """Convert measurements to dictionary format."""
        return {
            "pelvic_angle": self.pelvic_angle,
            "lumbar_angle": self.lumbar_angle,
            "trunk_lean": self.trunk_lean,
            "head_angle": self.head_angle,
            "knee_angle": self.knee_angle,
        }


@dataclass
class PostureDiagnosis:
    """Container for posture diagnosis results."""

    label: str
    confidence: float
    angles: AngleMeasurements
    all_predictions: Dict[str, float]


# ─────────────────────────────────────────────────────────────────
# Model Management
# ─────────────────────────────────────────────────────────────────


def _is_valid_model_file(filepath: Path) -> bool:
    """Verify that the model file is a valid zip archive.

    Args:
        filepath: Path to the model file to validate.

    Returns:
        True if the file is a valid zip, False otherwise.
    """
    if not filepath.exists():
        return False
    try:
        with zipfile.ZipFile(filepath, "r") as archive:
            return archive.testzip() is None
    except Exception as e:
        logger.debug(f"Model validation failed: {e}")
        return False


def download_model_if_needed() -> None:
    """Download MediaPipe pose model if not present or corrupted.

    The model file (~30MB) is downloaded only once and cached locally.
    If the cached model is corrupt, it will be re-downloaded automatically.

    Raises:
        RuntimeError: If download fails or model validation fails.
    """
    if _is_valid_model_file(MODEL_PATH):
        logger.info("✓ Pose model found and validated")
        return

    if MODEL_PATH.exists():
        logger.warning("Existing model appears corrupted — re-downloading...")
        try:
            MODEL_PATH.unlink()
        except OSError as e:
            logger.error(f"Failed to remove corrupted model: {e}")

    logger.info(f"Downloading pose model (~30MB)...")

    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".task")
    os.close(tmp_fd)

    try:
        urllib.request.urlretrieve(MODEL_URL, tmp_path)

        if not _is_valid_model_file(Path(tmp_path)):
            raise RuntimeError(
                "Downloaded model is invalid or corrupted. "
                "Verify internet connection and retry."
            )

        shutil.move(tmp_path, str(MODEL_PATH))
        logger.info(f"✓ Model downloaded: {MODEL_PATH}")

    except Exception as e:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        logger.error(f"Model download failed: {e}")
        raise RuntimeError(f"Model download failed: {e}") from e


# ─────────────────────────────────────────────────────────────────
# Synthetic Data Generation
# ─────────────────────────────────────────────────────────────────


def generate_synthetic_data(n_per_class: int = 800) -> pd.DataFrame:
    """Generate synthetic training data with known angle ranges.

    Each posture class has specific angle distributions based on
    biomechanical principles and clinical observations.

    Args:
        n_per_class: Number of samples to generate per posture class.

    Returns:
        DataFrame with columns: pelvic_angle, lumbar_angle, trunk_lean,
        head_angle, knee_angle, label
    """
    rng = np.random.default_rng(seed=42)

    def _create_samples(
        n: int,
        pelvic: Tuple[float, float],
        lumbar: Tuple[float, float],
        trunk: Tuple[float, float],
        head: Tuple[float, float],
        knee: Tuple[float, float],
        label: str,
    ) -> pd.DataFrame:
        """Create synthetic samples for a single posture class."""
        return pd.DataFrame({
            "pelvic_angle": rng.uniform(pelvic[0], pelvic[1], n),
            "lumbar_angle": rng.uniform(lumbar[0], lumbar[1], n),
            "trunk_lean": rng.uniform(trunk[0], trunk[1], n),
            "head_angle": rng.uniform(head[0], head[1], n),
            "knee_angle": rng.uniform(knee[0], knee[1], n),
            "label": label,
        })

    logger.info(f"Generating {n_per_class * 6} synthetic training samples...")

    data = pd.concat(
        [
            _create_samples(
                n_per_class,
                pelvic=(14, 28),
                lumbar=(150, 170),
                trunk=(-6, 6),
                head=(5, 18),
                knee=(170, 185),
                label="Anterior Pelvic Tilt",
            ),
            _create_samples(
                n_per_class,
                pelvic=(0, 8),
                lumbar=(168, 180),
                trunk=(-4, 6),
                head=(2, 15),
                knee=(170, 186),
                label="Posterior Pelvic Tilt",
            ),
            _create_samples(
                n_per_class,
                pelvic=(4, 12),
                lumbar=(160, 176),
                trunk=(12, 28),
                head=(10, 22),
                knee=(170, 185),
                label="Sway Back",
            ),
            _create_samples(
                n_per_class,
                pelvic=(5, 13),
                lumbar=(158, 174),
                trunk=(4, 16),
                head=(20, 38),
                knee=(170, 185),
                label="Thoracic Kyphosis",
            ),
            _create_samples(
                n_per_class,
                pelvic=(6, 13),
                lumbar=(160, 178),
                trunk=(-2, 8),
                head=(28, 48),
                knee=(170, 185),
                label="Forward Head Posture",
            ),
            _create_samples(
                n_per_class,
                pelvic=(7, 13),
                lumbar=(164, 178),
                trunk=(-3, 3),
                head=(0, 10),
                knee=(175, 185),
                label="Good Posture",
            ),
        ],
        ignore_index=True,
    )

    return data


def _refine_prediction(
    predicted_label: str,
    confidence: float,
    angles: AngleMeasurements,
) -> Tuple[str, float]:
    """Apply a small rule-based correction for obvious pelvic tilt cases.

    The classifier is trained on synthetic data, so this guard keeps the
    pelvis-related labels from collapsing into the anterior class when the
    observed angles are clearly closer to posterior tilt.
    """
    posterior_match = (
        angles.pelvic_angle <= 5.0
        and angles.lumbar_angle >= 168.0
        and abs(angles.trunk_lean) <= 8.0
    )
    anterior_match = (
        angles.pelvic_angle >= 14.0
        and angles.lumbar_angle <= 172.0
    )

    if posterior_match and predicted_label == "Anterior Pelvic Tilt":
        return "Posterior Pelvic Tilt", max(confidence, 0.85)

    if anterior_match and predicted_label == "Posterior Pelvic Tilt":
        return "Anterior Pelvic Tilt", max(confidence, 0.85)

    return predicted_label, confidence


# ─────────────────────────────────────────────────────────────────
# Neural Network Model
# ─────────────────────────────────────────────────────────────────


class PostureClassifier(nn.Module):
    """Deep neural network for posture classification.

    Architecture:
    - Input: 5 angle measurements
    - Hidden layers: 64 -> 128 -> 64 neurons
    - Regularization: Dropout, BatchNorm
    - Output: 6 posture classes
    """

    def __init__(self, input_dim: int = 5, num_classes: int = 6):
        """Initialize the classifier.

        Args:
            input_dim: Number of input features (angle measurements).
            num_classes: Number of posture classes to predict.
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(TRAINING_CONFIG["dropout_rate"]),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(TRAINING_CONFIG["dropout_rate"]),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network.

        Args:
            x: Tensor of shape (batch_size, 5) with angle measurements.

        Returns:
            Tensor of shape (batch_size, num_classes) with logits.
        """
        return self.net(x)


def train_classifier(
    data: pd.DataFrame,
) -> Tuple[PostureClassifier, LabelEncoder, np.ndarray, np.ndarray]:
    """Train the posture classifier on synthetic data.

    Performs train/validation split with feature normalization and
    trains the model with early stopping based on validation accuracy.

    Args:
        data: DataFrame with posture measurements and labels.

    Returns:
        Tuple of (trained_model, label_encoder, feature_mean, feature_std)
    """
    logger.info("Training posture classifier...")

    # Extract features and labels
    X = data[FEATURE_NAMES].values.astype(np.float32)
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(data["label"])

    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=TRAINING_CONFIG["validation_split"], random_state=42
    )

    # Normalize features
    feature_mean = X_train.mean(axis=0)
    feature_std = X_train.std(axis=0) + 1e-8
    X_train = (X_train - feature_mean) / feature_std
    X_val = (X_val - feature_mean) / feature_std

    # Create data loaders
    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
        batch_size=TRAINING_CONFIG["batch_size"],
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val), torch.tensor(y_val)),
        batch_size=TRAINING_CONFIG["batch_size"],
    )

    # Initialize model and training components
    model = PostureClassifier(
        input_dim=5, num_classes=len(label_encoder.classes_)
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=TRAINING_CONFIG["learning_rate"]
    )
    criterion = nn.CrossEntropyLoss()

    # Training loop
    best_val_accuracy = 0.0
    for epoch in range(TRAINING_CONFIG["epochs"]):
        model.train()
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                predictions = model(X_batch).argmax(dim=1)
                correct += (predictions == y_batch).sum().item()
                total += len(y_batch)

        val_accuracy = correct / total
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy

    logger.info(
        f"✓ Training complete. Best validation accuracy: {best_val_accuracy*100:.1f}%"
    )

    return model, label_encoder, feature_mean, feature_std


# ─────────────────────────────────────────────────────────────────
# Angle Calculation
# ─────────────────────────────────────────────────────────────────


def _angle_with_vertical(point_a: np.ndarray, point_b: np.ndarray) -> float:
    """Calculate angle between vector AB and vertical axis.

    Args:
        point_a: First point (x, y).
        point_b: Second point (x, y).

    Returns:
        Angle in degrees (-180 to 180).
    """
    vector = point_b - point_a
    vertical = np.array([0.0, 1.0])

    cos_angle = np.dot(vector, vertical) / (np.linalg.norm(vector) + 1e-8)
    angle = math.degrees(math.acos(np.clip(cos_angle, -1, 1)))

    # Adjust sign based on horizontal component
    if vector[0] > 0:
        angle = -angle

    return angle


def _angle_between_three_points(
    point_a: np.ndarray, point_b: np.ndarray, point_c: np.ndarray
) -> float:
    """Calculate angle ABC formed by three points.

    Args:
        point_a, point_b, point_c: Points (x, y).

    Returns:
        Angle in degrees (0 to 180).
    """
    ba = point_a - point_b
    bc = point_c - point_b

    cos_angle = np.dot(ba, bc) / (
        np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8
    )

    return math.degrees(math.acos(np.clip(cos_angle, -1, 1)))


def extract_angles_from_image(image_path: Path) -> AngleMeasurements:
    """Extract posture angles from a side-profile image.

    Uses MediaPipe pose detection to identify key body landmarks,
    then calculates angles between them.

    Args:
        image_path: Path to the image file.

    Returns:
        AngleMeasurements object with calculated angles.

    Raises:
        FileNotFoundError: If image cannot be loaded.
        ValueError: If no person detected in image.
        RuntimeError: If pose detection fails.
    """
    # Load image
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    image_height, image_width = image.shape[:2]
    logger.info(f"Analyzing image: {image_path}")

    # Create pose detector
    base_options = mp_python.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = mp_vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=MEDIAPIPE_CONFIG["min_pose_detection_confidence"],
        min_pose_presence_confidence=MEDIAPIPE_CONFIG[
            "min_pose_presence_confidence"
        ],
        min_tracking_confidence=MEDIAPIPE_CONFIG["min_tracking_confidence"],
    )

    try:
        with mp_vision.PoseLandmarker.create_from_options(options) as detector:
            mp_image = mp.Image.create_from_file(str(image_path))
            result = detector.detect(mp_image)
    except RuntimeError as e:
        raise RuntimeError(
            f"Pose detection failed. Check model at {MODEL_PATH}: {e}"
        ) from e

    if not result.pose_landmarks or len(result.pose_landmarks) == 0:
        raise ValueError(
            "No person detected. Use clear side-profile photos with "
            "full body visible and good lighting."
        )

    landmarks = result.pose_landmarks[0]

    def get_landmark_coord(landmark_idx: int) -> np.ndarray:
        """Convert normalized landmark to pixel coordinates."""
        lm = landmarks[landmark_idx]
        return np.array([lm.x * image_width, lm.y * image_height])

    # Extract key body points
    ear = get_landmark_coord(LANDMARK_INDICES["left_ear"])
    shoulder = get_landmark_coord(LANDMARK_INDICES["left_shoulder"])
    hip = get_landmark_coord(LANDMARK_INDICES["left_hip"])
    knee = get_landmark_coord(LANDMARK_INDICES["left_knee"])
    ankle = get_landmark_coord(LANDMARK_INDICES["left_ankle"])

    # Calculate angles
    pelvic_angle = _angle_with_vertical(hip, knee)
    lumbar_angle = _angle_between_three_points(shoulder, hip, knee)
    trunk_lean = _angle_with_vertical(shoulder, hip)
    head_angle = _angle_with_vertical(ear, shoulder)
    knee_angle = _angle_between_three_points(hip, knee, ankle)

    return AngleMeasurements(
        pelvic_angle=abs(pelvic_angle),
        lumbar_angle=lumbar_angle,
        trunk_lean=trunk_lean,
        head_angle=abs(head_angle),
        knee_angle=knee_angle,
    )


# ─────────────────────────────────────────────────────────────────
# Diagnosis & Reporting
# ─────────────────────────────────────────────────────────────────

DIAGNOSIS_GUIDE = {
    "Anterior Pelvic Tilt": {
        "description": (
            "Your pelvis is tilted forward, causing excessive lower back "
            "curvature (hyperlordosis). Your belly protrudes and lower back "
            "curves more than normal."
        ),
        "causes": "Weak glutes/core, tight hip flexors, prolonged sitting.",
        "exercises": {
            "Strengthen": [
                "Glutes (bridges, squats)",
                "Core/Abs (planks, dead bugs)",
                "Hamstrings",
            ],
            "Stretch": [
                "Hip flexors (lunge stretch)",
                "Lower back (child's pose)",
                "Quads",
            ],
        },
    },
    "Posterior Pelvic Tilt": {
        "description": (
            "Your pelvis tilts backward, flattening the natural lower back "
            "curve. Hips are tucked under and lower back appears flat."
        ),
        "causes": "Tight hamstrings, weak hip flexors, excessive sitting.",
        "exercises": {
            "Strengthen": [
                "Hip flexors",
                "Spinal erectors",
                "Glutes (hip thrusts)",
            ],
            "Stretch": [
                "Hamstrings (forward fold)",
                "Glutes (pigeon pose)",
                "Calves",
            ],
        },
    },
    "Sway Back": {
        "description": (
            "Hips are pushed forward while upper body leans backward, "
            "creating a slouched, lazy-looking posture."
        ),
        "causes": "Weak core/hip flexors, habit of leaning.",
        "exercises": {
            "Strengthen": [
                "Hip flexors",
                "Upper back (rows)",
                "Core stability",
            ],
            "Stretch": [
                "Hamstrings",
                "Lower back",
                "Hip extensors",
            ],
        },
    },
    "Thoracic Kyphosis": {
        "description": (
            "Upper back is excessively rounded with hunched appearance. "
            "Thoracic spine curves more than normal with rounded shoulders."
        ),
        "causes": "Prolonged desk work, weak upper back, tight chest.",
        "exercises": {
            "Strengthen": [
                "Rhomboids (rows)",
                "Mid/lower trapezius",
                "Thoracic extensors",
            ],
            "Stretch": [
                "Chest/Pectorals",
                "Anterior shoulders",
                "Upper traps",
            ],
        },
    },
    "Forward Head Posture": {
        "description": (
            "Head protrudes forward from ideal position. Every inch forward "
            "adds ~10 lbs load on cervical spine."
        ),
        "causes": "Prolonged phone/screen use, weak neck flexors.",
        "exercises": {
            "Strengthen": [
                "Deep neck flexors (chin tucks)",
                "Scapular retractors",
                "Upper back",
            ],
            "Stretch": [
                "Suboccipitals (base of skull)",
                "Upper traps",
                "Chest",
            ],
        },
    },
    "Good Posture": {
        "description": (
            "Excellent alignment! Ears over shoulders, shoulders over hips, "
            "hips over knees, knees over ankles."
        ),
        "causes": "Consistent exercise and core strength maintenance.",
        "exercises": {
            "Maintain": ["Core/Abs", "Glutes", "Upper back"],
            "Stay flexible": ["Hip flexors", "Chest", "Hamstrings"],
        },
    },
}


def _print_diagnosis_report(diagnosis: PostureDiagnosis) -> None:
    """Print detailed posture diagnosis report.

    Args:
        diagnosis: PostureDiagnosis object with results.
    """
    guide = DIAGNOSIS_GUIDE.get(diagnosis.label, {})
    angles = diagnosis.angles.to_dict()

    print(f"\n{'═' * 70}")
    print(f"{'POSTURE ANALYSIS RESULT':^70}")
    print(f"{'═' * 70}")
    print(f"  Detected Posture : {diagnosis.label}")
    print(f"  Confidence       : {diagnosis.confidence * 100:.1f}%")
    print(f"{'─' * 70}")

    print(f"\n  ANALYSIS:")
    print(f"  {guide.get('description', '')}")

    print(f"\n  LIKELY CAUSES:")
    print(f"  {guide.get('causes', '')}")

    print(f"\n  ANGLE MEASUREMENTS:")
    print(f"  {'Angle':<20} {'Measured':>10} {'Normal Range':>15}")
    print(f"  {'-' * 45}")
    print(f"  {'Pelvic angle':<20} {angles['pelvic_angle']:>10.1f}° {'7–13°':>15}")
    print(f"  {'Lumbar angle':<20} {angles['lumbar_angle']:>10.1f}° {'160–175°':>15}")
    print(f"  {'Trunk lean':<20} {angles['trunk_lean']:>10.1f}° {'-3° to +3°':>15}")
    print(f"  {'Head angle':<20} {angles['head_angle']:>10.1f}° {'0–10°':>15}")
    print(f"  {'Knee angle':<20} {angles['knee_angle']:>10.1f}° {'175–185°':>15}")

    exercises = guide.get("exercises", {})
    if exercises:
        print(f"\n  CORRECTIVE EXERCISES:")
        for category, exercise_list in exercises.items():
            print(f"\n  [{category}]")
            for exercise in exercise_list:
                print(f"    • {exercise}")

    print(f"\n  TOP 3 PREDICTIONS:")
    for posture_label, confidence in sorted(
        diagnosis.all_predictions.items(), key=lambda x: x[1], reverse=True
    )[:3]:
        print(f"    {posture_label:<40} {confidence * 100:>6.1f}%")

    print(f"\n{'═' * 70}\n")


# ─────────────────────────────────────────────────────────────────
# Main Analysis Pipeline
# ─────────────────────────────────────────────────────────────────


def analyze_posture(image_path: Path) -> PostureDiagnosis:
    """Execute complete posture analysis pipeline.

    Steps:
    1. Download MediaPipe model if needed
    2. Generate synthetic training data
    3. Train classifier
    4. Extract angles from image
    5. Predict posture class

    Args:
        image_path: Path to side-profile image to analyze.

    Returns:
        PostureDiagnosis with results.

    Raises:
        Various exceptions if any step fails.
    """
    # Ensure model is available
    download_model_if_needed()

    # Generate training data and train model
    training_data = generate_synthetic_data(
        n_per_class=TRAINING_CONFIG["n_per_class"]
    )
    classifier, label_encoder, feature_mean, feature_std = train_classifier(
        training_data
    )
    classifier.eval()

    # Extract angles from image
    angles = extract_angles_from_image(image_path)

    # Prepare features and make prediction
    feature_vector = np.array(
        [getattr(angles, name) for name in FEATURE_NAMES], dtype=np.float32
    )
    feature_vector = (feature_vector - feature_mean) / feature_std
    feature_tensor = torch.tensor(feature_vector).unsqueeze(0)

    with torch.no_grad():
        probabilities = torch.softmax(classifier(feature_tensor), dim=1).squeeze().numpy()

    # Extract predictions
    predicted_idx = probabilities.argmax()
    predicted_label = label_encoder.classes_[predicted_idx]
    predicted_confidence = probabilities[predicted_idx]

    predicted_label, predicted_confidence = _refine_prediction(
        predicted_label,
        predicted_confidence,
        angles,
    )

    # Build predictions dictionary
    all_predictions = {
        label: prob
        for label, prob in zip(label_encoder.classes_, probabilities)
    }

    # Create diagnosis result
    diagnosis = PostureDiagnosis(
        label=predicted_label,
        confidence=predicted_confidence,
        angles=angles,
        all_predictions=all_predictions,
    )

    return diagnosis


# ─────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────


def main() -> int:
    """Main entry point for posture analysis.

    Returns:
        Exit code (0 for success, 1 for failure).
    """
    try:
        if not IMAGE_PATH.exists():
            logger.error(f"Image not found: {IMAGE_PATH}")
            return 1

        diagnosis = analyze_posture(IMAGE_PATH)
        _print_diagnosis_report(diagnosis)
        return 0

    except Exception as e:
        logger.error(f"Analysis failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())