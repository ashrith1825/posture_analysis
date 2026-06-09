"""
Posture Visualization Module

Marks pose landmarks on images for visual inspection.
Draws skeletal connections and body keypoints on side-profile photos
to enable visual verification of pose detection accuracy.

This module is useful for debugging pose detection and visually
confirming angle calculations.
"""

import logging
import math
import os
import shutil
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────

INPUT_IMAGE_PATH = Path(
    r"C:\Users\Ashrith Reddy\engineering_projects\Posture_analysis\9.jpg"
)
MODEL_PATH = Path(
    r"C:\Users\Ashrith Reddy\engineering_projects\Posture_analysis\pose_landmarker.task"
)
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
)
OUTPUT_IMAGE_PATH = Path(
    r"C:\Users\Ashrith Reddy\engineering_projects\Posture_analysis\11_marked.jpg"
)

# Normal angle ranges for posture assessment
NORMAL_ANGLE_RANGES = {
    "pelvic_angle": (7, 13),
    "lumbar_angle": (160, 175),
    "trunk_lean": (-3, 3),
    "head_angle": (0, 10),
    "knee_angle": (175, 185),
}

# MediaPipe landmark indices
LANDMARK_INDICES = {
    "left_ear": 7,
    "left_shoulder": 11,
    "left_hip": 23,
    "left_knee": 25,
    "left_ankle": 27,
}

# Color scheme for visualization (BGR format for OpenCV)
COLORS = {
    "head": (0, 0, 255),  # Red
    "shoulder": (0, 255, 0),  # Green
    "hip": (255, 0, 0),  # Blue
    "knee": (0, 255, 255),  # Yellow
    "ankle": (255, 0, 255),  # Purple
    "line": (200, 200, 200),  # Light gray
}

LANDMARK_POINT_RADIUS = 10
LANDMARK_LINE_THICKNESS = 2


@dataclass
class AngleMeasurements:
    """Container for angle measurements."""

    pelvic_angle: float
    lumbar_angle: float
    trunk_lean: float
    head_angle: float
    knee_angle: float

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            "pelvic_angle": self.pelvic_angle,
            "lumbar_angle": self.lumbar_angle,
            "trunk_lean": self.trunk_lean,
            "head_angle": self.head_angle,
            "knee_angle": self.knee_angle,
        }


# ─────────────────────────────────────────────────────────────────
# Model Management
# ─────────────────────────────────────────────────────────────────


def _is_valid_model_file(filepath: Path) -> bool:
    """Verify model file is a valid zip archive.

    Args:
        filepath: Path to the model file.

    Returns:
        True if valid, False otherwise.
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
    """Download MediaPipe model if needed.

    Downloads and caches the model locally (~30MB).
    Re-downloads automatically if cached model is corrupted.

    Raises:
        RuntimeError: If download or validation fails.
    """
    if _is_valid_model_file(MODEL_PATH):
        logger.info("✓ Pose model found and validated")
        return

    if MODEL_PATH.exists():
        logger.warning("Existing model corrupted — re-downloading...")
        try:
            MODEL_PATH.unlink()
        except OSError as e:
            logger.error(f"Failed to remove corrupted model: {e}")

    logger.info("Downloading pose model (~30MB)...")

    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".task")
    os.close(tmp_fd)

    try:
        urllib.request.urlretrieve(MODEL_URL, tmp_path)

        if not _is_valid_model_file(Path(tmp_path)):
            raise RuntimeError(
                "Downloaded model is invalid. "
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
# Angle Calculation
# ─────────────────────────────────────────────────────────────────


def _angle_with_vertical(point_a: np.ndarray, point_b: np.ndarray) -> float:
    """Calculate angle between vector AB and vertical axis.

    Args:
        point_a: First point (x, y).
        point_b: Second point (x, y).

    Returns:
        Angle in degrees.
    """
    vector = point_b - point_a
    vertical = np.array([0.0, 1.0])

    cos_angle = np.dot(vector, vertical) / (np.linalg.norm(vector) + 1e-8)
    angle = math.degrees(math.acos(np.clip(cos_angle, -1, 1)))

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
        Angle in degrees.
    """
    ba = point_a - point_b
    bc = point_c - point_b

    cos_angle = np.dot(ba, bc) / (
        np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8
    )

    return math.degrees(math.acos(np.clip(cos_angle, -1, 1)))


# ─────────────────────────────────────────────────────────────────
# Landmark Detection & Analysis
# ─────────────────────────────────────────────────────────────────


def extract_landmarks_and_angles(
    image_path: Path,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], AngleMeasurements]:
    """Extract pose landmarks and calculate angles from image.

    Args:
        image_path: Path to the image file.

    Returns:
        Tuple of (image, landmarks_dict, angles)

    Raises:
        FileNotFoundError: If image cannot be loaded.
        ValueError: If no person detected.
        RuntimeError: If pose detection fails.
    """
    # Load image
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    image_height, image_width = image.shape[:2]
    logger.info(f"Processing image: {image_path} ({image_width}x{image_height})")

    # Create pose detector
    base_options = mp_python.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = mp_vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    try:
        with mp_vision.PoseLandmarker.create_from_options(options) as detector:
            mp_image = mp.Image.create_from_file(str(image_path))
            result = detector.detect(mp_image)
    except RuntimeError as e:
        raise RuntimeError(f"Pose detection failed: {e}") from e

    if not result.pose_landmarks or len(result.pose_landmarks) == 0:
        raise ValueError(
            "No person detected. Use clear side-profile photos "
            "with full body visible."
        )

    landmarks = result.pose_landmarks[0]

    def get_landmark_coord(landmark_idx: int) -> np.ndarray:
        """Convert normalized landmark to pixel coordinates."""
        lm = landmarks[landmark_idx]
        return np.array([lm.x * image_width, lm.y * image_height])

    # Extract key body points
    landmarks_dict = {
        "ear": get_landmark_coord(LANDMARK_INDICES["left_ear"]),
        "shoulder": get_landmark_coord(LANDMARK_INDICES["left_shoulder"]),
        "hip": get_landmark_coord(LANDMARK_INDICES["left_hip"]),
        "knee": get_landmark_coord(LANDMARK_INDICES["left_knee"]),
        "ankle": get_landmark_coord(LANDMARK_INDICES["left_ankle"]),
    }

    # Calculate angles
    pelvic_angle = _angle_with_vertical(landmarks_dict["hip"], landmarks_dict["knee"])
    lumbar_angle = _angle_between_three_points(
        landmarks_dict["shoulder"], landmarks_dict["hip"], landmarks_dict["knee"]
    )
    trunk_lean = _angle_with_vertical(landmarks_dict["shoulder"], landmarks_dict["hip"])
    head_angle = _angle_with_vertical(landmarks_dict["ear"], landmarks_dict["shoulder"])
    knee_angle = _angle_between_three_points(
        landmarks_dict["hip"], landmarks_dict["knee"], landmarks_dict["ankle"]
    )

    angles = AngleMeasurements(
        pelvic_angle=abs(pelvic_angle),
        lumbar_angle=lumbar_angle,
        trunk_lean=trunk_lean,
        head_angle=abs(head_angle),
        knee_angle=knee_angle,
    )

    return image, landmarks_dict, angles


# ─────────────────────────────────────────────────────────────────
# Visualization
# ─────────────────────────────────────────────────────────────────


def _draw_landmarks_on_image(
    image: np.ndarray, landmarks: Dict[str, np.ndarray]
) -> None:
    """Draw pose landmarks on image in-place.

    Args:
        image: Image array to draw on (modified in-place).
        landmarks: Dictionary of landmark coordinates.
    """
    # Draw landmark points
    cv2.circle(
        image,
        tuple(landmarks["ear"].astype(int)),
        LANDMARK_POINT_RADIUS,
        COLORS["head"],
        -1,
    )
    cv2.circle(
        image,
        tuple(landmarks["shoulder"].astype(int)),
        LANDMARK_POINT_RADIUS,
        COLORS["shoulder"],
        -1,
    )
    cv2.circle(
        image,
        tuple(landmarks["hip"].astype(int)),
        LANDMARK_POINT_RADIUS,
        COLORS["hip"],
        -1,
    )
    cv2.circle(
        image,
        tuple(landmarks["knee"].astype(int)),
        LANDMARK_POINT_RADIUS,
        COLORS["knee"],
        -1,
    )
    cv2.circle(
        image,
        tuple(landmarks["ankle"].astype(int)),
        LANDMARK_POINT_RADIUS,
        COLORS["ankle"],
        -1,
    )

    # Draw connecting lines
    cv2.line(
        image,
        tuple(landmarks["ear"].astype(int)),
        tuple(landmarks["shoulder"].astype(int)),
        COLORS["line"],
        LANDMARK_LINE_THICKNESS,
    )
    cv2.line(
        image,
        tuple(landmarks["shoulder"].astype(int)),
        tuple(landmarks["hip"].astype(int)),
        COLORS["line"],
        LANDMARK_LINE_THICKNESS,
    )
    cv2.line(
        image,
        tuple(landmarks["hip"].astype(int)),
        tuple(landmarks["knee"].astype(int)),
        COLORS["line"],
        LANDMARK_LINE_THICKNESS,
    )
    cv2.line(
        image,
        tuple(landmarks["knee"].astype(int)),
        tuple(landmarks["ankle"].astype(int)),
        COLORS["line"],
        LANDMARK_LINE_THICKNESS,
    )


def _print_angle_measurements(angles: AngleMeasurements) -> None:
    """Print formatted angle measurements report.

    Args:
        angles: AngleMeasurements object with calculated angles.
    """
    angles_dict = angles.to_dict()

    print(f"\n{'═' * 70}")
    print(f"{'POSE LANDMARK ANALYSIS':^70}")
    print(f"{'═' * 70}")
    print(f"{'Angle Type':<20} {'Measured':>12} {'Normal Range':>18}")
    print(f"{'-' * 70}")

    for angle_name in [
        "pelvic_angle",
        "lumbar_angle",
        "trunk_lean",
        "head_angle",
        "knee_angle",
    ]:
        measured = angles_dict[angle_name]
        normal_range = NORMAL_ANGLE_RANGES[angle_name]
        normal_str = f"{normal_range[0]}–{normal_range[1]}°"

        print(f"{angle_name.replace('_', ' ').title():<20} {measured:>12.1f}° {normal_str:>18}")

    print(f"{'═' * 70}")


# ─────────────────────────────────────────────────────────────────
# Main Pipeline
# ─────────────────────────────────────────────────────────────────


def mark_and_analyze(image_path: Path, output_path: Path) -> AngleMeasurements:
    """Mark landmarks on image and analyze pose.

    Steps:
    1. Download model if needed
    2. Detect pose landmarks
    3. Calculate angles
    4. Draw landmarks on image
    5. Save annotated image
    6. Print measurements

    Args:
        image_path: Path to input image.
        output_path: Path to save marked image.

    Returns:
        AngleMeasurements with calculated angles.

    Raises:
        Various exceptions if any step fails.
    """
    download_model_if_needed()

    image, landmarks, angles = extract_landmarks_and_angles(image_path)

    _draw_landmarks_on_image(image, landmarks)

    cv2.imwrite(str(output_path), image)
    logger.info(f"✓ Marked image saved: {output_path}")

    _print_angle_measurements(angles)

    return angles


# ─────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────


def main() -> int:
    """Main entry point.

    Returns:
        Exit code (0 for success, 1 for failure).
    """
    try:
        if not INPUT_IMAGE_PATH.exists():
            logger.error(f"Image not found: {INPUT_IMAGE_PATH}")
            return 1

        mark_and_analyze(INPUT_IMAGE_PATH, OUTPUT_IMAGE_PATH)
        return 0

    except Exception as e:
        logger.error(f"Analysis failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    import sys

    sys.exit(main())
