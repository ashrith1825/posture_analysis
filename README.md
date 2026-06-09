# Posture Analysis

A side-profile posture analysis project built with **MediaPipe**, **OpenCV**, and **PyTorch**. The repo contains two scripts:

- `testing.py` trains a posture classifier on synthetic angle data and runs inference on an input image.
- `marking.py` detects pose landmarks, draws them on the image, and saves a marked-up version for visual inspection.

## What the project does

The workflow is simple:

1. Load a side-profile photo.
2. Detect pose landmarks with the MediaPipe Tasks API.
3. Extract posture angles such as pelvic angle, lumbar angle, trunk lean, head angle, and knee angle.
4. Train a small neural network on synthetic samples that represent common posture categories.
5. Predict the most likely posture class from the image.
6. Print a readable diagnosis with likely causes and corrective exercises.
7. Optionally mark the image with key landmarks for debugging and review.

## Main posture labels

The classifier is trained to recognize these posture patterns:

- Anterior Pelvic Tilt
- Posterior Pelvic Tilt
- Sway Back
- Thoracic Kyphosis
- Forward Head Posture
- Good Posture

## Libraries used

This project depends on:

- `mediapipe` for pose landmark detection
- `opencv-python` for reading, drawing, and saving images
- `torch` for the neural network classifier
- `numpy` for math and feature processing
- `pandas` for synthetic data creation
- `scikit-learn` for label encoding and train/validation split

## How it works internally

### `testing.py`

This script is the full analysis pipeline. It:

- downloads the MediaPipe pose model if it is missing
- generates synthetic posture training data
- trains a feed-forward neural network on the measured angles
- extracts pose angles from the input image
- classifies the posture type
- prints a detailed report with confidence and corrective guidance

### `marking.py`

This script is for visualization. It:

- downloads the same pose model if needed
- detects the main body landmarks
- draws key points and connection lines on the image
- saves a marked image for visual verification
- prints the measured angles against normal ranges

## File structure

- `testing.py` - training + posture classification pipeline
- `marking.py` - landmark visualization and angle reporting
- `pose_landmarker.task` - cached MediaPipe pose model
- `README.md` - project overview and usage

## Requirements

Use Python 3.10+ if possible.

Install the packages with:

```bash
pip install mediapipe opencv-python torch numpy pandas scikit-learn
```

## How to run

### Run the full posture analysis

```bash
python testing.py
```

### Run the landmark marker

```bash
python marking.py
```

## Input images

Both scripts currently use hardcoded image paths inside the source file. If you want to test a different image, update the `IMAGE_PATH` variable in the relevant script.

## Output

### `testing.py`

Prints:

- detected posture label
- confidence score
- angle measurements
- likely causes
- corrective exercises
- top 3 predictions

### `marking.py`

Produces:

- a saved image with pose points and connecting lines
- a console report of measured angles and normal ranges

## Notes

- The model file is downloaded automatically the first time you run the scripts.
- The classifier is trained on synthetic data, so results are intended as a practical demo and not a medical diagnosis.
- Side-profile images with the full body visible work best.
- Good lighting and a clear stance improve pose detection quality.

## Why this repo is useful

This project shows a complete computer vision workflow in one place:

- pose detection
- feature extraction from landmarks
- synthetic dataset generation
- neural network classification
- human-readable posture reporting
- image annotation for debugging

It is a compact example of turning raw pose landmarks into a usable posture-analysis tool.
