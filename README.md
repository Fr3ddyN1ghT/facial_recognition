<<<<<<< HEAD
# Facial Recognition

A real-time facial recognition project in Python. It detects faces from a webcam, lets you enroll new people on the fly, stores them in a local SQLite database, and optionally trains an SVM classifier on top of the stored face embeddings.

## Features

- **Real-time detection and recognition** from a webcam feed
- **Live enrollment**: press a key, type a name, and the face is saved immediately
- **SQLite storage** for face encodings (no database server required)
- **Trainable ML classifier**: an SVM learns decision boundaries between enrolled people, with train/test evaluation and confidence thresholding
- **Graceful fallback**: uses nearest-neighbor distance matching until a classifier has been trained

## How it works

Recognition happens in two stages:

1. **Representation**: the `face_recognition` library (built on dlib's pretrained ResNet) converts each detected face into a 128-number embedding. This is transfer learning: the hard, data-hungry part is already solved by a pretrained network.
2. **Decision**: a classifier decides whose face an embedding belongs to.
   - *Without a trained model:* the embedding is compared against every stored embedding, and the closest match wins if its distance is under `TOLERANCE` (default `0.5`).
   - *With a trained model:* an RBF-kernel SVM predicts the person and a confidence score. Predictions below `PROB_THRESHOLD` (default `0.6`) are shown as "Unknown" instead of forcing a guess.

## Project structure

| File | Purpose |
|---|---|
| `facial_recognition.py` | Main app: webcam loop, live enrollment, classifier loading and retraining |
| `face_db.py` | SQLite database layer (init, add, load, list, delete) |
| `enroll_face.py` | CLI to enroll a person from an image file or a webcam capture |
| `train_classifier.py` | Trains and evaluates the SVM on stored embeddings, saves `classifier.pkl` |

Files generated at runtime (not committed): `faces.db` and `classifier.pkl`.

## Requirements

- Python 3.9+
- A webcam
- A C++ toolchain and CMake if `dlib` has to be built from source

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install opencv-python face_recognition scikit-learn joblib
pip install face_recognition_models "setuptools<81"
```

`sqlite3` ships with Python, so the database needs nothing extra.

If `dlib` fails to build, run `pip install cmake` first. On Windows, you can skip the compiler by installing a prebuilt dlib (`pip install dlib-bin`) and then `pip install face_recognition --no-deps`.

## Usage

### Run the live app

```bash
python facial_recognition.py
```

| Key | Action |
|---|---|
| `n` | Enroll the face currently in view (you'll be prompted for a name in the terminal) |
| `t` | Train or retrain the SVM classifier on everyone enrolled so far |
| `q` | Quit |

Faces are boxed in green when recognized and red when unknown. If several faces are in view when you press `n`, the largest (closest) one is enrolled.

### Enroll from the command line (optional)

```bash
python enroll_face.py "Alice" path/to/photo.jpg
python enroll_face.py "Bob" --webcam
```

### Train the classifier

Enroll **several captures per person** (aim for 5-10, varying angle, lighting and expression), then either press `t` in the live app or run:

```bash
python train_classifier.py
```

It prints per-person example counts, test accuracy and a classification report, then saves `classifier.pkl`. Retrain whenever you enroll new people or captures.

## Configuration

Constants at the top of `facial_recognition.py`:

| Setting | Default | Meaning |
|---|---|---|
| `TOLERANCE` | `0.5` | Distance-matching threshold; lower is stricter |
| `PROB_THRESHOLD` | `0.6` | Minimum classifier confidence to accept a prediction |
| `FRAME_SCALE` | `0.25` | Frame downscale factor; smaller is faster but less accurate |
=======
# facial_recognition
>>>>>>> 5d468d4dc054c587e5788c5e2a5a9a20816aae10
