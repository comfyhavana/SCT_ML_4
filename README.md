# Hand Gesture Recognition with MediaPipe and PyTorch

A hand-gesture classifier for the LeapGestRecog dataset. MediaPipe Hands
extracts 21 hand landmarks (63 values), a PyTorch MLP classifies the normalized
landmarks, and OpenCV provides a live webcam demo.

## Pipeline

```text
LeapGestRecog raw images
        ↓
MediaPipe landmark extraction on every image
        ↓
Landmark normalization and failed-detection logging
        ↓
clean_landmarks.csv (successful detections only)
        ↓
Stratified 70% train / 15% validation / 15% test split
        ↓
Training-only StandardScaler → MLP training → evaluation → live inference
```

Splitting happens only after successful landmark extraction. This prevents a
gesture class from disappearing from validation or test because MediaPipe could
not detect a hand in its subject-specific images.

## Dataset

Download the LeapGestRecog dataset from:

https://www.kaggle.com/datasets/gti-upm/leapgestrecog

Extract it into the project root:

## Dataset layout

Place the original dataset in this layout:

```text
dataset/
└── leapGestRecog/
    ├── 00/
    │   ├── 01_palm/
    │   ├── 02_l/
    │   └── ...
    ├── 01/
    └── ...
```

The supported gesture labels are `01_palm`, `02_l`, `03_fist`,
`04_fist_moved`, `05_thumb`, `06_index`, `07_ok`, `08_palm_moved`, `09_c`,
and `10_down`.

## Installation

```bash
pip install numpy pandas matplotlib scikit-learn mediapipe torch opencv-python tqdm
```

## Run the project

### 1. Extract landmarks and create stratified splits

```bash
python src/02_extract_landmarks.py
```

This command traverses every subject and gesture directory, processes each
image, writes failed detections separately, and validates that all classes
exist in train, validation, and test splits.

Useful options:

```bash
python src/02_extract_landmarks.py --seed 42
python src/02_extract_landmarks.py --min-detection-confidence 0.3
python src/02_extract_landmarks.py --limit 100
```

`--limit` is suitable only for a quick smoke test; it may not contain enough
successful images from every class to create valid stratified splits.

### 2. Inspect the training dataset (optional)

```bash
python src/03_landmark_analysis.py
```

### 3. Build PyTorch datasets and save preprocessing artifacts

```bash
python src/04_dataset.py
```

The `StandardScaler` is fitted only on training landmarks, then saved with the
label encoder for evaluation and realtime inference.

### 4. Train and evaluate the MLP

```bash
python src/05_train_evaluate.py --epochs 10
```

To evaluate an existing checkpoint only:

```bash
python src/05_train_evaluate.py --evaluate-only
```

### 5. Run the realtime demo

```bash
python src/06_realtime_inference.py
```

Press `q` to close the webcam window. The UI displays the dynamic hand box,
MediaPipe skeleton, predicted gesture, confidence bar, handedness, and FPS.

## Generated artifacts

```text
outputs/
├── landmarks/
│   ├── clean_landmarks.csv
│   ├── failed_images.csv
│   ├── landmarks_train.csv
│   ├── landmarks_val.csv
│   ├── landmarks_test.csv
│   └── split_summary.csv
├── models/
│   ├── best_mlp.pth
│   ├── scaler.pkl
│   └── label_encoder.pkl
└── eval/
    ├── classification_report.txt
    ├── classification_report.json
    ├── confusion_matrix.png
    └── misclassified.csv
```

`clean_landmarks.csv` contains `subject_id`, `label`, `filename`, and
`lm_0` through `lm_62`. `failed_images.csv` contains the same sample metadata
plus a failure reason; failed samples never enter the clean dataset or a split.

## Reproducibility and validation

- The default random seed is `42`.
- Splits are stratified by gesture label at 70/15/15.
- The extraction command prints per-split sample counts, class counts,
  percentages, and missing classes.
- It raises an error when a class is missing or has too few successful
  detections to support all three splits.
- Realtime inference uses the exact saved `StandardScaler`, `LabelEncoder`,
  and landmark normalization used by the trained model.

`src/01_subject_split.py` is intentionally deprecated. Do not create
subject-wise image splits; use `src/02_extract_landmarks.py` as the only
dataset-generation entry point.
