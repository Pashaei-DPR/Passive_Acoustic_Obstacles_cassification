# Acoustic Obstacle Detection from Fan Noise

Detecting objects placed in front of a fan, and how far away they are, using only the sound the fan makes. A microphone records the fan's airflow noise, and an object in the airflow changes that sound. Each short audio segment is described by 44 cepstral and spectral features and classified with an **SVM** or **KNN** model.

| Model | Test accuracy |
|-------|:-------------:|
| **SVM** (RBF, C = 10) | **99.71%** (347 / 348) |
| KNN (k = 21, distance-weighted) | 98.85% (344 / 348) |

## Experiment

Five-minute recordings were made in front of a running fan under four conditions:

| Label | Condition | Distance from fan | Recordings |
|:-----:|-----------|:-----------------:|:----------:|
| 1 | Bottle (far) | 10 cm | `1_Bottle far.m4a` |
| 2 | Bottle (near) | 5 cm | `2_Bottle near.m4a` |
| 3 | Empty (no obstacle) | — | `3_Empty.m4a` |
| 4 | Cube | 10 cm | `4_cube.m4a`, `5_cube.m4a` |

- The raw recordings were cleaned before processing: a few seconds were trimmed from the start and end of each file to remove handling noise.
- The cube was recorded in two separate sessions, and both share label `4`.

## Pipeline

```
raw .m4a recordings
        │
        ▼
1. Segmentation       1.5 s windows, 0.5 s overlap (1.0 s hop) → .wav + metadata.csv
        │
        ▼
2. Feature extraction 44 features per segment (librosa) → features.csv
        │
        ▼
3. Classification     80/20 stratified split, StandardScaler, SVM / KNN
```

### 1. Segmentation
Each recording is loaded with `librosa` at its native sampling rate and cut into **1.5 s** windows with **0.5 s overlap**, which gives a new segment every second. Only full windows are kept. Segments are saved as `.wav` files in `segments/`, and `metadata.csv` stores each segment's path and label.

This produced **1,740 segments** in total.

### 2. Feature extraction
For each segment, features are computed frame by frame and averaged over the segment:

| Feature | Count |
|---------|:-----:|
| MFCC (1–13) | 13 |
| Delta MFCC | 13 |
| Delta-delta MFCC | 13 |
| RMS energy | 1 |
| Zero-crossing rate | 1 |
| Spectral centroid | 1 |
| Spectral bandwidth | 1 |
| Spectral roll-off | 1 |
| **Total** | **44** |

Results are saved to `features.csv`. The columns are unnamed (`0`–`43`), in the order of the table above, followed by `label`.

### 3. Classification
- 80/20 stratified train/test split (`random_state=42`), giving 1,392 training and 348 test segments
- Features standardized with `StandardScaler`, fitted on the training set only
- **SVM:** RBF kernel, `C=10`, `gamma="scale"`
- **KNN:** `k` searched from 1 to 30 with 5-fold cross-validation; best `k = 21`; final model uses `weights="distance"`

## Results

### Per-class metrics

| Class | SVM P / R / F1 | KNN P / R / F1 | Test segments |
|-------|:--------------:|:--------------:|:-------:|
| 1 — Bottle far | 1.00 / 0.98 / 0.99 | 1.00 / 0.93 / 0.97 | 61 |
| 2 — Bottle near | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 61 |
| 3 — Empty | 0.99 / 1.00 / 0.99 | 0.95 / 1.00 / 0.98 | 82 |
| 4 — Cube | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 144 |

### Confusion matrices (rows = true, columns = predicted)

**SVM**
```
           far  near  empty  cube
far         60     0      1     0
near         0    61      0     0
empty        0     0     82     0
cube         0     0      0   144
```

**KNN**
```
           far  near  empty  cube
far         57     0      4     0
near         0    61      0     0
empty        0     0     82     0
cube         0     0      0   144
```

**Takeaways**
- Neither model ever confuses the two bottle distances (5 cm vs. 10 cm).
- All errors are of one kind: a **far bottle predicted as empty**. At 10 cm the bottle seems to disturb the airflow only slightly.
- The SVM does slightly better than KNN on the same features (1 error vs. 4).

## Limitations

- **The accuracy is likely optimistic.** Segments overlap by 0.5 s and the train/test split is random, so neighboring segments, which share audio, can land in both sets. A time-based split, such as the first 80% of each recording for training and the last 20% for testing, would give a more realistic estimate.
- **One recording session per condition** (except the cube). The model may partly learn session-specific details such as small changes in fan speed or background noise, not just the obstacle.
- Small setup: one fan, one microphone, one room, two objects, two distances.

## Getting Started

### Requirements
- Python 3.10+
- [FFmpeg](https://ffmpeg.org/), needed to read `.m4a` files

```bash
pip install librosa soundfile numpy pandas scikit-learn matplotlib seaborn joblib
```

### Usage
1. Put the five `.m4a` recordings next to `code.ipynb`.
2. Run the **metadata** cell. It creates `segments/` and `metadata.csv`. The first cell does the same segmentation without metadata, so you can skip it.
3. Run the **feature extraction** cells to create `features.csv`.
4. Run the **SVM** cell and/or the **KNN** cell.

### Saved models
| File | Contents |
|------|----------|
| `svm_model.pkl`, `scaler.pkl`, `label_encoder.pkl` | Trained SVM and its preprocessing |
| `knn_model.pkl`, `scaler_knn.pkl`, `label_encoder_knn.pkl` | Trained KNN and its preprocessing |

To classify a new segment:
```python
import joblib
svm = joblib.load("svm_model.pkl")
scaler = joblib.load("scaler.pkl")
le = joblib.load("label_encoder.pkl")

features = extract_features("new_segment.wav")         # from the notebook
pred = svm.predict(scaler.transform([features]))
print(le.inverse_transform(pred))                       # e.g. ['2']
```

## Repository Structure

```
├── code.ipynb          # segmentation, feature extraction, SVM, KNN
├── segments/           # 1.5 s .wav segments (generated)
├── metadata.csv        # segment path + label (generated)
├── features.csv        # 44 features + label (generated)
├── *.pkl               # saved models, scalers, label encoders (generated)
└── README.md
```

## Future Work

- Time-based or session-based train/test split to remove overlap leakage
- Feature-importance analysis to find which of the 44 features matter most
- CNN on log-Mel spectrograms
- More objects, materials, distances, fan speeds and background noise conditions
