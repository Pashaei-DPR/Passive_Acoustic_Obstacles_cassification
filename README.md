# Explainable Passive Acoustic Obstacle Classification

This project explores whether sound recorded near a fan can distinguish an empty setup from different obstacle conditions. It compares a k-nearest neighbors (KNN) classifier and decision trees, including a tree that uses original acoustic features to provide readable classification rules.

![Illustration of the experimental setup: fan, airflow, obstacle, and microphone](obstacle_setup.png)

## Experiment and data

The experiment contains four conditions: **empty**, **bottle far**, **bottle near**, and **cube far**. The source files label the last condition `cube`. The beginning and end of each recording were trimmed to reduce noise, and the remaining audio was divided into one-second segments with 0.5-second overlap. The segments are mono at 44.1 kHz.

| Condition | Segments |
| --- | ---: |
| Empty | 818 |
| Bottle far | 604 |
| Bottle near | 614 |
| Cube | 733 |
| **Total** | **2,769** |

The diagram illustrates the experimental concept. The recordings alone do not establish which physical mechanism caused the differences between classes.

## Feature extraction

Each segment is represented by 166 features: the mean and standard deviation of 64 log-mel spectral energies, 13 mel-frequency cepstral coefficients (MFCCs), RMS energy, spectral centroid, bandwidth, roll-off, flatness, and zero-crossing rate. Extraction uses 25 ms Hann frames, a 10 ms hop, and a 2048-point FFT. The log-mel features are natural logarithms of area-normalized, mel-filtered power. Audio amplitude is not normalized.

## Evaluation

Each source recording is divided chronologically into approximately 70% training, 10% validation, and 20% test blocks. Windows that cross a boundary are excluded to avoid sharing audio samples between splits. This produces 1,935 training, 271 validation, and 549 test segments; 14 boundary segments are excluded.

For the PCA models, feature selection, standardization, and PCA are fitted using training data only. The first 50 components explain **90.06%** of the standardized training variance. KNN neighbor count and tree depth are selected using the validation set.

![Cumulative PCA explained variance on the training data](report_pca.png)

| Model | Input | Validation accuracy | Test accuracy |
| --- | --- | ---: | ---: |
| 1-nearest neighbor | 50 principal components | 100.00% | 99.45% |
| Decision tree, maximum depth 4 | 50 principal components | 98.89% | 97.63% |
| Decision tree, maximum depth 3 | Original features | 100.00% | 98.91% |

![KNN confusion matrix on the test data](report_knn_confusion.png)

## Decision-tree explanation

The original-feature tree learned these sequential rules:

1. If `logmel_44_mean > -9.3037`, predict **Empty**.
2. Otherwise, if `mfcc_07_mean <= 8.1733`, predict **cube**.
3. Otherwise, if `logmel_35_mean <= -7.2062`, predict **Bottle near**; otherwise, predict **Bottle far**.

The later thresholds apply only to segments that reach those branches. Log-mel means describe energy in particular frequency bands; the MFCC summarizes part of the spectral shape. These thresholds describe the fitted model and depend on the recording and feature-extraction settings.

![Decision tree fitted on original acoustic features](report_decision_tree.png)

## Reproduce the analysis

1. Install Python and the required packages:

   ```bash
   pip install numpy pandas matplotlib scikit-learn jupyter
   ```

2. Place the segment WAV files and `segments_manifest.csv` under `segment/`, preserving the relative paths in the manifest. The extractor expects mono, 16-bit PCM WAV files.
3. Generate the feature table:

   ```bash
   python extract_features.py
   ```

4. Open and run `code.ipynb` from the project directory. It reads `acoustic_features.csv`, creates the time-based splits, performs PCA and model tuning, and produces evaluation plots and PCA CSV files.

The existing `acoustic_features.csv` can be used to run the notebook without extracting the WAV features again, provided it corresponds to the supplied manifest and recordings.

## Project files

- `extract_features.py` — acoustic feature extraction from segmented WAV files.
- `segment/segments_manifest.csv` — source filenames and segment timing.
- `acoustic_features.csv` — extracted features and segment metadata.
- `code.ipynb` — splitting, PCA, classification, and evaluation.
- `report_composer.txt` — report source for the LaTeX Composer editor.
- `report_*.png` and `obstacle_setup.png` — figures used in the report and this README.

## Limitations

Each condition comes from a single source recording, and the test blocks are later portions of those same recordings. As a result, the reported accuracies measure performance within these recordings, not generalization to new sessions, environments, microphone placements, or gain settings. Recording-specific background or other conditions may be confounded with the labels. Overlapping segments are also correlated and should not be treated as independent experimental trials.

The next step is to repeat all conditions across independent sessions, document object distances and recording settings, and hold out entire sessions for testing.
