# P300-Based Brain-Computer Interface (BCI) Classification

A machine learning pipeline for P300 event-related potential (ERP) detection and classification using EEG data. This project demonstrates the feasibility of using P300 responses for brain-computer interface applications.

## Overview

The P300 component is a positive deflection in the human event-related potential (ERP) that occurs approximately 300ms after a rare or significant stimulus. This project implements a complete pipeline for:

1. **Preprocessing** EEG signals (filtering, epoching, baseline correction)
2. **Feature extraction** from P300 time windows
3. **Classification** using multiple machine learning models
4. **Visualization** of results and performance metrics

## Features

- Automated EEG data preprocessing with MNE library
- Multi-window feature extraction (P300 and N100 components)
- Comparison of 4 classification algorithms:
  - Logistic Regression
  - Linear Discriminant Analysis (LDA)
  - Random Forest
  - Support Vector Machine (SVM)
- Cross-validation for robust performance estimation
- Comprehensive visualizations (confusion matrices, ROC curves, feature importance)
- Detailed performance metrics (accuracy, precision, recall, F1-score, ROC-AUC)

## Requirements

```
python >= 3.8
numpy
matplotlib
mne
scikit-learn
seaborn
pandas
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/FatimaALzahrani/Research.git
cd Research
```

2. Install required packages:

```bash
pip install numpy matplotlib mne scikit-learn seaborn pandas
```

## Usage

### 1. Preprocessing

Run the preprocessing script to load, filter, and epoch the EEG data:

```bash
python preprocessing.py
```

This will:

- Load EEG data from MNE sample dataset
- Apply bandpass filter (0.5-30 Hz)
- Extract epochs around stimulus events (-200ms to +800ms)
- Perform baseline correction
- Generate ERP waveforms and topographic maps
- Save processed data to `~/p300_bci_results/results/`

### 2. Classification

Run the classification script to train and evaluate models:

```bash
python classification.py
```

This will:

- Extract features from P300 and N100 time windows
- Train 4 different classifiers
- Perform 5-fold cross-validation
- Generate performance visualizations
- Save results to `~/p300_bci_results/`

## Project Structure

```
Research/
├── preprocessing.py          # EEG preprocessing pipeline
├── classification.py         # Feature extraction and classification
└── README.md                # Project documentation

Output (~/p300_bci_results/):
├── figures/                 # Generated visualizations
│   ├── erp_event_*_waveforms.png
│   ├── erp_event_*_topomaps.png
│   ├── confusion_matrices_all_models.png
│   ├── performance_metrics_all_models.png
│   ├── roc_curves_all_models.png
│   ├── feature_importance.png
│   └── model_comparison.png
└── results/                 # Processed data and reports
    ├── epochs_data.npy
    ├── channel_names.npy
    ├── evoked_event_*-ave.fif
    └── comprehensive_results_final.txt
```

## Methodology

### Signal Processing

- **Sampling rate**: 256 Hz (resampled)
- **Bandpass filter**: 0.5-30 Hz (4th-order Butterworth)
- **Epoch window**: -200ms to +800ms relative to stimulus
- **Baseline**: -200ms to 0ms

### Feature Extraction

For each EEG channel, 4 features are extracted:

1. Mean amplitude in P300 window (250-550ms)
2. Peak amplitude in P300 window
3. Mean amplitude in N100 window (100-200ms)
4. Standard deviation in P300 window

### Classification

- **Train/Test split**: 70/30
- **Feature scaling**: StandardScaler (z-score normalization)
- **Cross-validation**: 5-fold stratified
- **Evaluation metrics**: Accuracy, Precision, Recall, F1-score, ROC-AUC

## Results

The classification pipeline achieves above-chance performance across all models, with SVM and Random Forest showing the best results. Detailed performance metrics are saved in `comprehensive_results_final.txt`.

## Visualizations

### ERP Analysis

**Event-Related Potential Waveforms**

![ERP Waveforms](figures/erp_waveforms.png)

Time-domain representation of averaged brain responses across multiple EEG channels, showing the characteristic P300 component around 300-500ms post-stimulus.

**Topographic Maps**

![Topographic Maps](figures/erp_event_5_topomaps.png)

Spatial distribution of electrical activity across the scalp at key time points (300ms, 450ms, 600ms), revealing the centro-parietal maximum typical of P300 responses.

### Classification Performance

**Confusion Matrices**

![Confusion Matrices](figures/confusion_matrices_all_models.png)

Classification accuracy breakdown for all four models (LR, LDA, RF, SVM), showing true positives, true negatives, false positives, and false negatives.

**Performance Metrics Comparison**

![Performance Metrics](figures/performance_metrics_all_models.png)

Comprehensive comparison of accuracy, precision, recall, F1-score, and ROC-AUC across all classifiers.

**ROC Curves**

![ROC Curves](figures/roc_curves_all_models.png)

Receiver Operating Characteristic curves demonstrating the trade-off between true positive rate and false positive rate for each model.

**Model Accuracy Comparison**

![Model Comparison](figures/model_comparison.png)

Direct comparison of classification accuracy across all four models, with SVM and Random Forest achieving the highest performance.

**Feature Importance**

![Feature Importance](figures/feature_importance.png)

Top 15 most discriminative features identified through permutation importance analysis, highlighting which EEG channels and time windows contribute most to classification.

## Applications

P300-based BCIs have potential applications in:

- Assistive technology for individuals with motor disabilities
- Speller systems for communication
- Lie detection and cognitive assessment
- Neurofeedback training
- Gaming and entertainment interfaces

## References

- Farwell, L. A., & Donchin, E. (1988). Talking off the top of your head: toward a mental prosthesis utilizing event-related brain potentials. _Electroencephalography and Clinical Neurophysiology_, 70(6), 510-523.
- Polich, J. (2007). Updating P300: an integrative theory of P3a and P3b. _Clinical Neurophysiology_, 118(10), 2128-2148.

## Dataset

This project uses the MNE-Python sample dataset, which contains MEG/EEG recordings from a single subject. The dataset is automatically downloaded when running the preprocessing script.

**Citation**: Gramfort et al. (2013). MEG and EEG data analysis with MNE-Python. _Frontiers in Neuroscience_, 7, 267.

## License

MIT License - feel free to use this code for research and educational purposes.
