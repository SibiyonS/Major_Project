# Explainable AI Framework for Deepfake Voice Detection in Digital Forensics

An audio deepfake detection system that classifies speech recordings as **Real** or **Fake** using a CNN–BiLSTM model, and provides visual and textual explanations to make the prediction easier to inspect.

> Academic major project — B.Tech Computer Science and Engineering, SASTRA Deemed to be University, Srinivasa Ramanujan Centre, May 2026.

## Overview

AI-based text-to-speech and voice-cloning systems can produce convincing synthetic speech. Such audio can be misused for impersonation, fraud, misinformation, and other security-related activities. This project explores a deep-learning-based approach for identifying synthetic or manipulated voice recordings.

The system combines:

- Audio preprocessing and feature extraction.
- A **CNN–BiLSTM model with an attention mechanism** for binary classification.
- **Grad-CAM** and attention visualizations to show which spectrogram regions and time segments influenced a prediction.
- A Flask web application for audio submission and result review.
- Explainable-AI report generation, including visual evidence and a human-readable explanation.

The application is intended to support audio analysis and digital-forensics workflows. Its output should be treated as decision support, not as standalone legal proof.

## Main Features

- Accepts prerecorded audio files in formats including WAV, MP3, FLAC, M4A, and OGG.
- Converts audio to a standardized representation for model processing.
- Resamples audio to **16 kHz mono** during preprocessing.
- Extracts Mel-spectrogram features and uses MFCC as an audio feature representation.
- Predicts one of two classes:
  - `0` — Real
  - `1` — Fake
- Produces a prediction probability / confidence score.
- Uses a tuned classification threshold.
- Displays Grad-CAM heatmaps and BiLSTM attention visualizations.
- Generates a human-readable explanation and structured forensic reports.
- Provides a Flask-based interface for uploading and analyzing audio.

## System Workflow

```text
Audio upload
    |
    v
Audio loading and standardization
(16 kHz, mono; supported audio formats)
    |
    v
Preprocessing and segmentation
    |
    v
Feature extraction
(Mel spectrogram / MFCC)
    |
    v
CNN feature extraction
    |
    v
BiLSTM temporal learning
    |
    v
Attention pooling
    |
    v
Binary classification
(Real / Fake + probability)
    |
    +---------------------------+
    |                           |
    v                           v
Grad-CAM visualization    Attention visualization
    |                           |
    +-------------+-------------+
                  |
                  v
       Explanation and report
                  |
                  v
          Flask web interface
```

## Model Architecture

The classification model is implemented in PyTorch as a CNN–BiLSTM network with attention pooling.

### 1. CNN feature extractor

The convolutional feature extractor contains three convolutional blocks. The blocks use:

- `Conv2D`
- Batch normalization
- ReLU activation
- Max pooling

The CNN learns local time-frequency patterns from the Mel-spectrogram representation.

### 2. BiLSTM sequence model

The CNN feature maps are reshaped into a sequence and passed to a **two-layer bidirectional LSTM**. The BiLSTM processes the sequence in forward and backward directions to learn temporal relationships in speech.

The model configuration documented in the report uses a hidden size of 64.

### 3. Attention pooling

An attention module assigns weights to the sequence time steps and combines them into a weighted representation. These attention weights can also be visualized to show which time segments received greater focus.

### 4. Classification head

The final classifier uses layer normalization, fully connected layers, GELU activations, and dropout. It produces a single logit for binary classification.

### 5. Training loss

The training approach combines:

- **Binary Cross-Entropy (BCE)** for classification.
- **Focal Loss** to give additional focus to difficult or minority-class samples.

The report also describes threshold optimization to balance precision and recall.

## Explainable AI

The project includes two complementary visual explanation methods:

### Grad-CAM

Grad-CAM generates a heatmap over the spectrogram to highlight time-frequency regions that influence the model's output.

### BiLSTM attention visualization

The attention weights show which sequence time steps receive greater importance during attention pooling. This provides a time-oriented view of the model's focus.

Together, these visualizations help users inspect the model's behavior. They are explanations of model behavior, not proof that a recording is genuine or manipulated.

## Dataset

The report describes a combined dataset assembled from multiple real and synthetic audio sources, including:

- FakeAVCeleb
- CommonVoice2
- Fake or Real Audio Dataset
- Deep Voice Deepfake Voice Recognition Dataset
- Audio Deepfake Detection Dataset
- Deepfakee Data Dataset
- FakeAudio Dataset
- In-the-Wild Audio Deepfake Dataset

### Dataset summary reported in the project

| Item | Count |
|---|---:|
| Total audio files | 285,022 |
| Real samples (label 0) | 121,438 |
| Fake samples (label 1) | 163,584 |
| Training split | 199,515 |
| Validation split | 42,753 |
| Testing split | 42,754 |

The split is approximately **70% training, 15% validation, and 15% testing**. The report describes preprocessing into 16 kHz mono WAV audio and feature caching. The Mel-spectrogram feature representation is reported as **128 × 126**.

Dataset availability and redistribution rights depend on the original dataset providers. Obtain the datasets from their respective sources and comply with their licenses; the dataset audio is not included in this repository unless explicitly provided.

## Results

The project report records the following test metrics:

| Metric | Reported result |
|---|---:|
| Accuracy | 98.39% |
| Precision | 98.05% |
| Recall | 99.04% |
| F1-score | 98.54% |
| ROC-AUC | 99.89% |

### Threshold optimization

The report records an optimized decision threshold of **0.563**, with an F1-score of **0.9852** during threshold optimization. This was selected instead of the default 0.5 threshold to improve the balance between precision and recall.

### Confusion matrix

The report's confusion-matrix discussion records:

| Actual class | Predicted Real | Predicted Fake |
|---|---:|---:|
| Real | 84,483 | 2,075 |
| Fake | 994 | 104,127 |

The confusion-matrix counts and the summary test metrics are reproduced as reported in the project document. They are presented separately because the report gives them in separate result sections.

**Evaluation note:** Results are specific to the dataset and evaluation procedure used in this academic project. Performance on unseen datasets, languages, recording conditions, and newly developed synthesis systems may differ.

## Technology Stack

| Area | Tools / technologies |
|---|---|
| Programming language | Python |
| Deep learning framework | PyTorch |
| Audio processing | Librosa, SoundFile |
| Data handling | NumPy, Pandas |
| Visualization | Matplotlib |
| Model | CNN, BiLSTM, Attention |
| Explainability | Grad-CAM, attention visualization |
| Web application | Flask |
| Version control | Git, GitHub |

The report also documents the use of a generative-AI component for converting technical analysis into a human-readable explanation.

## Repository Contents

The project report documents the following implementation modules and responsibilities:

| Module / file | Purpose |
|---|---|
| `preprocess.py` | Audio conversion, dataset collection, splitting, and feature-cache preparation |
| `train.py` | Model training, validation, checkpoint saving, and evaluation |
| `model.py` | CNN–BiLSTM model and attention-pooling implementation |
| `utils.py` | Reproducibility, JSON saving, and checkpoint loading |
| Flask application | Audio upload, inference, explanation display, and report generation |

The exact folder layout and entry-point filenames should follow the source code included in this repository.

## Setup

The project report documents Python-based development using PyTorch, Librosa, Pandas, NumPy, Matplotlib, and Flask. The exact dependency versions and launch command should be taken from the repository's dependency and application files.

A typical local setup is:

1. Install Python and Git.
2. Clone this repository.
3. Create and activate a virtual environment.
4. Install the dependencies listed in the project's `requirements.txt` (if included).
5. Obtain the required datasets and place them in the dataset location expected by the preprocessing configuration.
6. Ensure the trained model checkpoint and any required configuration files are available.
7. Start the Flask application using the entry point defined in the source code.

```bash
git clone https://github.com/SibiyonS/Major_Project.git
cd Major_Project
```

> **Important:** Training requires the datasets and can require substantial storage and compute resources. The README does not assume a particular Flask entry-point filename, checkpoint filename, or environment-variable name; use the actual names defined in the checked-in source code.

## Limitations

The project report identifies the following scope limitations:

- The system analyzes prerecorded audio; it is not a live-streaming detector.
- The system does not identify which synthesis tool or model generated a fake recording.
- The reported scope is focused on monolingual English audio and does not provide multilingual optimization.
- Detection performance may vary for audio sources and synthesis techniques not represented in the training data.
- Model explanations help inspect predictions but should not be treated as conclusive forensic evidence by themselves.

## Future Work

Potential improvements identified in the project include:

- Expand the dataset with more diverse real and synthetic speech.
- Improve generalization to unseen deepfake-generation methods and recording environments.
- Extend support to multilingual audio.
- Explore more advanced deep-learning architectures.
- Improve the forensic reporting and analysis workflow.

## Project Information

**Project title:** Explainable AI Framework for Deepfake Voice Detection in Digital Forensics  
**Institution:** SASTRA Deemed to be University  
**Campus:** Srinivasa Ramanujan Centre, Kumbakonam, Tamil Nadu, India  
**Department:** Computer Science and Engineering  
**Academic year:** 2025–2026  
**Report submission:** May 2026  
**Project guide:** Dr. R Bala Krishnan, Assistant Professor, Department of CSE

### Team Members

| Name | Register number | Contribution described in the report |
|---|---|---|
| Lokeshwaran M | 226003082 | Testing, evaluation, and threshold optimization |
| Parthasarathy P | 226003097 | Audio preprocessing, conversion, feature extraction, and dataset splitting |
| Sibiyon S | 226003123 | CNN–BiLSTM model, training pipeline, and hybrid loss optimization |

## Acknowledgement

This project was carried out as the B.Tech major project at the Department of Computer Science and Engineering, SASTRA Deemed to be University, Srinivasa Ramanujan Centre, under the guidance of Dr. R Bala Krishnan.

---

*This README is prepared from the team's final project report (May 2026). For exact execution instructions, refer to the source code and configuration files committed to the repository.*
