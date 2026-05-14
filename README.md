# partialspoof-audio-deepfake-detection-

AI-powered real-time audio deepfake detection system capable of identifying Real, Partial Spoof, and Full Spoof speech using deep learning and segment-level analysis.

---

## Overview

SpectraGuard is an intelligent audio spoof detection framework designed to detect and localize manipulated regions in speech recordings. Unlike conventional systems that perform only utterance-level classification, SpectraGuard performs segment-wise analysis to identify partially spoofed audio segments with improved interpretability and forensic value.

The system supports:

- Offline audio file analysis
- Real-time microphone monitoring
- Segment-level spoof localization
- Visualization of spoof confidence timelines
- Explainable AI-based result interpretation

---

## Key Features

- Real-time audio deepfake detection
- Partial spoof localization
- Segment-level analysis using sliding windows
- CNN + Transformer/Conformer-based architecture
- Log-Mel Spectrogram feature extraction
- Audio waveform and spoof timeline visualization
- Flask-based responsive web application
- User authentication and history management
- PDF report generation

### Classification Categories
- Real
- Partial Spoof
- Full Spoof

---

## System Workflow

1. Upload or record audio
2. Audio preprocessing and normalization
3. Sliding window segmentation
4. Log-Mel Spectrogram extraction
5. Deep learning inference
6. Segment-wise spoof probability estimation
7. Aggregation and classification
8. Visualization and report generation

---

## Deep Learning Architecture

### CNN Module
Used for:
- Local spectral feature extraction
- Harmonic artifact detection
- Spectrogram pattern learning

### Transformer / Conformer Module
Used for:
- Long-range temporal dependency modeling
- Sequential context understanding
- Detection of temporal inconsistencies

The hybrid architecture improves both local and global feature understanding for advanced spoof detection.

---

## Technologies Used

### Backend
- Python
- Flask
- TensorFlow / Keras

### Audio Processing
- Librosa
- NumPy
- SciPy

### Visualization
- Matplotlib

### Frontend
- HTML
- CSS
- JavaScript

### Database
- SQLite

---

## Project Structure

```text
partialspoof-audio-deepfake-detection/
│
├── static/
│   ├── css/
│   ├── js/
│   └── uploads/
│
├── templates/
│
├── app.py
├── partial_spoof.py
├── train_model.py
├── evaluate_dataset.py
├── update_db.py
├── init_db.py
├── final_model.h5
├── ckpt.h5
├── README.md
└── LICENSE
