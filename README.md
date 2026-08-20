# SpectraGuard — Partial Spoof Audio Deepfake Detection

> **AI-powered audio deepfake detection and partial spoof localization system using deep learning, segment-level analysis, and a Flask web application.**

SpectraGuard is an audio deepfake detection system designed to identify **Real, Partial Spoof, and Full Spoof** speech. Unlike conventional audio deepfake classifiers that provide only an utterance-level prediction, SpectraGuard analyzes speech using sliding windows to identify and localize potentially manipulated regions.

The system combines **audio signal processing, Log-Mel Spectrogram features, deep learning inference, segment-level analysis, visualization, user authentication, detection history, and automated PDF reporting** into a web-based application.

## Features

### 🎙️ Audio Analysis

- Upload audio files for offline analysis
- Real-time microphone recording and monitoring
- Support for common audio formats
- Audio normalization and preprocessing
- Automatic silence trimming
- Sliding-window segment analysis
- Segment-level spoof probability estimation

### 🤖 Deepfake Detection

The system classifies speech into:

- **Real** — genuine speech
- **Partial Spoof** — genuine speech containing manipulated/spoofed regions
- **Full Spoof** — predominantly or completely synthetic/manipulated speech

### 📍 Partial Spoof Localization

SpectraGuard does more than classify an entire recording. It analyzes individual audio segments and identifies regions with elevated spoof probability, allowing potentially manipulated portions of speech to be localized on a timeline.

### 📊 Visualization

The application provides visual analysis including:

- Audio waveform
- Log-Mel Spectrogram
- Spoof confidence timeline
- Segment-level detection results
- Spoof region visualization

### 📄 PDF Reports

Detection results can be exported as PDF reports containing relevant analysis information and visualizations.

### 👤 User Management

The application includes:

- User registration
- Secure password hashing
- Login/logout functionality
- User-specific detection history
- Historical detection result retrieval

### 🧹 Automatic File Cleanup

Uploaded files are automatically cleaned up periodically to prevent temporary audio files from accumulating indefinitely.

## System Workflow

```text
             ┌──────────────────────┐
             │   Audio Input        │
             │ Upload / Microphone  │
             └──────────┬───────────┘
                        │
                        ▼
             ┌──────────────────────┐
             │ Audio Preprocessing  │
             │ • Resampling         │
             │ • Normalization      │
             │ • Silence Removal    │
             └──────────┬───────────┘
                        │
                        ▼
             ┌──────────────────────┐
             │ Sliding Window       │
             │ Segmentation         │
             └──────────┬───────────┘
                        │
                        ▼
             ┌──────────────────────┐
             │ Log-Mel Spectrogram  │
             │ Feature Extraction   │
             └──────────┬───────────┘
                        │
                        ▼
             ┌──────────────────────┐
             │ Deep Learning Model  │
             │ CNN + Transformer /  │
             │ Conformer-based      │
             │ inference            │
             └──────────┬───────────┘
                        │
                        ▼
             ┌──────────────────────┐
             │ Segment-Level        │
             │ Spoof Probabilities  │
             └──────────┬───────────┘
                        │
                        ▼
             ┌──────────────────────┐
             │ Result Aggregation   │
             │ & Classification     │
             └──────────┬───────────┘
                        │
              ┌─────────┴─────────┐
              ▼                   ▼
      ┌───────────────┐   ┌────────────────┐
      │ Visualization │   │ PDF Report     │
      └───────────────┘   └────────────────┘
```

## Deep Learning Architecture

SpectraGuard uses a deep learning architecture designed to capture both local spectral characteristics and temporal dependencies in speech.

### CNN Feature Extraction

The convolutional component is used to learn local patterns from spectrogram representations, including:

- Spectral artifacts
- Harmonic inconsistencies
- Local frequency patterns
- Time-frequency characteristics

### Transformer / Conformer Temporal Modeling

The temporal modeling component captures relationships across the audio sequence and helps identify inconsistencies that may not be visible from isolated frames.

The application is currently configured around a **Conformer-oriented inference pipeline**.

## Audio Processing

The current application uses the following primary configuration:

| Parameter | Value |
|---|---:|
| Sample Rate | 16 kHz |
| Analysis Duration | 3.5 seconds |
| Spectrogram Time Bins | 256 |
| Spectrogram Frequency Bins | 128 |
| FFT Size | 2048 |
| Minimum Frequency | 20 Hz |
| Maximum Frequency | 8 kHz |
| Minimum Spoof Segment | 0.25 seconds |
| Maximum Segment Merge Gap | 0.35 seconds |

The application uses **Log-Mel Spectrogram-based audio representations** for model inference.

## Detection Thresholds

The application uses multiple thresholds for segment detection and confirmation:

```text
Detection Threshold       = 0.45
Confirmation Threshold    = 0.65
Display Threshold         = 0.50
```

These thresholds are used by the segment-level detection pipeline to reduce isolated false detections and improve the stability of detected spoof regions.

## Technology Stack

### Backend

- Python
- Flask
- SQLite
- TensorFlow
- TensorFlow I/O

### Audio Processing

- Librosa
- NumPy
- SciPy
- SoundFile / WAV processing

### Machine Learning

- TensorFlow / Keras
- CNN
- Transformer / Conformer-based temporal modeling
- Log-Mel Spectrogram features

### Visualization

- Matplotlib
- Librosa display utilities

### Reporting

- ReportLab

### Frontend

- HTML
- CSS
- JavaScript
- Flask/Jinja templates

## Project Structure

```text
partialspoof-audio-deepfake-detection-/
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
├── evaluate_dataset.py
├── fix_plots.py
├── init_db.py
├── patch_app.py
│
├── final_model.h5
├── ckpt.h5
│
├── README.md
├── LICENSE
└── .gitignore
```

### Main Files

| File | Purpose |
|---|---|
| `app.py` | Main Flask application, authentication, audio processing, inference, visualization, history, and report generation |
| `partial_spoof.py` | Partial spoof detection and related processing logic |
| `evaluate_dataset.py` | Dataset/model evaluation utilities |
| `fix_plots.py` | Plot-related processing/fixes |
| `init_db.py` | Database initialization |
| `patch_app.py` | Application patch/update utility |
| `final_model.h5` | Trained deep learning model |
| `ckpt.h5` | Model checkpoint |
| `templates/` | Flask/Jinja HTML templates |
| `static/` | CSS, JavaScript, uploads, and generated application assets |

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Devadeth-cmyk/partialspoof-audio-deepfake-detection-.git
cd partialspoof-audio-deepfake-detection-
```

### 2. Create a Virtual Environment

#### Windows

```powershell
python -m venv myvenv
```

Activate it using PowerShell:

```powershell
.\myvenv\Scripts\Activate.ps1
```

If PowerShell blocks script execution for the current session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Then:

```powershell
.\myvenv\Scripts\Activate.ps1
```

#### Linux / macOS

```bash
python3 -m venv myvenv
source myvenv/bin/activate
```

## Install Dependencies

Install the required Python packages:

```bash
pip install flask tensorflow tensorflow-io librosa numpy scipy matplotlib reportlab soundfile werkzeug
```

> TensorFlow installation requirements can vary depending on the operating system, Python version, and hardware configuration. For production deployment, pin compatible package versions in a `requirements.txt` file.

## Database Initialization

Initialize the SQLite database before running the application:

```bash
python init_db.py
```

This prepares the database required for authentication and detection history.

## Run the Application

Start the Flask development server:

```bash
python app.py
```

The application will normally be available at:

```text
http://127.0.0.1:5000
```

Open the address in a browser and use the web interface to upload or record audio.

## Supported Audio Formats

The application accepts:

```text
WAV
MP3
FLAC
M4A
OGG
AAC
```

The maximum configured upload size is **50 MB**.

## Model

The repository contains the trained model required for inference:

```text
final_model.h5
ckpt.h5
```

The application is configured for audio sampled at **16 kHz** and uses spectrogram-based representations before passing the processed input to the trained model.

## Partial Spoof Detection

A key objective of SpectraGuard is detecting cases where only a portion of an otherwise genuine recording has been manipulated.

For example:

```text
Original Speech
│
├──────── Genuine ────────┤
│                          │
│      Spoofed Region     │
│       ███████████       │
│                          │
├──────── Genuine ─────────┤
```

Instead of producing only:

```text
Prediction: Fake
```

the system attempts to provide information such as:

```text
Overall Classification: Partial Spoof

Spoof Region:
00:02.10 ───── 00:03.05

Confidence:
87%
```

This segment-level interpretation is particularly useful for forensic analysis and explainability.

## Security

The application incorporates several security-related mechanisms, including:

- Password hashing using Werkzeug security utilities
- Secure filename handling for uploaded files
- File extension validation
- Upload size restrictions
- Parameterized SQLite queries
- Session-based authentication
- Environment-based Flask secret key configuration

For production deployment, additional protections such as HTTPS, secure cookie configuration, CSRF protection, production WSGI serving, and stronger deployment isolation should be considered.

## Limitations

The system should be considered a research/project prototype rather than a production-grade forensic authentication system.

Important limitations include:

- Detection performance depends on the training data and model generalization.
- Audio quality can affect detection accuracy.
- Performance may vary across different codecs, recording devices, speakers, languages, and synthesis methods.
- Segment-level localization may contain false positives or false negatives.
- Real-time inference performance depends on available CPU/GPU resources.
- The included H5 model requires a compatible TensorFlow/Keras environment.

## Future Improvements

Potential improvements include:

- Cross-dataset evaluation
- Improved domain generalization
- Real-time streaming inference optimization
- GPU-accelerated inference
- Transformer/Conformer architecture improvements
- Better partial-spoof boundary localization
- EER and ROC-based evaluation
- Additional anti-spoofing datasets
- Model quantization and optimization
- Docker-based deployment
- REST API integration
- Automated CI/CD testing
- Comprehensive unit and integration tests
- Dependency version pinning
- Model version management

## Research Context

Partial spoof detection is an important problem in modern speech security because an attacker does not necessarily need to synthesize an entire utterance.

A manipulated segment embedded inside genuine speech can potentially bypass systems that perform only utterance-level classification.

SpectraGuard therefore focuses on:

```text
Utterance-Level Detection
          +
Segment-Level Detection
          +
Spoof Localization
          +
Visual Explainability
```

The project explores the application of deep learning and temporal modeling techniques for identifying these localized audio manipulations.

## Project Goals

The primary goals of SpectraGuard are:

1. Detect synthetic or manipulated speech.
2. Distinguish between genuine, partially spoofed, and fully spoofed audio.
3. Localize suspicious regions within an audio recording.
4. Provide interpretable visualizations.
5. Support both uploaded audio and microphone-based analysis.
6. Maintain user-specific detection history.
7. Generate downloadable analysis reports.

## License

This project is distributed under the license included in the repository's `LICENSE` file.

## Author

**Devadeth B**

Computer Science & Engineering  
College of Engineering, Adoor  
APJ Abdul Kalam Technological University, Kerala

## Repository

[GitHub Repository](https://github.com/Devadeth-cmyk/partialspoof-audio-deepfake-detection-)

## Acknowledgements

This project builds upon research and publicly available resources in the fields of:

- Audio deepfake detection
- Automatic speaker verification anti-spoofing
- Partial spoof detection
- Speech signal processing
- Deep learning
- Transformer and Conformer architectures

Datasets and research resources should be cited appropriately when used for training, evaluation, or academic publication.

## ⭐ Project Status

**Active research and development project**

The application currently provides an integrated Flask-based interface for audio deepfake detection, segment-level analysis, visualization, user history, and PDF reporting. Further work is focused on improving model robustness, evaluation, deployment, and real-time performance.
