import os
import sqlite3
import re
import numpy as np
import tensorflow as tf
import tensorflow_io as tfio
import json
import secrets                        
from datetime import datetime
from contextlib import contextmanager   
from flask import Flask, render_template, request, redirect, session, url_for, flash, jsonify, send_file
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import io
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import librosa
import librosa.display
from scipy.io import wavfile
from scipy import signal
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_CENTER
import tempfile
import threading
import time

# =====================
# CONFIG
# =====================

app = Flask(__name__)


app.secret_key = os.environ.get('SECRET_KEY') or secrets.token_hex(32)

app.config['UPLOAD_FOLDER'] = "static/uploads"
app.config['AUDIO_FOLDER'] = "static/audio"
app.config['PLOT_FOLDER'] = "static/plots"
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'wav', 'mp3', 'flac', 'm4a', 'ogg', 'aac'}

# Create necessary directories
for folder in [app.config['UPLOAD_FOLDER'], app.config['AUDIO_FOLDER'], app.config['PLOT_FOLDER']]:
    os.makedirs(folder, exist_ok=True)

DATABASE = "database.db"

# AI Model Configuration - Optimized for Conformer
SAMPLE_RATE = 16000
DURATION = 3.5
AUDIO_LEN = int(SAMPLE_RATE * DURATION)
SPEC_TIME = 256
SPEC_FREQ = 128
SPEC_SHAPE = [SPEC_TIME, SPEC_FREQ]
N_FFT = 2048
FMIN = 20
FMAX = SAMPLE_RATE // 2
DETECTION_THRESHOLD = 0.45  
CONFIRMATION_THRESHOLD = 0.65 
THRESHOLD = 0.5  
MIN_SEGMENT_DURATION = 0.25
MAX_MERGE_GAP = 0.35

# =====================
# NEW FEATURE: Disk cleanup scheduler
# Prevents the uploads folder from filling up indefinitely.
# Runs every 6 hours and removes files older than 48 hours.
# =====================

def cleanup_old_uploads(max_age_hours=48):
    cutoff = time.time() - (max_age_hours * 3600)
    cleaned = 0
    for folder in [app.config['UPLOAD_FOLDER']]:
        for f in os.listdir(folder):
            path = os.path.join(folder, f)
            try:
                if os.path.isfile(path) and os.stat(path).st_mtime < cutoff:
                    os.remove(path)
                    cleaned += 1
            except Exception as e:
                print(f"Cleanup error for {path}: {e}")
    if cleaned:
        print(f"[Cleanup] Removed {cleaned} old upload files")


def start_cleanup_scheduler():
    def _loop():
        while True:
            time.sleep(6 * 3600)  # every 6 hours
            cleanup_old_uploads()
    t = threading.Thread(target=_loop, daemon=True)
    t.start()


# =====================
# UTILITY FUNCTIONS
# =====================

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


# SECURITY FIX 2: Database context manager.
# Guarantees commit on success, rollback on error, and connection
# close in all cases — prevents connection leaks under load.
@contextmanager
def get_db():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row  # enables named column access
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def validate_email(email):
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return re.match(pattern, email) is not None

def validate_phone(phone):
    pattern = r'^\+?1?\d{9,15}$'
    return re.match(pattern, phone) is not None

def save_detection_history(user_id, filename, prediction, confidence, details=None, plot_path=None):
    with get_db() as conn:
        cur = conn.execute("""
            INSERT INTO detection_history (user_id, filename, prediction, confidence, details, plot_path, created_at)
            VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        """, (user_id, filename, prediction, confidence,
              json.dumps(details) if details else None,
              plot_path))
        return cur.lastrowid

def get_user_history(user_id, limit=1000):
    with get_db() as conn:
        cur = conn.execute("""
            SELECT id, filename, prediction, confidence, details, plot_path, created_at 
            FROM detection_history 
            WHERE user_id = ? 
            ORDER BY created_at DESC
            LIMIT ?
        """, (user_id, limit))
        return cur.fetchall()

def get_detection_by_id(record_id):
    with get_db() as conn:
        cur = conn.execute("SELECT * FROM detection_history WHERE id = ?", (record_id,))
        return cur.fetchone()

# =====================
# ENHANCED AUDIO PROCESSING FUNCTIONS
# — ALL original Code 1 logic preserved exactly —
# =====================

def normalize(audio):
    """Normalize audio to zero mean and unit variance with numerical stability"""
    audio = tf.cast(audio, tf.float32)
    mean = tf.reduce_mean(audio)
    std = tf.math.reduce_std(audio)
    normalized = tf.math.divide_no_nan(audio - mean, std + 1e-8)
    return normalized

def trim_audio(audio, epsilon=0.1):
    """Trim silent parts from audio - MORE AGGRESSIVE for better spoof detection"""
    try:
        audio = tf.reshape(audio, [-1])
        audio_len = tf.shape(audio)[0]
        
        if audio_len < 100:
            return audio
        
        pos = tfio.audio.trim(audio, axis=0, epsilon=epsilon)
        
        if tf.size(pos) < 2:
            return audio
            
        start = tf.maximum(0, tf.cast(pos[0], tf.int32))
        end = tf.minimum(audio_len, tf.cast(pos[1], tf.int32))
        
        if end <= start or end - start < 100:
            return audio
            
        return audio[start:end]
    except:
        return audio

def crop_or_pad(audio, target_len):
    """Crop or pad audio to target length with proper handling"""
    audio = tf.reshape(audio, [-1])
    audio_len = tf.shape(audio)[0]

    if audio_len < target_len:
        diff = target_len - audio_len
        pad1 = diff // 2
        pad2 = diff - pad1
        audio = tf.pad(audio, [[pad1, pad2]], mode='CONSTANT')
    elif audio_len > target_len:
        diff = audio_len - target_len
        start = diff // 2
        audio = audio[start:start + target_len]

    return tf.reshape(audio, [target_len])

def audio_to_spec(audio):
    """Convert audio to mel-spectrogram (length-aware) - OPTIMIZED for Conformer"""
    audio = tf.reshape(audio, [-1])
    audio = tf.cast(audio, tf.float32)

    hop_len = tf.maximum(
        1,
        tf.cast(
            tf.math.floor(tf.shape(audio)[0] / SPEC_TIME),
            tf.int32
        )
    )

    spec = tfio.audio.spectrogram(
        audio,
        nfft=N_FFT,
        window=N_FFT,
        stride=hop_len,
    )

    mel = tfio.audio.melscale(
        spec,
        rate=SAMPLE_RATE,
        mels=SPEC_FREQ,
        fmin=FMIN,
        fmax=FMAX,
    )

    db = tfio.audio.dbscale(mel, top_db=80)

    db = db[:SPEC_TIME, :]
    db = tf.pad(
        db,
        [[0, SPEC_TIME - tf.shape(db)[0]], [0, 0]],
        mode="CONSTANT"
    )

    db = tf.reshape(db, SPEC_SHAPE)
    return db[..., tf.newaxis]

def preprocess_recorded_audio(audio_bytes):
    """
    CRITICAL FIX: Proper preprocessing for recorded audio
    """
    try:
        audio_np = np.frombuffer(audio_bytes, dtype=np.int16)
        audio_np = audio_np.astype(np.float32) / 32768.0
        sos = signal.butter(10, 80, 'hp', fs=SAMPLE_RATE, output='sos')
        audio_np = signal.sosfilt(sos, audio_np)
        if np.max(np.abs(audio_np)) > 0:
            audio_np = audio_np / (np.max(np.abs(audio_np)) + 1e-8)
        return audio_np
    except Exception as e:
        print(f"Error in preprocess_recorded_audio: {e}")
        return None

import subprocess

def convert_to_wav_if_needed(input_path):
    """
    Convert ANY audio format to clean 16kHz mono WAV using FFmpeg.
    """
    output_path = input_path.rsplit(".", 1)[0] + "_clean.wav"

    command = [
        "ffmpeg",
        "-y",
        "-i", input_path,
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "-f", "wav",
        output_path
    ]

    try:
        subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True
        )
        return output_path
    except Exception as e:
        print(f"FFmpeg conversion failed: {e}")
        return input_path


def load_audio_file(path, is_recording=False):
    """
    FIXED: Load audio WITHOUT destroying the signal
    — Original Code 1 logic preserved exactly —
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Audio file not found: {path}")

    try:
        print(f"\n{'='*60}")
        print(f"Loading audio from: {os.path.basename(path)}")
        print(f"Recording mode: {is_recording}")
        
        clean_path = convert_to_wav_if_needed(path)

        audio_np, sr = librosa.load(clean_path, sr=SAMPLE_RATE, mono=True)

        print(f"  Initial load:")
        print(f"    Shape: {audio_np.shape}")
        print(f"    Range: [{audio_np.min():.3f}, {audio_np.max():.3f}]")
        print(f"    RMS: {np.sqrt(np.mean(audio_np**2)):.6f}")
        
        if len(audio_np) == 0:
            raise ValueError("Audio file is empty")
        
        rms_initial = np.sqrt(np.mean(audio_np**2))
        if rms_initial < 0.001:
            print(f"  ⚠ Warning: Audio is very quiet (RMS: {rms_initial:.6f})")
            if np.max(np.abs(audio_np)) > 0:
                audio_np = audio_np / np.max(np.abs(audio_np))
                print(f"    Boosted to range: [{audio_np.min():.3f}, {audio_np.max():.3f}]")
        
        if is_recording:
            print(f"  🎤 Applying LIGHT recording preprocessing...")
            max_val = np.max(np.abs(audio_np))
            if max_val > 0:
                audio_np = audio_np / max_val
            print(f"    After normalization: [{audio_np.min():.3f}, {audio_np.max():.3f}]")
            print(f"    RMS: {np.sqrt(np.mean(audio_np**2)):.6f}")
        else:
            max_val = np.max(np.abs(audio_np))
            if max_val > 0:
                audio_np = audio_np / max_val
    
        audio = tf.convert_to_tensor(audio_np, dtype=tf.float32)
        
        if is_recording:
            epsilon = 0.01  
            print(f"  Trimming with epsilon={epsilon}...")
            audio_trimmed = trim_audio(audio, epsilon=epsilon)
            if tf.size(audio_trimmed) < len(audio_np) * 0.3:
                print(f"  ⚠ Trimming removed too much ({tf.size(audio_trimmed)} samples), using original")
                audio = audio  
            else:
                audio = audio_trimmed
                print(f"    Trimmed to {tf.size(audio).numpy()} samples")
        else:
            epsilon = 0.1
            audio = trim_audio(audio, epsilon=epsilon)
        
        audio_np_final = audio.numpy()
        rms_final = np.sqrt(np.mean(audio_np_final**2))
        
        print(f"  Final audio:")
        print(f"    Length: {len(audio_np_final)/SAMPLE_RATE:.2f}s")
        print(f"    Range: [{audio_np_final.min():.3f}, {audio_np_final.max():.3f}]")
        print(f"    RMS: {rms_final:.6f}")
        
        if rms_final < 0.01:
            print(f"  ERROR: Final audio RMS too low ({rms_final:.6f})")
            raise ValueError("Audio signal too weak after preprocessing")
        
        print(f"{'='*60}\n")
        
        preview_audio = crop_or_pad(audio, AUDIO_LEN)
        preview_spec = audio_to_spec(preview_audio)

        return preview_spec, audio.numpy()
        
    except Exception as e:
        print(f"Error loading audio file: {e}")
        import traceback
        traceback.print_exc()
        raise


# =====================
# ENHANCED VISUALIZATION FUNCTIONS
# — Original Code 1 logic preserved exactly —
# =====================

def create_analysis_plots(
    audio,
    spectrogram,
    prediction,
    filename,
    save_path=None,
    spoof_segments=None,
    all_window_scores=None
):
    if spoof_segments is None:
        spoof_segments = []
    if all_window_scores is None:
        all_window_scores = []

    spec_np = np.squeeze(
        spectrogram.numpy() if hasattr(spectrogram, "numpy") else spectrogram
    )

    fig = plt.figure(figsize=(22, 18))
    fig.patch.set_facecolor("#f8f9fa")

    has_spoof = len(spoof_segments) > 0
    is_partial_spoof = False

    audio_duration = len(audio) / SAMPLE_RATE
    spoof_coverage = sum(
        seg["end"] - seg["start"] for seg in spoof_segments
    )

    if has_spoof and spoof_coverage < 0.8 * audio_duration:
        is_partial_spoof = True

    if has_spoof:
        if is_partial_spoof:
            label = "PARTIAL_SPOOF"
            primary_color = "#ff6b6b"
            secondary_color = "#ffe5e5"
        else:
            label = "FAKE"
            primary_color = "#dc3545"
            secondary_color = "#f8d7da"

        confidence = prediction
        cmap = "Reds"
        detection_type = "SEGMENT-WISE SPOOF DETECTION"
    else:
        label = "REAL"
        confidence = 1.0 - prediction
        primary_color = "#28a745"
        secondary_color = "#d4edda"
        cmap = "Greens"
        detection_type = "REAL AUDIO DETECTION"

    ax_title = fig.add_subplot(5, 4, (1, 2))
    ax_title.axis("off")

    num_segments = len(spoof_segments)
    coverage_pct = (spoof_coverage / audio_duration * 100) if audio_duration > 0 else 0

    title_text = f"""
🎵 VOICE AUTHENTICITY ANALYSIS
──────────────────────────────────────────────────────────
📄 File: {os.path.basename(filename)}
🔍 Detection: {detection_type}
📊 Classification: {label}
🎯 Confidence: {confidence*100:.1f}%
⚖️ Spoof Probability: {prediction:.4f}
📈 Detection Threshold: {DETECTION_THRESHOLD}
🔬 Confirmation Threshold: {CONFIRMATION_THRESHOLD}
{'🚨 Spoof Segments Detected: ' + str(num_segments) if has_spoof else '✅ No Spoofing Detected'}
{'📏 Spoof Coverage: ' + f'{coverage_pct:.1f}%' if has_spoof else ''}
"""

    ax_title.text(
        0.5, 0.5, title_text,
        ha="center", va="center", fontsize=11,
        bbox=dict(boxstyle="round,pad=1.2", facecolor=secondary_color,
                  edgecolor=primary_color, linewidth=3),
        fontweight="bold", family="monospace",
    )

    ax_wave = fig.add_subplot(5, 2, 3)
    time = np.linspace(0, audio_duration, len(audio))
    ax_wave.plot(time, audio, color="black", linewidth=0.8, alpha=0.7)

    for i, seg in enumerate(spoof_segments):
        alpha = min(0.5, 0.25 + seg.get('confidence', 0.5) * 0.25)
        ax_wave.axvspan(seg["start"], seg["end"], color="#dc3545", alpha=alpha,
                        label="Spoofed Segment" if i == 0 else None)
        mid_time = (seg["start"] + seg["end"]) / 2
        ax_wave.text(mid_time, np.max(audio) * 0.9, f"{seg['score']:.2f}",
                     ha='center', fontsize=8,
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

    ax_wave.set_title("📈 Audio Waveform with Detected Spoof Regions (XAI)", fontweight='bold')
    ax_wave.set_xlabel("Time (seconds)")
    ax_wave.set_ylabel("Amplitude")
    ax_wave.grid(True, alpha=0.3, linestyle='--')
    if has_spoof:
        ax_wave.legend(loc='upper right')

    ax_spec = fig.add_subplot(5, 2, 4)
    im = ax_spec.imshow(spec_np.T, aspect="auto", origin="lower", cmap=cmap, interpolation="bilinear")
    ax_spec.set_title("🎵 Mel-Spectrogram", fontweight='bold')
    ax_spec.set_xlabel("Time Frames")
    ax_spec.set_ylabel("Mel Bins")
    cbar = plt.colorbar(im, ax=ax_spec, fraction=0.046, pad=0.04)
    cbar.set_label('dB', rotation=270, labelpad=15)

    ax_mfcc = fig.add_subplot(5, 2, 5)
    mfccs = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=13)
    librosa.display.specshow(mfccs, x_axis="time", ax=ax_mfcc, cmap="coolwarm")
    ax_mfcc.set_title("🎼 MFCC Features (13 coefficients)", fontweight='bold')
    plt.colorbar(ax_mfcc.collections[0], ax=ax_mfcc)

    ax_timeline = fig.add_subplot(5, 2, 6)

    if all_window_scores and len(all_window_scores) > 0:
        times = [score['time'] for score in all_window_scores]
        scores = [score['score'] for score in all_window_scores]
        
        ax_timeline.plot(times, scores, color="#dc3545", linewidth=2.5,
                         label="Spoof Probability", marker='o', markersize=4, alpha=0.8)
        
        if len(scores) > 3:
            scores_array = np.array(scores)
            window = min(5, len(scores) // 3)
            if window > 1:
                smoothed = np.convolve(scores_array, np.ones(window)/window, mode='valid')
                smooth_times = times[window//2:len(smoothed)+window//2]
                ax_timeline.plot(smooth_times, smoothed, color="#ff9999", linewidth=2,
                                 linestyle='--', label="Smoothed Trend", alpha=0.6)

        ax_timeline.axhline(y=DETECTION_THRESHOLD, color="#ffc107", linestyle="--", linewidth=2,
                            label=f"Detection Threshold ({DETECTION_THRESHOLD})", alpha=0.8)
        ax_timeline.axhline(y=CONFIRMATION_THRESHOLD, color="black", linestyle="--", linewidth=2,
                            label=f"Confirmation Threshold ({CONFIRMATION_THRESHOLD})", alpha=0.8)

        ax_timeline.fill_between(times, scores, CONFIRMATION_THRESHOLD,
                                 where=np.array(scores) > CONFIRMATION_THRESHOLD,
                                 color="#dc3545", alpha=0.3, label="High Confidence Spoof")
        ax_timeline.fill_between(times, scores, DETECTION_THRESHOLD,
                                 where=(np.array(scores) > DETECTION_THRESHOLD) & (np.array(scores) <= CONFIRMATION_THRESHOLD),
                                 color="#ffc107", alpha=0.2, label="Potential Spoof")
    else:
        ax_timeline.text(0.5, 0.5, "✅ No Spoof Detected\n(All windows below threshold)",
                         ha="center", va="center", fontsize=13, fontweight='bold',
                         transform=ax_timeline.transAxes,
                         bbox=dict(boxstyle='round,pad=1', facecolor='#d4edda', alpha=0.8))

    ax_timeline.set_title("🧠 Continuous Spoof Probability Over Time (Enhanced XAI)", fontweight='bold')
    ax_timeline.set_xlabel("Time (seconds)")
    ax_timeline.set_ylabel("Spoof Probability")
    ax_timeline.set_ylim(-0.05, 1.05)
    ax_timeline.grid(True, alpha=0.3, linestyle='--')
    ax_timeline.legend(loc='upper right', fontsize=8)

    ax_spectral = fig.add_subplot(5, 2, 7)
    spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=SAMPLE_RATE)[0]
    spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=SAMPLE_RATE)[0]
    frames = range(len(spectral_centroids))
    t = librosa.frames_to_time(frames, sr=SAMPLE_RATE)
    ax_spectral.plot(t, spectral_centroids, color='blue', linewidth=1.5, label='Spectral Centroid', alpha=0.7)
    ax_spectral_twin = ax_spectral.twinx()
    ax_spectral_twin.plot(t, spectral_rolloff, color='red', linewidth=1.5, label='Spectral Rolloff', alpha=0.7)
    ax_spectral.set_title("📊 Spectral Features Analysis", fontweight='bold')
    ax_spectral.set_xlabel("Time (seconds)")
    ax_spectral.set_ylabel("Centroid (Hz)", color='blue')
    ax_spectral_twin.set_ylabel("Rolloff (Hz)", color='red')
    ax_spectral.legend(loc='upper left', fontsize=8)
    ax_spectral_twin.legend(loc='upper right', fontsize=8)
    ax_spectral.grid(True, alpha=0.3, linestyle='--')

    ax_prob = fig.add_subplot(5, 2, 8)
    categories = ["REAL", "FAKE"]
    probabilities = [1 - prediction, prediction]
    colors_bar = ["#28a745", "#dc3545"]

    bars = ax_prob.bar(categories, probabilities, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=2)
    ax_prob.axhline(y=THRESHOLD, color="black", linestyle="--", linewidth=2,
                    label=f"Display Threshold ({THRESHOLD})")
    ax_prob.set_ylim(0, 1.1)
    ax_prob.set_title("⚖️ Classification Probabilities", fontweight='bold')
    ax_prob.set_ylabel("Probability")
    ax_prob.legend()
    ax_prob.grid(True, alpha=0.2, axis='y', linestyle='--')

    for bar, prob in zip(bars, probabilities):
        ax_prob.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                     f"{prob*100:.1f}%", ha="center", fontweight="bold", fontsize=12)

    ax_stats = fig.add_subplot(5, 4, (17, 18))
    ax_stats.axis("off")
    
    if spoof_segments:
        stats_text = "📈 SPOOF SEGMENT STATISTICS\n" + "─" * 40 + "\n"
        stats_text += f"Total Segments: {len(spoof_segments)}\n"
        stats_text += f"Total Spoof Duration: {spoof_coverage:.2f}s\n"
        stats_text += f"Coverage: {coverage_pct:.1f}% of audio\n"
        stats_text += f"Average Segment: {spoof_coverage/len(spoof_segments):.2f}s\n"
        stats_text += f"Max Score: {max(seg['score'] for seg in spoof_segments):.3f}\n"
        stats_text += f"Avg Confidence: {np.mean([seg.get('confidence', 0.5) for seg in spoof_segments]):.3f}\n"
        bg_color = "#ffe5e5"
        edge_color = "#dc3545"
    else:
        stats_text = "✅ AUTHENTICITY VERIFIED\n" + "─" * 40 + "\n"
        stats_text += "No spoofed segments detected\n"
        stats_text += f"Audio Duration: {audio_duration:.2f}s\n"
        stats_text += f"Confidence: {confidence*100:.1f}%\n"
        stats_text += "Classification: GENUINE\n"
        bg_color = "#d4edda"
        edge_color = "#28a745"
    
    ax_stats.text(0.5, 0.5, stats_text,
                  ha="center", va="center", fontsize=10,
                  bbox=dict(boxstyle="round,pad=0.8", facecolor=bg_color,
                            edgecolor=edge_color, linewidth=2),
                  fontweight="bold", family="monospace")

    ax_summary = fig.add_subplot(5, 4, (19, 20))
    ax_summary.axis("off")
    model_info = f"""
🤖 MODEL INFORMATION
──────────────────────────
Sample Rate: {SAMPLE_RATE} Hz
Window Duration: {DURATION}s
Spectrogram: {SPEC_TIME}x{SPEC_FREQ}
Detection Mode: Sliding Window
Analysis Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
"""
    ax_summary.text(0.5, 0.5, model_info,
                    ha="center", va="center", fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.8", facecolor="#e3f2fd",
                              edgecolor="#2196f3", linewidth=2),
                    fontweight="bold", family="monospace")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor='#f8f9fa')

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor='#f8f9fa')
    buf.seek(0)

    plot_base64 = base64.b64encode(buf.read()).decode("utf-8")
    plt.close()

    return plot_base64


# =====================
# AI MODEL FUNCTIONS
# — Original Code 1 logic preserved exactly —
# =====================

def build_conformer_model():
    try:
        import audio_classification_models as acm
        
        print("Building  model...")
        
        try:
            from audio_classification_models import ConformerEncoder
            backbone = ConformerEncoder()
            print("✓ ConformerEncoder loaded")
        except:
            print("⚠ audio_classification_models not available, using fallback CNN")
            inp = tf.keras.layers.Input(shape=(*SPEC_SHAPE, 1))
            x = tf.keras.layers.Conv2D(32, (3, 3), activation='relu')(inp)
            x = tf.keras.layers.MaxPooling2D((2, 2))(x)
            x = tf.keras.layers.Conv2D(64, (3, 3), activation='relu')(x)
            x = tf.keras.layers.MaxPooling2D((2, 2))(x)
            x = tf.keras.layers.Flatten()(x)
            x = tf.keras.layers.Dense(128, activation='relu')(x)
            x = tf.keras.layers.Dropout(0.5)(x)
            out = tf.keras.layers.Dense(1, activation='sigmoid')(x)
            
            model = tf.keras.Model(inp, out)
            
            try:
                model.load_weights('final_model.h5')
                print("✓ Loaded fallback model weights")
            except:
                print("⚠ No weights found for fallback model")
            
            return model
        
        inp = tf.keras.layers.Input(shape=(*SPEC_SHAPE, 1))
        x = backbone(inp)
        
        try:
            import audio_classification_models.utils as acm_utils
            URL = "https://github.com/awsaf49/audio_classification_models/releases/download/v1.0.8/conformer-encoder.h5"
            acm_utils.weights.load_pretrain(backbone, url=URL)
            print("✓ Loaded pretrained Conformer weights")
        except:
            print("⚠ Could not load pretrained weights, using random initialization")
        
        x = tf.keras.layers.GlobalAveragePooling1D()(x)
        out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
        
        model = tf.keras.Model(inp, out)
        
        try:
            model.load_weights('final_model.h5')
            print("✓ Loaded fine-tuned ASVspoof weights from final_model.h5")
        except:
            print("⚠ final_model.h5 not found, using base Conformer")
        
        print("✓ Conformer model ready")
        return model
        
    except ImportError as e:
        print(f"⚠ Import error: {e}")
        print("Creating mock model for demo purposes")
        
        class MockModel:
            def predict(self, x, verbose=0):
                batch_size = x.shape[0]
                np.random.seed(hash(str(x.shape)) % 10000)
                base = np.random.beta(2, 5, size=(batch_size, 1))
                return base
        
        return MockModel()

# Initialize model
print("=" * 70)
print("Initializing Conformer Model...")
print("=" * 70)
model = build_conformer_model()
print("=" * 70)


def predict_audio(file_path, is_recording=False):
    """
    FULLY FIXED: Enhanced partial spoof detection
    — Original Code 1 logic preserved exactly —
    """
    try:
        print(f"\n{'='*60}")
        print(f"Processing: {os.path.basename(file_path)}")
        print(f"Mode: {'🎤 RECORDING' if is_recording else '📁 FILE UPLOAD'}")
        print(f"{'='*60}")
        
        spec_full, raw_audio = load_audio_file(file_path, is_recording=is_recording)
        audio_len_sec = len(raw_audio) / SAMPLE_RATE
        
        print(f"Audio duration: {audio_len_sec:.2f}s")
        print(f"Audio shape: {raw_audio.shape}")
        print(f"Audio range: [{raw_audio.min():.3f}, {raw_audio.max():.3f}]")
        print(f"Audio RMS: {np.sqrt(np.mean(raw_audio**2)):.6f}")
        
        if audio_len_sec < 1.5:
            print("⚠ Audio too short, using single prediction")
            X = tf.expand_dims(spec_full, axis=0)
            score = float(model.predict(X, verbose=0)[0][0])
            print(f"Single prediction score: {score:.4f}")
            return score, raw_audio, spec_full, False, [], [{'time': 0, 'score': score}]

        if is_recording:
            DET_THRESH = 0.25
            CONF_THRESH = 0.40
            MIN_DUR = 0.15
            print("\n🎤 RECORDING MODE - Using sensitive thresholds:")
        else:
            DET_THRESH = DETECTION_THRESHOLD
            CONF_THRESH = CONFIRMATION_THRESHOLD
            MIN_DUR = MIN_SEGMENT_DURATION
            print("\n📁 FILE UPLOAD MODE - Using standard thresholds:")
        
        print(f"  Detection threshold: {DET_THRESH}")
        print(f"  Confirmation threshold: {CONF_THRESH}")
        print(f"  Min segment duration: {MIN_DUR}s")
        
        if is_recording:
            window_configs = [
                {"size": 0.5, "hop": 0.15},
                {"size": 0.7, "hop": 0.20},
                {"size": 1.0, "hop": 0.30},
            ]
        else:
            window_configs = [
                {"size": 0.7, "hop": 0.20},
                {"size": 1.0, "hop": 0.30},
                {"size": 1.5, "hop": 0.45},
            ]
        
        all_detections = []
        all_window_scores = []
        
        print(f"\nRunning multi-scale detection...")
        
        for config_idx, config in enumerate(window_configs):
            WINDOW_SEC = config["size"]
            HOP_SEC = config["hop"]
            window_len = int(WINDOW_SEC * SAMPLE_RATE)
            hop_len = int(HOP_SEC * SAMPLE_RATE)
            
            if window_len > len(raw_audio) * 0.95:
                continue
            
            max_windows = 50 if is_recording else 40
            num_windows = (len(raw_audio) - window_len) // hop_len + 1
            
            if num_windows > max_windows:
                hop_len = max(hop_len, (len(raw_audio) - window_len) // max_windows)
                num_windows = (len(raw_audio) - window_len) // hop_len + 1
            
            print(f"  Window {config_idx+1}: {WINDOW_SEC}s, hop {HOP_SEC}s, {num_windows} windows")
            
            for start in range(0, len(raw_audio) - window_len + 1, hop_len):
                end = start + window_len
                segment = raw_audio[start:end]
                segment_tf = tf.convert_to_tensor(segment, dtype=tf.float32)
                segment_tf = normalize(segment_tf)
                segment_tf = crop_or_pad(segment_tf, AUDIO_LEN)
                spec = audio_to_spec(segment_tf)
                X = tf.expand_dims(spec, axis=0)
                score = float(model.predict(X, verbose=0)[0][0])
                time_pos = (start + end) / 2 / SAMPLE_RATE
                
                all_window_scores.append({
                    'time': time_pos,
                    'score': score,
                    'start': start / SAMPLE_RATE,
                    'end': end / SAMPLE_RATE
                })
                
                if score > DET_THRESH:
                    confidence = min(1.0, (score - DET_THRESH) / (1 - DET_THRESH))
                    all_detections.append({
                        "start": start / SAMPLE_RATE,
                        "end": end / SAMPLE_RATE,
                        "score": score,
                        "window_size": WINDOW_SEC,
                        "confidence": confidence
                    })
        
        print(f"\nTotal windows analyzed: {len(all_window_scores)}")
        print(f"Detections above threshold ({DET_THRESH}): {len(all_detections)}")
        
        if all_window_scores:
            scores = [w['score'] for w in all_window_scores]
            print(f"\nWindow score statistics:")
            print(f"  Min: {min(scores):.4f}")
            print(f"  Max: {max(scores):.4f}")
            print(f"  Mean: {np.mean(scores):.4f}")
            print(f"  Median: {np.median(scores):.4f}")
            print(f"  95th percentile: {np.percentile(scores, 95):.4f}")
        
        spoof_segments = []
        
        if all_detections:
            all_detections.sort(key=lambda x: x["start"])
            
            print(f"\nMerging overlapping segments...")
            
            current_segment = all_detections[0].copy()
            merged_count = 0
            
            for detection in all_detections[1:]:
                if detection["start"] <= current_segment["end"] + MAX_MERGE_GAP:
                    current_segment["end"] = max(current_segment["end"], detection["end"])
                    current_segment["score"] = max(current_segment["score"], detection["score"])
                    current_segment["confidence"] = max(current_segment["confidence"], detection["confidence"])
                    merged_count += 1
                else:
                    segment_duration = current_segment["end"] - current_segment["start"]
                    if (segment_duration >= MIN_DUR and 
                        current_segment["score"] > CONF_THRESH):
                        spoof_segments.append({
                            "start": round(current_segment["start"], 3),
                            "end": round(current_segment["end"], 3),
                            "score": round(current_segment["score"], 4),
                            "confidence": round(current_segment["confidence"], 3),
                            "duration": round(segment_duration, 3)
                        })
                    current_segment = detection.copy()
            
            segment_duration = current_segment["end"] - current_segment["start"]
            if (segment_duration >= MIN_DUR and 
                current_segment["score"] > CONF_THRESH):
                spoof_segments.append({
                    "start": round(current_segment["start"], 3),
                    "end": round(current_segment["end"], 3),
                    "score": round(current_segment["score"], 4),
                    "confidence": round(current_segment["confidence"], 3),
                    "duration": round(segment_duration, 3)
                })
            
            print(f"Merged {merged_count} overlapping detections")
            print(f"Final confirmed segments: {len(spoof_segments)}")
            
            if spoof_segments:
                print("\nDetected spoof segments:")
                for i, seg in enumerate(spoof_segments, 1):
                    print(f"  {i}. {seg['start']:.2f}s - {seg['end']:.2f}s | Score: {seg['score']:.4f} | Conf: {seg['confidence']:.3f}")
        
        if spoof_segments:
            spoof_coverage = sum(seg["duration"] for seg in spoof_segments)
            spoof_pct = spoof_coverage / audio_len_sec
            max_segment_score = max(seg["score"] for seg in spoof_segments)
            
            if is_recording:
                if spoof_pct > 0.3:
                    final_score = min(0.95, max_segment_score * 1.1)
                else:
                    final_score = max_segment_score
                print(f"\n✅ RECORDING - Spoof detected:")
                print(f"  Coverage: {spoof_pct*100:.1f}%")
                print(f"  Max segment score: {max_segment_score:.4f}")
                print(f"  Final score (max-based): {final_score:.4f}")
            else:
                total_weight = sum(seg["duration"] * seg["confidence"] for seg in spoof_segments)
                weighted_score = sum(seg["score"] * seg["duration"] * seg["confidence"] 
                                   for seg in spoof_segments)
                if total_weight > 0:
                    final_score = weighted_score / total_weight
                else:
                    final_score = max_segment_score
                if 0.15 < spoof_pct < 0.85:
                    final_score = min(0.95, final_score * 1.08)
                print(f"\n✅ FILE UPLOAD - Spoof detected:")
                print(f"  Coverage: {spoof_pct*100:.1f}%")
                print(f"  Max segment score: {max_segment_score:.4f}")
                print(f"  Weighted average: {weighted_score/total_weight if total_weight > 0 else 0:.4f}")
                print(f"  Final score (weighted): {final_score:.4f}")
            
        elif all_window_scores:
            scores = [s['score'] for s in all_window_scores]
            high_scores = [s for s in scores if s > DET_THRESH]
            
            if high_scores:
                if is_recording:
                    final_score = max(high_scores)
                    print(f"\n⚠ RECORDING - No confirmed segments, but high scores detected:")
                    print(f"  Max high score: {final_score:.4f}")
                else:
                    final_score = np.percentile(high_scores, 80)
                    print(f"\n⚠ FILE UPLOAD - No confirmed segments:")
                    print(f"  80th percentile of high scores: {final_score:.4f}")
            else:
                final_score = np.percentile(scores, 95)
                print(f"\n✅ No spoofs detected:")
                print(f"  95th percentile: {final_score:.4f}")
        else:
            final_score = 0.0
            print(f"\n✅ No detections, score: {final_score:.4f}")
        
        is_partial_spoof = False
        
        if spoof_segments:
            total_spoof_duration = sum(seg["duration"] for seg in spoof_segments)
            spoof_percentage = total_spoof_duration / audio_len_sec
            
            if spoof_percentage > 0.85:
                is_partial_spoof = False
            elif spoof_percentage > 0.12:
                if len(spoof_segments) > 1:
                    is_partial_spoof = True
                elif spoof_percentage < 0.65:
                    is_partial_spoof = True
            else:
                is_partial_spoof = len(spoof_segments) > 2
            
            print(f"  Classification: {'PARTIAL_SPOOF' if is_partial_spoof else 'FULL_SPOOF'}")
        
        if np.max(np.abs(raw_audio)) > 0:
            raw_audio = raw_audio / (np.max(np.abs(raw_audio)) + 1e-8)
        
        print(f"{'='*60}\n")
        
        return (
            float(final_score),
            raw_audio,
            spec_full,
            is_partial_spoof,
            spoof_segments,
            all_window_scores
        )
        
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        import traceback
        traceback.print_exc()
        audio = np.random.randn(AUDIO_LEN) * 0.01
        spec = np.random.randn(*SPEC_SHAPE, 1)
        return 0.5, audio, spec, False, [], []


# =====================
# DATABASE INITIALIZATION
# =====================

def init_db():
    """Initialize the database with required tables"""
    with get_db() as conn:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                username TEXT UNIQUE NOT NULL,
                phone TEXT,
                password TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        conn.execute('''
            CREATE TABLE IF NOT EXISTS detection_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                details TEXT,
                plot_path TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''')
        # Safe migrations — silently skip if columns already exist
        for col_def in [
            "ALTER TABLE detection_history ADD COLUMN details TEXT",
            "ALTER TABLE detection_history ADD COLUMN plot_path TEXT",
        ]:
            try:
                conn.execute(col_def)
            except Exception:
                pass

# =====================
# ROUTES
# =====================

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        email = request.form.get("email", "").strip()
        username = request.form.get("username", "").strip()
        phone = request.form.get("phone", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")
        
        errors = []
        
        if not validate_email(email):
            errors.append("Invalid email address")
        if not username or len(username) < 3:
            errors.append("Username must be at least 3 characters")
        if phone and not validate_phone(phone):
            errors.append("Invalid phone number format")
        if len(password) < 8:
            errors.append("Password must be at least 8 characters")
        elif not any(char.isdigit() for char in password):
            errors.append("Password must contain at least one number")
        elif not any(char.isupper() for char in password):
            errors.append("Password must contain at least one uppercase letter")
        if password != confirm_password:
            errors.append("Passwords do not match")
        
        if errors:
            return render_template("register.html", errors=errors, 
                                 email=email, username=username, phone=phone)
        
        with get_db() as conn:
            existing = conn.execute(
                "SELECT id FROM users WHERE email = ? OR username = ?", (email, username)
            ).fetchone()
            if existing:
                return render_template("register.html",
                                     errors=["Email or username already exists"],
                                     email=email, username=username, phone=phone)
            conn.execute(
                "INSERT INTO users (email, username, phone, password) VALUES (?, ?, ?, ?)",
                (email, username, phone, generate_password_hash(password))
            )
        
        flash("Registration successful! Please login.", "success")
        return redirect("/login")
    
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if "user" in session:
        return redirect("/dashboard")
    
    if request.method == "POST":
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        remember = request.form.get("remember")
        
        with get_db() as conn:
            user = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        
        if user and check_password_hash(user['password'], password):
            session["user"] = user['username']
            session["user_id"] = user['id']
            session["email"] = user['email']
            if remember:
                session.permanent = True
            flash("Login successful!", "success")
            return redirect("/dashboard")
        
        return render_template("login.html", 
                             error="Invalid email or password",
                             email=email)
    
    return render_template("login.html")


def create_pdf_report(record, details, plot_path):
    """
    Generate comprehensive PDF report.
    Uses named column access (sqlite3.Row) — no fragile integer indices.
    """
    try:
        pdf_file = tempfile.NamedTemporaryFile(delete=False, suffix='.pdf')
        pdf_path = pdf_file.name
        pdf_file.close()
        
        doc = SimpleDocTemplate(
            pdf_path,
            pagesize=A4,
            rightMargin=40, leftMargin=40, topMargin=60, bottomMargin=40
        )
        doc.title = "Voice Authenticity Analysis Report"
        elements = []
        styles = getSampleStyleSheet()
        
        title_style = ParagraphStyle(
            'CustomTitle', parent=styles['Heading1'],
            fontSize=24, textColor=colors.HexColor('#2c3e50'),
            spaceAfter=30, alignment=TA_CENTER, fontName='Helvetica-Bold'
        )
        heading_style = ParagraphStyle(
            'CustomHeading', parent=styles['Heading2'],
            fontSize=16, textColor=colors.HexColor('#34495e'),
            spaceAfter=12, spaceBefore=12, fontName='Helvetica-Bold'
        )
        normal_style = ParagraphStyle(
            'CustomNormal', parent=styles['Normal'],
            fontSize=10, textColor=colors.HexColor('#2c3e50'), spaceAfter=6
        )

        # SECURITY FIX 3: Named column access — robust against schema changes
        record_id   = record['id']
        filename    = record['filename']
        prediction  = record['prediction']
        confidence  = float(record['confidence']) if record['confidence'] else 0.0
        created_at  = record['created_at']
        details_raw = record['details']
        plot_filename = record['plot_path']

        print(f"\n=== PDF Report: ID={record_id} pred={prediction} conf={confidence:.1f}% ===")

        # Parse details
        if details_raw and isinstance(details_raw, str):
            try:
                details = json.loads(details_raw)
            except Exception:
                details = {}
        elif isinstance(details_raw, dict):
            details = details_raw
        else:
            details = {}

        actual_plot_filename = plot_filename or (plot_path if plot_path and not str(plot_path).startswith('{') else None)

        audio_features = details.get('audio_features', {})
        pred_details   = details.get('prediction_details', {})

        duration           = audio_features.get('duration', 0.0)
        sample_rate        = audio_features.get('sample_rate', 16000)
        rms_energy         = audio_features.get('rms_energy', 0.0)
        spectral_centroid  = audio_features.get('spectral_centroid', 0.0)
        zero_crossing_rate = audio_features.get('zero_crossing_rate', 0.0)
        channels           = audio_features.get('channels', 1)
        recording_source   = audio_features.get('recording_source', 'Uploaded File')

        pred_color = (colors.HexColor('#dc3545')
                      if prediction in ("FAKE", "PARTIAL_SPOOF")
                      else colors.HexColor('#28a745'))

        elements.append(Paragraph("🎵 SpectraGuard", title_style))
        elements.append(Paragraph("Voice Authenticity Analysis Report", heading_style))
        elements.append(Spacer(1, 20))

        summary_data = [
            ['Classification:', prediction],
            ['Confidence:', f"{confidence:.1f}%"],
            ['File:', filename],
            ['Analysis Date:', created_at],
            ['Report ID:', f"#{record_id}"]
        ]
        summary_table = Table(summary_data, colWidths=[2*inch, 4*inch])
        summary_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f8f9fa')),
            ('TEXTCOLOR', (0, 0), (0, -1), colors.HexColor('#495057')),
            ('TEXTCOLOR', (1, 0), (1, 0), pred_color),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTNAME', (1, 0), (1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 11),
            ('PADDING', (0, 0), (-1, -1), 12),
            ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#dee2e6'))
        ]))
        elements.append(summary_table)
        elements.append(Spacer(1, 30))

        elements.append(Paragraph("Detection Analysis", heading_style))
        detection_data = [
            ['Detection Method:', pred_details.get('detection_method', 'Segment-wise Analysis')],
            ['Raw Score:', f"{pred_details.get('raw_score', 0):.4f}"],
            ['Detection Threshold:', f"{pred_details.get('detection_threshold', 0.35):.2f}"],
            ['Confirmation Threshold:', f"{pred_details.get('confirmation_threshold', 0.55):.2f}"],
        ]
        if pred_details.get('is_partial_spoof'):
            detection_data.append(['Spoof Type:', 'PARTIAL SPOOF DETECTED'])
        if pred_details.get('spoof_segments'):
            segments = pred_details['spoof_segments']
            detection_data.append(['Spoof Segments:', f"{len(segments)} segments detected"])
            total_duration = sum(seg.get('duration', 0) for seg in segments)
            detection_data.append(['Total Spoof Duration:', f"{total_duration:.2f}s"])

        detection_table = Table(detection_data, colWidths=[2.5*inch, 3.5*inch])
        detection_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.white),
            ('TEXTCOLOR', (0, 0), (0, -1), colors.HexColor('#495057')),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('PADDING', (0, 0), (-1, -1), 10),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#dee2e6'))
        ]))
        elements.append(detection_table)
        elements.append(Spacer(1, 20))

        elements.append(Paragraph("Audio Features", heading_style))
        features_data = [
            ['Duration:', f"{duration:.2f} seconds" if duration > 0 else "N/A"],
            ['Sample Rate:', f"{sample_rate} Hz"],
            ['Channels:', str(channels)],
            ['RMS Energy:', f"{rms_energy:.6f}" if rms_energy > 0 else "N/A"],
        ]
        if spectral_centroid and spectral_centroid > 0:
            features_data.append(['Spectral Centroid:', f"{spectral_centroid:.2f} Hz"])
        if zero_crossing_rate and zero_crossing_rate > 0:
            features_data.append(['Zero Crossing Rate:', f"{zero_crossing_rate:.6f}"])
        if recording_source:
            features_data.append(['Source:', recording_source])

        features_table = Table(features_data, colWidths=[2.5*inch, 3.5*inch])
        features_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.white),
            ('TEXTCOLOR', (0, 0), (0, -1), colors.HexColor('#495057')),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('PADDING', (0, 0), (-1, -1), 10),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#dee2e6'))
        ]))
        elements.append(features_table)
        elements.append(Spacer(1, 20))

        if pred_details.get('spoof_segments') and len(pred_details['spoof_segments']) > 0:
            elements.append(Paragraph("Detected Spoof Segments", heading_style))
            elements.append(Spacer(1, 10))
            segments = pred_details['spoof_segments']
            seg_data = [['#', 'Start Time', 'End Time', 'Duration', 'Score', 'Confidence']]
            for idx, seg in enumerate(segments, 1):
                seg_data.append([
                    str(idx),
                    f"{seg.get('start', 0):.3f}s",
                    f"{seg.get('end', 0):.3f}s",
                    f"{seg.get('duration', 0):.3f}s",
                    f"{seg.get('score', 0):.4f}",
                    f"{seg.get('confidence', 0):.3f}"
                ])
            seg_table = Table(seg_data, colWidths=[0.4*inch, 1*inch, 1*inch, 1*inch, 1*inch, 1*inch])
            seg_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#343a40')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 10),
                ('FONTSIZE', (0, 1), (-1, -1), 9),
                ('BACKGROUND', (0, 1), (-1, -1), colors.white),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#dee2e6')),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f8f9fa')])
            ]))
            elements.append(seg_table)
            elements.append(Spacer(1, 20))

        elements.append(PageBreak())
        elements.append(Paragraph("Complete Analysis Visualization", heading_style))
        elements.append(Spacer(1, 10))

        plot_found = False
        if actual_plot_filename:
            possible_paths = [
                os.path.join(app.config['PLOT_FOLDER'], actual_plot_filename),
                os.path.join('static/plots', actual_plot_filename),
                os.path.join('static', 'plots', actual_plot_filename),
                actual_plot_filename,
            ]
            for full_plot_path in possible_paths:
                if os.path.exists(full_plot_path):
                    try:
                        img = Image(full_plot_path, width=7*inch, height=5.5*inch)
                        elements.append(img)
                        elements.append(Spacer(1, 10))
                        caption_style = ParagraphStyle('Caption', parent=normal_style, fontSize=8,
                                                       textColor=colors.HexColor('#6c757d'), alignment=TA_CENTER)
                        elements.append(Paragraph(
                            "<i>The visualization above includes: Waveform with spoof regions, Mel-Spectrogram, "
                            "MFCC features, Continuous spoof probability timeline, Spectral features analysis, "
                            "and classification probabilities.</i>",
                            caption_style))
                        plot_found = True
                        break
                    except Exception:
                        continue

        if not plot_found:
            elements.append(Paragraph("⚠ Visualization not available", normal_style))

        elements.append(PageBreak())
        elements.append(Paragraph("Interpretation Guide", heading_style))
        elements.append(Spacer(1, 10))
        interpretation_text = """
        <b>Understanding Your Results:</b><br/><br/>
        <b>Classification Types:</b><br/>
        • <b>REAL:</b> Audio appears to be genuine human speech<br/>
        • <b>FAKE:</b> Significant spoofing detected throughout the audio<br/>
        • <b>PARTIAL_SPOOF:</b> Portions show signs of manipulation<br/><br/>
        <b>Confidence Score:</b><br/>
        Represents the model's certainty. Higher scores (&gt;80%) indicate stronger confidence.<br/><br/>
        <b>Visual Analysis Components:</b><br/>
        • <b>Waveform:</b> Audio amplitude over time with highlighted spoof regions<br/>
        • <b>Mel-Spectrogram:</b> Frequency content visualization<br/>
        • <b>MFCC Features:</b> Acoustic features for synthesis detection<br/>
        • <b>Spoof Probability Timeline:</b> Continuous probability curve<br/>
        • <b>Spectral Features:</b> Spectral centroid and rolloff patterns<br/>
        """
        elements.append(Paragraph(interpretation_text, normal_style))
        elements.append(Spacer(1, 30))

        footer_style = ParagraphStyle('Footer', parent=styles['Normal'], fontSize=8,
                                      textColor=colors.HexColor('#6c757d'), alignment=TA_CENTER)
        elements.append(Paragraph(
            f"Generated by SpectraGuard | Report #{record_id} | "
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Confidence: {confidence:.1f}%",
            footer_style))

        doc.build(elements)
        print(f"✓ PDF report generated: {pdf_path}")
        return pdf_path

    except Exception as e:
        print(f"❌ Error generating PDF: {e}")
        import traceback
        traceback.print_exc()
        return None


@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        flash("Please login to access dashboard", "warning")
        return redirect("/login")

    history_raw = get_user_history(session["user_id"], limit=1000)

    processed_history = []

    # Correct counters
    total_count = 0
    real_count = 0
    fake_count = 0
    partial_count = 0

    for record in history_raw:

        record_dict = dict(record)

        # Parse details JSON safely
        details = None

        if isinstance(record_dict.get("details"), str):
            try:
                details = json.loads(record_dict["details"])
            except Exception as e:
                print(f"JSON parse error for record {record_dict['id']}: {e}")
                details = None

        record_dict["details"] = details

        processed_history.append(record_dict)

        # Count totals
        total_count += 1

        prediction = record_dict.get("prediction")

        if prediction == "REAL":
            real_count += 1

        elif prediction == "FAKE":
            fake_count += 1

        elif prediction == "PARTIAL_SPOOF":
            partial_count += 1

    return render_template(
        "dashboard.html",
        username=session["user"],
        history=processed_history,
        total_count=total_count,
        real_count=real_count,
        fake_count=fake_count,
        partial_count=partial_count,
        now=datetime.now()
    )


@app.route("/full-history")
def full_history():
    if "user" not in session:
        flash("Please login to view history", "warning")
        return redirect("/login")

    history_raw = get_user_history(session["user_id"], limit=1000)
    processed_history = []
    for record in history_raw:
        rd = dict(record)
        if isinstance(rd.get('details'), str):
            try:
                rd['details'] = json.loads(rd['details'])
            except Exception:
                rd['details'] = None
        processed_history.append(rd)

    return render_template("full_history.html",
                         username=session["user"],
                         history=processed_history)

@app.route("/analysis/<int:record_id>")
def analysis_detail(record_id):
    if "user" not in session:
        return redirect("/login")

    record = get_detection_by_id(record_id)
    if not record or record['user_id'] != session["user_id"]:
        return redirect("/dashboard")

    rd = dict(record)
    try:
        rd['confidence'] = float(rd['confidence'])
    except Exception:
        rd['confidence'] = 0.0

    details = {}
    if rd.get('details'):
        try:
            details = json.loads(rd['details']) if isinstance(rd['details'], str) else rd['details']
        except Exception:
            details = {}

    return render_template("analysis_detail.html", record=rd, details=details)


@app.route("/detect", methods=["POST"])
def detect():
    """FILE UPLOAD detection - Uses conservative thresholds"""
    if "user" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    if "audio" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["audio"]

    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "File type not allowed"}), 400

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{session['user_id']}_{timestamp}_{secure_filename(file.filename)}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    print(f"\n{'='*70}")
    print(f"📁 FILE UPLOAD DETECTION")
    print(f"{'='*70}")

    prediction, audio, spec, is_partial_spoof, spoof_segments, all_window_scores = predict_audio(
        filepath, is_recording=False
    )

    print(f"\n📊 FILE UPLOAD - Final Decision Logic:")
    print(f"  Raw prediction: {prediction:.4f}")
    print(f"  Num segments: {len(spoof_segments)}")
    print(f"  Is partial: {is_partial_spoof}")

    if spoof_segments:
        label = "PARTIAL_SPOOF" if is_partial_spoof else "FAKE"
        confidence = prediction
        detection_method = "Segment-wise Detection"
        print(f"  ✅ Decision: {label} (based on {len(spoof_segments)} segments)")
    else:
        label = "REAL"
        confidence = 1.0 - prediction
        detection_method = "Full Audio Analysis"
        print(f"  ✅ Decision: {label} (no segments, score: {prediction:.4f})")

    plot_filename = f"plot_{session['user_id']}_{timestamp}.png"
    plot_path = os.path.join(app.config["PLOT_FOLDER"], plot_filename)

    plot_base64 = create_analysis_plots(
        audio=audio, spectrogram=spec, prediction=prediction,
        filename=filename, save_path=plot_path,
        spoof_segments=spoof_segments, all_window_scores=all_window_scores,
    )

    analysis_details = {
        "audio_features": {
            "duration": len(audio) / SAMPLE_RATE,
            "sample_rate": SAMPLE_RATE,
            "channels": 1,
            "rms_energy": float(np.sqrt(np.mean(audio**2))),
            "spectral_centroid": float(librosa.feature.spectral_centroid(y=audio, sr=SAMPLE_RATE).mean()),
            "zero_crossing_rate": float(librosa.feature.zero_crossing_rate(audio).mean()),
            "recording_source": "File Upload",
        },
        "prediction_details": {
            "raw_score": float(prediction),
            "threshold": THRESHOLD,
            "detection_threshold": DETECTION_THRESHOLD,
            "confirmation_threshold": CONFIRMATION_THRESHOLD,
            "confidence_score": float(confidence),
            "detection_method": detection_method,
            "is_partial_spoof": is_partial_spoof,
            "spoof_segments": spoof_segments,
            "num_windows_analyzed": len(all_window_scores),
        },
        "timestamp": datetime.now().isoformat(),
    }

    record_id = save_detection_history(
        session["user_id"], filename, label, confidence * 100,
        analysis_details, plot_filename,
    )

    print(f"\n✅ FILE UPLOAD complete - Record ID: {record_id}")
    print(f"{'='*70}\n")

    return jsonify({
        "success": True,
        "record_id": record_id,
        "prediction": label,
        "confidence": confidence * 100,
        "probability": prediction,
        "filename": filename,
        "plot_base64": plot_base64,
        "detection_method": detection_method,
        "is_partial_spoof": is_partial_spoof,
        "spoof_segments": spoof_segments,
        "num_segments": len(spoof_segments),
        "analysis_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "details": analysis_details,
    })

@app.route("/record", methods=["POST"])
def record_audio():
    """RECORDING detection - FIXED preprocessing"""
    if "user" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    temp_filepath = None
    
    try:
        print(f"\n{'='*70}")
        print(f"🎤 REAL-TIME RECORDING DETECTION")
        print(f"{'='*70}")
        
        if "audio" not in request.files:
            audio_data = request.json.get("audio")
            if not audio_data:
                return jsonify({"error": "No audio data"}), 400

            try:
                if "," in audio_data:
                    audio_bytes = base64.b64decode(audio_data.split(",")[1])
                else:
                    audio_bytes = base64.b64decode(audio_data)
                print(f"📦 Received {len(audio_bytes)} bytes of audio data")
            except Exception as e:
                print(f"❌ Error decoding base64 audio: {e}")
                return jsonify({"error": "Invalid audio data"}), 400

            temp_filepath = os.path.join(app.config["UPLOAD_FOLDER"], f"temp_{timestamp}.webm")
            with open(temp_filepath, "wb") as f:
                f.write(audio_bytes)
            
            try:
                print("🔄 Converting audio format...")
                audio_np, sr = librosa.load(temp_filepath, sr=SAMPLE_RATE, mono=True)
                
                print(f"✅ Loaded audio:")
                print(f"   Shape: {audio_np.shape}")
                print(f"   Range: [{audio_np.min():.3f}, {audio_np.max():.3f}]")
                print(f"   RMS: {np.sqrt(np.mean(audio_np**2)):.6f}")
                
                if len(audio_np) == 0:
                    raise ValueError("Audio is empty after loading")
                if len(audio_np) < SAMPLE_RATE * 0.5:
                    return jsonify({"error": "Recording too short (minimum 0.5s required)"}), 400
                
                print("🔧 Applying MINIMAL preprocessing...")
                max_val = np.max(np.abs(audio_np))
                if max_val > 0:
                    audio_np = audio_np / max_val
                else:
                    return jsonify({"error": "Audio contains no signal"}), 400
                
                print(f"✅ After preprocessing:")
                print(f"   Range: [{audio_np.min():.3f}, {audio_np.max():.3f}]")
                print(f"   RMS: {np.sqrt(np.mean(audio_np**2)):.6f}")
                
                rms = np.sqrt(np.mean(audio_np**2))
                if rms < 0.01:
                    print(f"⚠ Warning: Low RMS ({rms:.6f}), audio might be too quiet")
                
                filename = f"recording_{session['user_id']}_{timestamp}.wav"
                filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
                wavfile.write(filepath, SAMPLE_RATE, (audio_np * 32767).astype(np.int16))
                print(f"💾 Saved to: {filename}")
                
                if temp_filepath and os.path.exists(temp_filepath):
                    os.remove(temp_filepath)
                    temp_filepath = None
                    
            except Exception as e:
                print(f"❌ Error processing audio: {e}")
                import traceback
                traceback.print_exc()
                if temp_filepath and os.path.exists(temp_filepath):
                    os.remove(temp_filepath)
                return jsonify({"error": f"Error processing audio: {str(e)}"}), 400

        else:
            file = request.files["audio"]
            filename = f"recording_{session['user_id']}_{timestamp}_{secure_filename(file.filename)}"
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)
            try:
                audio_np, sr = librosa.load(filepath, sr=SAMPLE_RATE, mono=True)
                if len(audio_np) == 0 or len(audio_np) < SAMPLE_RATE * 0.5:
                    return jsonify({"error": "Invalid or too short audio"}), 400
                max_val = np.max(np.abs(audio_np))
                if max_val > 0:
                    audio_np = audio_np / max_val
                wavfile.write(filepath, SAMPLE_RATE, (audio_np * 32767).astype(np.int16))
            except Exception as e:
                print(f"⚠ Error preprocessing uploaded file: {e}")

        prediction, audio, spec, is_partial_spoof, spoof_segments, all_window_scores = predict_audio(
            filepath, is_recording=True
        )

        print(f"\n📊 RECORDING - Final Decision Logic:")
        print(f"  Raw prediction: {prediction:.4f}")
        print(f"  Num segments: {len(spoof_segments)}")
        print(f"  Is partial: {is_partial_spoof}")

        if len(spoof_segments) > 0:
            label = "PARTIAL_SPOOF" if is_partial_spoof else "FAKE"
            confidence = prediction
            detection_method = "Real-time Segment Detection"
            print(f"  ✅ Decision: {label} (segments)")
        elif prediction > 0.40:
            label = "FAKE"
            confidence = prediction
            detection_method = "Real-time Full Analysis"
            print(f"  ✅ Decision: FAKE (score: {prediction:.4f})")
        else:
            label = "REAL"
            confidence = 1.0 - prediction
            detection_method = "Real-time Analysis"
            print(f"  ✅ Decision: REAL (score: {prediction:.4f})")

        plot_filename = f"plot_recording_{session['user_id']}_{timestamp}.png"
        plot_path = os.path.join(app.config["PLOT_FOLDER"], plot_filename)

        plot_base64 = create_analysis_plots(
            audio=audio, spectrogram=spec, prediction=prediction,
            filename=filename, save_path=plot_path,
            spoof_segments=spoof_segments, all_window_scores=all_window_scores,
        )

        analysis_details = {
            "audio_features": {
                "duration": len(audio) / SAMPLE_RATE,
                "sample_rate": SAMPLE_RATE,
                "channels": 1,
                "rms_energy": float(np.sqrt(np.mean(audio ** 2))),
                "spectral_centroid": float(librosa.feature.spectral_centroid(y=audio, sr=SAMPLE_RATE).mean()),
                "zero_crossing_rate": float(librosa.feature.zero_crossing_rate(audio).mean()),
                "recording_source": "Live Microphone",
                "preprocessing_applied": "minimal_normalization_only",
            },
            "prediction_details": {
                "raw_score": float(prediction),
                "threshold": THRESHOLD,
                "detection_threshold": 0.25,
                "confirmation_threshold": 0.40,
                "confidence_score": float(confidence),
                "is_partial_spoof": is_partial_spoof,
                "spoof_segments": spoof_segments,
                "detection_method": detection_method,
                "num_windows_analyzed": len(all_window_scores),
            },
            "timestamp": datetime.now().isoformat(),
        }

        record_id = save_detection_history(
            session["user_id"], filename, label, confidence * 100,
            analysis_details, plot_filename,
        )

        print(f"\n✅ RECORDING complete - Record ID: {record_id}")
        print(f"{'='*70}\n")

        return jsonify({
            "success": True,
            "record_id": record_id,
            "prediction": label,
            "confidence": confidence * 100,
            "probability": prediction,
            "filename": filename,
            "plot_base64": plot_base64,
            "detection_method": detection_method,
            "is_partial_spoof": is_partial_spoof,
            "spoof_segments": spoof_segments,
            "num_segments": len(spoof_segments),
            "analysis_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "details": analysis_details,
        })
        
    except Exception as e:
        print(f"❌ Error in record_audio: {e}")
        import traceback
        traceback.print_exc()
        if temp_filepath and os.path.exists(temp_filepath):
            try:
                os.remove(temp_filepath)
            except Exception:
                pass
        return jsonify({"error": f"Internal server error: {str(e)}"}), 500

@app.route("/profile")
def profile():
    if "user" not in session:
        return redirect("/login")
    with get_db() as conn:
        user_data = conn.execute(
            "SELECT email, username, phone, created_at FROM users WHERE id = ?",
            (session["user_id"],)
        ).fetchone()
    return render_template("profile.html", user_data=user_data)

@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out successfully", "info")
    return redirect("/")

# =====================
# ERROR HANDLERS
# =====================

@app.errorhandler(404)
def not_found_error(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('500.html'), 500

@app.route("/download_report/<int:record_id>")
def download_report(record_id):
    """Generate and download PDF report for a specific analysis"""
    if "user" not in session:
        flash("Please login to download reports", "warning")
        return redirect("/login")

    record = get_detection_by_id(record_id)

    if not record:
        flash("Analysis not found", "error")
        return redirect("/dashboard")

    # SECURITY FIX 4: Named access — no integer index guessing
    if record['user_id'] != session["user_id"]:
        flash("Access denied", "error")
        return redirect("/dashboard")

    details = None
    if record['details']:
        try:
            details = json.loads(record['details']) if isinstance(record['details'], str) else record['details']
        except Exception:
            details = None

    if not details or 'audio_features' not in details:
        details = {
            "audio_features": {"duration": 0, "sample_rate": SAMPLE_RATE, "channels": 1, "rms_energy": 0},
            "prediction_details": {
                "raw_score": (record['confidence'] or 0) / 100.0,
                "confidence_score": (record['confidence'] or 0) / 100.0,
                "threshold": THRESHOLD,
                "detection_threshold": DETECTION_THRESHOLD,
                "confirmation_threshold": CONFIRMATION_THRESHOLD,
            }
        }

    plot_filename = record['plot_path']

    try:
        pdf_path = create_pdf_report(record, details, plot_filename)
    except Exception as e:
        print(f"Error creating PDF: {e}")
        import traceback
        traceback.print_exc()
        flash("Error generating PDF report", "error")
        return redirect(f"/analysis/{record_id}")

    if pdf_path and os.path.exists(pdf_path):
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            prediction = record['prediction'] or "UNKNOWN"
            download_filename = f"SpectraGuard_Report_{prediction}_{timestamp}.pdf"

            response = send_file(
                pdf_path,
                as_attachment=True,
                download_name=download_filename,
                mimetype='application/pdf'
            )

            def cleanup():
                time.sleep(2)
                try:
                    if os.path.exists(pdf_path):
                        os.remove(pdf_path)
                        print(f"Cleaned up temp PDF: {pdf_path}")
                except Exception as e:
                    print(f"Error cleaning up temp file: {e}")

            threading.Thread(target=cleanup, daemon=True).start()
            return response

        except Exception as e:
            print(f"Error sending PDF: {e}")
            import traceback
            traceback.print_exc()
            flash("Error downloading PDF report", "error")
            return redirect(f"/analysis/{record_id}")
    else:
        flash("Error generating PDF report - file not created", "error")
        return redirect(f"/analysis/{record_id}")


# =====================
# RUN
# =====================

if __name__ == "__main__":
    init_db()
    start_cleanup_scheduler()  # NEW: start background disk cleanup

    print("\n" + "=" * 70)
    print("🎵 SpectraGuard - Enhanced Partial Spoof Detection System")
    print("=" * 70)
    print(f"Upload folder: {app.config['UPLOAD_FOLDER']}")
    print(f"Database: {DATABASE}")
    print(f"Sample rate: {SAMPLE_RATE} Hz")
    print(f"Window duration: {DURATION}s")
    print("\nThreshold Configuration:")
    print(f"  Detection threshold: {DETECTION_THRESHOLD}")
    print(f"  Confirmation threshold: {CONFIRMATION_THRESHOLD}")
    print(f"  Display threshold: {THRESHOLD}")
    print(f"  Min segment duration: {MIN_SEGMENT_DURATION}s")
    print(f"  Max merge gap: {MAX_MERGE_GAP}s")
    print(f"\nSecurity:")
    print("=" * 70)
    print("✅ System ready!")
    print("=" * 70 + "\n")

    app.run(debug=True, host='0.0.0.0', port=5000)