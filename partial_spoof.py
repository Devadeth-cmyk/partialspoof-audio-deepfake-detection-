import os
import random
import json
import librosa
import soundfile as sf
import numpy as np

# =========================
# PATHS
# =========================
BONAFIDE_DIR = "dataset/bonafide"
SPOOF_DIR = "dataset/spoof"
OUTPUT_DIR = "dataset/partial_spoof"
METADATA_PATH = "dataset/metadata.json"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# PARAMETERS
# =========================
TARGET_SR = 16000
MIN_SPOOF_DURATION = 0.5
MAX_SPOOF_DURATION = 2.0

# =========================
# FILE LISTS
# =========================
bonafide_files = sorted(os.listdir(BONAFIDE_DIR))
spoof_files = sorted(os.listdir(SPOOF_DIR))

print(f"Bonafide files : {len(bonafide_files)}")
print(f"Spoof files    : {len(spoof_files)}")

metadata = []
file_counter = 0
skipped = 0

# =========================
# GENERATION LOOP
# =========================
for bonafide_file in bonafide_files:

    real_path = os.path.join(BONAFIDE_DIR, bonafide_file)
    real_audio, sr = librosa.load(real_path, sr=TARGET_SR)

    real_len = len(real_audio)
    real_duration = real_len / sr

    # Skip very short files
    if real_duration < MAX_SPOOF_DURATION + 0.5:
        skipped += 1
        continue

    # Load spoof audio
    spoof_file = random.choice(spoof_files)
    spoof_path = os.path.join(SPOOF_DIR, spoof_file)
    spoof_audio, _ = librosa.load(spoof_path, sr=TARGET_SR)

    # Random spoof duration
    spoof_duration = random.uniform(MIN_SPOOF_DURATION, MAX_SPOOF_DURATION)
    spoof_len = int(spoof_duration * sr)

    if len(spoof_audio) < spoof_len:
        skipped += 1
        continue

    # Calculate safe insertion range
    min_insert = int(0.2 * real_len)
    max_insert = int(0.8 * real_len) - spoof_len

    # 🔥 CRITICAL FIX
    if max_insert <= min_insert:
        skipped += 1
        continue

    # Choose insertion index safely
    insert_idx = random.randint(min_insert, max_insert)

    # Extract spoof segment
    spoof_start_idx = random.randint(0, len(spoof_audio) - spoof_len)
    spoof_segment = spoof_audio[spoof_start_idx:spoof_start_idx + spoof_len]

    # Create partial spoof audio
    partial_audio = np.concatenate([
        real_audio[:insert_idx],
        spoof_segment,
        real_audio[insert_idx + spoof_len:]
    ])

    # Time stamps
    spoof_start_time = insert_idx / sr
    spoof_end_time = (insert_idx + spoof_len) / sr

    # Save audio
    out_name = f"partial_{file_counter:05d}.wav"
    out_path = os.path.join(OUTPUT_DIR, out_name)
    sf.write(out_path, partial_audio, sr)

    # Save metadata
    metadata.append({
        "file": out_name,
        "spoof_start": round(spoof_start_time, 3),
        "spoof_end": round(spoof_end_time, 3),
        "label": "partial_spoof",
        "source_bonafide": bonafide_file,
        "source_spoof": spoof_file
    })

    file_counter += 1

    if file_counter % 500 == 0:
        print(f"Generated {file_counter} partial spoof files")

# =========================
# SAVE METADATA
# =========================
with open(METADATA_PATH, "w") as f:
    json.dump(metadata, f, indent=2)

print("\n✅ Dataset generation completed")
print(f"Partial spoof files created : {file_counter}")
print(f"Files skipped               : {skipped}")
print(f"Metadata saved to           : {METADATA_PATH}")
