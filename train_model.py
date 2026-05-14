
import os
import json
import tensorflow as tf
import librosa
import soundfile as sf
import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, 
    precision_recall_fscore_support, 
    confusion_matrix, 
    roc_auc_score, 
    roc_curve,
    classification_report
)
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Word2Vec imports
from gensim.models import Word2Vec
from sklearn.cluster import KMeans

# TensorFlow utilities
import tensorflow_io as tfio
import tensorflow_addons as tfa
import tensorflow_probability as tfp

plt.rcParams["font.family"] = 'DejaVu Sans'
sns.set_style("whitegrid", {'axes.grid': False})

# Enable GPU if available
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    for device in physical_devices:
        tf.config.experimental.set_memory_growth(device, True)
    print(f"GPU Available: {len(physical_devices)} device(s)")
else:
    print("Running on CPU")

tf.get_logger().setLevel('ERROR')
tf.autograph.set_verbosity(0)

# ============================================================================
# CONFIGURATION
# ============================================================================
class CFG:
    # Experiment settings
    project = "partial-spoof-detection"
    exp_name = "conformer-word2vec-v1"
    comment = "Conformer-256x128-Word2Vec-cosine-augmented"
    seed = 101
    verbose = 1
    display_plot = True
    
    # Audio parameters
    sample_rate = 16000
    duration = 8.0  # seconds
    audio_len = int(sample_rate * duration)
    normalize = True
    
    # Spectrogram parameters
    spec_freq = 128  # frequency bins
    spec_time = 256  # time steps
    n_fft = 2048
    hop_len = audio_len // (spec_time - 1)
    fmin = 20
    fmax = sample_rate // 2
    spec_shape = [spec_time, spec_freq]
    
    # Word2Vec parameters
    use_word2vec = True
    w2v_vector_size = 128  # Dimension of word2vec embeddings
    w2v_window = 5  # Context window
    w2v_min_count = 1
    w2v_epochs = 10
    w2v_workers = 4
    w2v_num_clusters = 256  # Number of acoustic "words" (clusters)
    mfcc_features = 40  # Number of MFCC features for word2vec
    
    # Audio augmentation
    timeshift_prob = 0.3
    gn_prob = 0.3
    
    # Spectrogram augmentation
    time_mask = 20
    freq_mask = 10
    cutmix_prob = 0.3
    cutmix_alpha = 2.5
    mixup_prob = 0.3
    mixup_alpha = 2.5
    
    # Training parameters
    batch_size = 8
    drop_remainder = False
    epochs = 15
    
    # Loss & optimizer
    loss = "categorical_crossentropy"
    optimizer = "AdamW"
    lr = 1e-4
    lr_schedule = "cosine"
    lambda_frame = 0.5  # Frame loss weight
    lambda_w2v = 0.3  # Word2Vec embedding loss weight
    
    # Model
    model_name = "Conformer-Word2Vec"
    num_classes = 3  # bonafide, spoof, partial_spoof
    
    # Augmentation
    augment = True
    clip = True
    
    # Paths
    save_dir = "partial_spoof_results_w2v"
    
# Label mapping
LABEL_MAP = {
    "bonafide": 0,
    "spoof": 1,
    "partial_spoof": 2
}

LABEL_NAMES = ["Bonafide", "Spoof", "Partial Spoof"]

# ============================================================================
# REPRODUCIBILITY
# ============================================================================
def seeding(SEED):
    """Sets all random seeds for reproducibility"""
    np.random.seed(SEED)
    random.seed(SEED)
    os.environ["PYTHONHASHSEED"] = str(SEED)
    tf.random.set_seed(SEED)
    print(f"Seeding done with seed: {SEED}")

seeding(CFG.seed)

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================
def random_int(shape=[], minval=0, maxval=1):
    return tf.random.uniform(shape=shape, minval=minval, maxval=maxval, dtype=tf.int32)

def random_float(shape=[], minval=0.0, maxval=1.0):
    return tf.random.uniform(shape=shape, minval=minval, maxval=maxval, dtype=tf.float32)

# ============================================================================
# WORD2VEC FOR ACOUSTIC FEATURES
# ============================================================================
class AcousticWord2Vec:
    """
    Word2Vec for acoustic features
    Treats audio frames as 'sentences' and acoustic patterns as 'words'
    """
    def __init__(self, vector_size=128, window=5, min_count=1, epochs=10, workers=4):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.epochs = epochs
        self.workers = workers
        self.model = None
        self.kmeans = None
        self.scaler = None
        
    def extract_mfcc_features(self, audio, sr=16000, n_mfcc=40, hop_length=512):
        """Extract MFCC features from audio"""
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc, hop_length=hop_length)
        # Add delta and delta-delta features
        delta = librosa.feature.delta(mfccs)
        delta2 = librosa.feature.delta(mfccs, order=2)
        
        # Concatenate features
        features = np.vstack([mfccs, delta, delta2])
        return features.T  # Shape: (time_steps, features)
    
    def quantize_features(self, features, n_clusters=256):
        """
        Quantize continuous acoustic features into discrete 'words'
        using K-means clustering
        """
        from sklearn.preprocessing import StandardScaler
        
        if self.scaler is None:
            self.scaler = StandardScaler()
            features_scaled = self.scaler.fit_transform(features)
        else:
            features_scaled = self.scaler.transform(features)
        
        if self.kmeans is None:
            print(f"Training K-means with {n_clusters} clusters...")
            self.kmeans = KMeans(n_clusters=n_clusters, random_state=CFG.seed, n_init=10)
            labels = self.kmeans.fit_predict(features_scaled)
        else:
            labels = self.kmeans.predict(features_scaled)
        
        return labels
    
    def prepare_acoustic_sentences(self, audio_list, sr=16000):
        """
        Convert list of audio samples into 'sentences' of acoustic words
        """
        all_features = []
        sentences = []
        
        print("Extracting MFCC features...")
        for audio in tqdm(audio_list):
            features = self.extract_mfcc_features(audio, sr=sr, n_mfcc=CFG.mfcc_features)
            all_features.append(features)
        
        # Combine all features for clustering
        all_features_combined = np.vstack(all_features)
        
        print(f"Quantizing {len(all_features_combined)} feature vectors...")
        labels = self.quantize_features(all_features_combined, n_clusters=CFG.w2v_num_clusters)
        
        # Split labels back into sentences
        idx = 0
        for features in all_features:
            n_frames = len(features)
            sentence = labels[idx:idx+n_frames].tolist()
            sentences.append([str(word) for word in sentence])  # Convert to strings
            idx += n_frames
        
        return sentences
    
    def train(self, audio_list, sr=16000):
        """Train Word2Vec model on acoustic features"""
        print("\n" + "="*80)
        print(" TRAINING WORD2VEC ON ACOUSTIC FEATURES")
        print("="*80)
        
        # Prepare acoustic sentences
        sentences = self.prepare_acoustic_sentences(audio_list, sr=sr)
        
        print(f"\nTraining Word2Vec model...")
        print(f"  Number of sentences: {len(sentences)}")
        print(f"  Vector size: {self.vector_size}")
        print(f"  Window: {self.window}")
        print(f"  Epochs: {self.epochs}")
        
        # Train Word2Vec
        self.model = Word2Vec(
            sentences=sentences,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            workers=self.workers,
            epochs=self.epochs,
            sg=1  # Skip-gram model
        )
        
        print(f"Word2Vec training complete!")
        print(f"  Vocabulary size: {len(self.model.wv)}")
        
        return self
    
    def get_embedding_matrix(self):
        """Get embedding matrix for all acoustic words"""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        vocab_size = CFG.w2v_num_clusters
        embedding_matrix = np.zeros((vocab_size, self.vector_size))
        
        for i in range(vocab_size):
            word = str(i)
            if word in self.model.wv:
                embedding_matrix[i] = self.model.wv[word]
        
        return embedding_matrix
    
    def audio_to_embedding_sequence(self, audio, sr=16000):
        """Convert audio to sequence of Word2Vec embeddings"""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        # Extract features
        features = self.extract_mfcc_features(audio, sr=sr, n_mfcc=CFG.mfcc_features)
        
        # Quantize to acoustic words
        words = self.quantize_features(features, n_clusters=CFG.w2v_num_clusters)
        
        # Convert to embeddings
        embeddings = []
        for word in words:
            word_str = str(word)
            if word_str in self.model.wv:
                embeddings.append(self.model.wv[word_str])
            else:
                # Use zero vector for unknown words
                embeddings.append(np.zeros(self.vector_size))
        
        return np.array(embeddings)
    
    def save(self, path):
        """Save Word2Vec model and preprocessors"""
        if self.model is not None:
            self.model.save(os.path.join(path, 'word2vec_model.bin'))
        if self.kmeans is not None:
            import pickle
            with open(os.path.join(path, 'kmeans_model.pkl'), 'wb') as f:
                pickle.dump(self.kmeans, f)
            with open(os.path.join(path, 'scaler.pkl'), 'wb') as f:
                pickle.dump(self.scaler, f)
        print(f"Word2Vec models saved to {path}")
    
    def load(self, path):
        """Load Word2Vec model and preprocessors"""
        import pickle
        
        model_path = os.path.join(path, 'word2vec_model.bin')
        if os.path.exists(model_path):
            self.model = Word2Vec.load(model_path)
        
        kmeans_path = os.path.join(path, 'kmeans_model.pkl')
        if os.path.exists(kmeans_path):
            with open(kmeans_path, 'rb') as f:
                self.kmeans = pickle.load(f)
        
        scaler_path = os.path.join(path, 'scaler.pkl')
        if os.path.exists(scaler_path):
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
        
        print(f"Word2Vec models loaded from {path}")
        return self

# ============================================================================
# AUDIO AUGMENTATION
# ============================================================================
def TrimAudio(audio, epsilon=0.15):
    """Trim silent parts from audio"""
    pos = tfio.audio.trim(audio, axis=0, epsilon=epsilon)
    audio = audio[pos[0]:pos[1]]
    return audio

def CropOrPad(audio, target_len, pad_mode='constant'):
    """Crop or pad audio to fixed length"""
    audio_len = tf.shape(audio)[0]
    if audio_len < target_len:
        diff_len = target_len - audio_len
        pad1 = random_int([], minval=0, maxval=diff_len)
        pad2 = diff_len - pad1
        audio = tf.pad(audio, paddings=[[pad1, pad2]], mode=pad_mode)
    elif audio_len > target_len:
        diff_len = audio_len - target_len
        idx = random_int([], 0, diff_len)
        audio = audio[idx:(idx + target_len)]
    audio = tf.reshape(audio, [target_len])
    return audio

def TimeShift(audio, prob=0.5):
    """Randomly shift audio in time"""
    if random_float() < prob:
        shift = random_int(shape=[], minval=0, maxval=tf.shape(audio)[0])
        if random_float() < 0.5:
            shift = -shift
        audio = tf.roll(audio, shift, axis=0)
    return audio

def GaussianNoise(audio, std=[0.0025, 0.025], prob=0.5):
    """Add random Gaussian noise"""
    if random_float() < prob:
        std_val = random_float([], std[0], std[1])
        noise = tf.random.normal(tf.shape(audio), mean=0.0, stddev=std_val)
        audio = audio + noise
    return audio

def Normalize(data):
    """Normalize audio data"""
    MEAN = tf.math.reduce_mean(data)
    STD = tf.math.reduce_std(data)
    data = tf.math.divide_no_nan(data - MEAN, STD)
    return data

def AudioAug(audio):
    """Apply audio augmentations"""
    audio = TimeShift(audio, prob=CFG.timeshift_prob)
    audio = GaussianNoise(audio, prob=CFG.gn_prob)
    return audio

# ============================================================================
# SPECTROGRAM AUGMENTATION
# ============================================================================
def TimeFreqMask(spec, time_mask, freq_mask, prob=0.5):
    """Apply time and frequency masking"""
    if random_float() < prob:
        spec = tfio.audio.freq_mask(spec, param=freq_mask)
        spec = tfio.audio.time_mask(spec, param=time_mask)
    return spec

def SpecAug(spec):
    """Apply spectrogram augmentations"""
    spec = TimeFreqMask(spec, time_mask=CFG.time_mask, freq_mask=CFG.freq_mask, prob=0.5)
    return spec

def get_mixup(alpha=0.2, prob=0.5):
    """MixUp augmentation for spectrograms"""
    def mixup(specs, labels, frame_labels, w2v_embeds, alpha=alpha, prob=prob):
        if random_float() > prob:
            return specs, labels, frame_labels, w2v_embeds
        
        beta = tfp.distributions.Beta(alpha, alpha)
        lam = beta.sample(1)[0]
        
        specs = lam * specs + (1 - lam) * tf.roll(specs, shift=1, axis=0)
        labels = lam * labels + (1 - lam) * tf.roll(labels, shift=1, axis=0)
        frame_labels = lam * frame_labels + (1 - lam) * tf.roll(frame_labels, shift=1, axis=0)
        w2v_embeds = lam * w2v_embeds + (1 - lam) * tf.roll(w2v_embeds, shift=1, axis=0)
        
        return specs, labels, frame_labels, w2v_embeds
    return mixup

def get_cutmix(alpha, prob=0.5):
    """CutMix augmentation for spectrograms"""
    def cutmix(specs, labels, frame_labels, w2v_embeds, alpha=alpha, prob=prob):
        if random_float() > prob:
            return specs, labels, frame_labels, w2v_embeds
        
        spec_shape = tf.shape(specs)
        W = tf.cast(spec_shape[1], tf.int32)
        
        beta = tfp.distributions.Beta(alpha, alpha)
        lam = beta.sample(1)[0]
        
        specs_rolled = tf.roll(specs, shift=1, axis=0)
        labels_rolled = tf.roll(labels, shift=1, axis=0)
        frame_labels_rolled = tf.roll(frame_labels, shift=1, axis=0)
        w2v_embeds_rolled = tf.roll(w2v_embeds, shift=1, axis=0)
        
        r_x = random_int([], minval=0, maxval=W)
        r = 0.5 * tf.math.sqrt(1.0 - lam)
        r_w_half = tf.cast(r * tf.cast(W, tf.float32), tf.int32)
        
        x1 = tf.cast(tf.clip_by_value(r_x - r_w_half, 0, W), tf.int32)
        x2 = tf.cast(tf.clip_by_value(r_x + r_w_half, 0, W), tf.int32)
        
        patch1 = specs[:, x1:x2, :, :]
        patch1 = tf.pad(patch1, [[0, 0], [x1, W - x2], [0, 0], [0, 0]])
        
        patch2 = specs_rolled[:, x1:x2, :, :]
        patch2 = tf.pad(patch2, [[0, 0], [x1, W - x2], [0, 0], [0, 0]])
        patch2 = specs_rolled - patch2
        
        specs = patch1 + patch2
        
        lam = tf.cast((1.0 - (x2 - x1) / W), tf.float32)
        labels = lam * labels + (1.0 - lam) * labels_rolled
        frame_labels = lam * frame_labels + (1.0 - lam) * frame_labels_rolled
        w2v_embeds = lam * w2v_embeds + (1.0 - lam) * w2v_embeds_rolled
        
        return specs, labels, frame_labels, w2v_embeds
    return cutmix

# ============================================================================
# FEATURE EXTRACTION
# ============================================================================
def Audio2Spec(audio, spec_shape=[256, 128], sr=16000, nfft=2048, window=2048, fmin=20, fmax=8000):
    """Convert audio to mel-spectrogram"""
    spec_time = spec_shape[0]
    spec_freq = spec_shape[1]
    audio_len = tf.shape(audio)[0]
    hop_length = tf.cast((audio_len // (spec_time - 1)), tf.int32)
    
    spec = tfio.audio.spectrogram(audio, nfft=nfft, window=window, stride=hop_length)
    mel_spec = tfio.audio.melscale(spec, rate=sr, mels=spec_freq, fmin=fmin, fmax=fmax)
    db_mel_spec = tfio.audio.dbscale(mel_spec, top_db=80)
    
    if tf.shape(db_mel_spec)[0] > spec_time:
        db_mel_spec = db_mel_spec[:spec_time, :]
    
    db_mel_spec = tf.reshape(db_mel_spec, spec_shape)
    return db_mel_spec

def Spec2Img(spec, num_channels=1):
    """Convert spectrogram to image format"""
    img = spec[..., tf.newaxis]
    if num_channels > 1:
        img = tf.tile(img, [1, 1, num_channels])
    return img

# ============================================================================
# DATA LOADING
# ============================================================================
def load_audio_file(path, sr=16000, max_len=None):
    """Load audio file using librosa or soundfile"""
    try:
        audio, _ = librosa.load(path, sr=sr)
    except:
        audio, file_sr = sf.read(path)
        if file_sr != sr:
            audio = librosa.resample(audio, orig_sr=file_sr, target_sr=sr)
    
    if max_len:
        max_samples = int(max_len * sr)
        if len(audio) > max_samples:
            audio = audio[:max_samples]
        else:
            audio = np.pad(audio, (0, max_samples - len(audio)))
    
    return audio.astype(np.float32)

def create_dataset_from_directory(root_dir, metadata_path=None, sr=16000, max_len=8.0):
    """Create dataset from directory structure"""
    samples = []
    
    # Load metadata for partial spoof timestamps
    metadata = {}
    if metadata_path and os.path.exists(metadata_path):
        with open(metadata_path) as f:
            for item in json.load(f):
                metadata[item["file"]] = item
    
    # Collect all audio files
    for cls in ["bonafide", "spoof", "partial_spoof"]:
        cls_dir = os.path.join(root_dir, cls)
        if not os.path.exists(cls_dir):
            print(f"Warning: Directory not found: {cls_dir}")
            continue
        
        for file in os.listdir(cls_dir):
            if file.endswith((".wav", ".flac")):
                samples.append({
                    "path": os.path.join(cls_dir, file),
                    "label": cls,
                    "file": file
                })
    
    if len(samples) == 0:
        raise ValueError(f"No audio files found in {root_dir}")
    
    print(f"Found {len(samples)} audio files in {root_dir}")
    
    # Count samples per class
    class_counts = {}
    for sample in samples:
        cls = sample["label"]
        class_counts[cls] = class_counts.get(cls, 0) + 1
    
    print("Class distribution:")
    for cls, count in class_counts.items():
        print(f"  {cls}: {count}")
    
    return samples, metadata

def create_tfrecord_data(samples, metadata, sr=16000, max_len=8.0):
    """Prepare data for TFRecord format"""
    audios = []
    labels = []
    frame_labels_list = []
    
    max_samples = int(max_len * sr)
    
    print(f"Loading {len(samples)} audio files...")
    for item in tqdm(samples):
        # Load audio
        audio = load_audio_file(item["path"], sr=sr, max_len=max_len)
        
        # Utterance-level label
        label = LABEL_MAP[item["label"]]
        
        # Frame-level labels (for partial spoof detection)
        frame_labels = np.zeros(len(audio), dtype=np.float32)
        
        if item["label"] == "partial_spoof" and item["file"] in metadata:
            meta = metadata[item["file"]]
            start = int(meta["spoof_start"] * sr)
            end = int(meta["spoof_end"] * sr)
            end = min(end, len(frame_labels))
            frame_labels[start:end] = 1.0
        
        audios.append(audio)
        labels.append(label)
        frame_labels_list.append(frame_labels)
    
    return np.array(audios), np.array(labels), np.array(frame_labels_list)

# ============================================================================
# CONFORMER MODEL COMPONENTS WITH WORD2VEC
# ============================================================================
try:
    import audio_classification_models as acm
    ACM_AVAILABLE = True
except:
    ACM_AVAILABLE = False
    print("Warning: audio_classification_models not available. Using simplified model.")

def ConformerWord2VecModel(input_shape=(256, 128, 1), w2v_input_shape=(256, 128),
                           num_classes=3, pretrain=False):
    """
    Conformer-based model with Word2Vec embeddings for partial spoof detection
    Returns both utterance-level and frame-level predictions
    """
    # Spectrogram input
    spec_inp = tf.keras.layers.Input(shape=input_shape, name='spectrogram')
    
    # Word2Vec embedding input
    w2v_inp = tf.keras.layers.Input(shape=w2v_input_shape, name='word2vec')
    
    # Process spectrogram
    if ACM_AVAILABLE:
        # Use audio_classification_models if available
        backbone = acm.ConformerEncoder()
        spec_features = backbone(spec_inp)
        
        if pretrain:
            URL = 'https://github.com/awsaf49/audio_classification_models/releases/download/v1.0.8/conformer-encoder.h5'
            try:
                acm.utils.weights.load_pretrain(backbone, url=URL)
                print("Loaded pretrained Conformer weights")
            except:
                print("Failed to load pretrained weights, using random initialization")
    else:
        # Simplified CNN model as fallback
        x = tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same')(spec_inp)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D((2, 2))(x)
        
        x = tf.keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D((2, 2))(x)
        
        x = tf.keras.layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
        x = tf.keras.layers.BatchNormalization()(x)
        
        # Reshape for temporal processing
        shape = tf.keras.backend.int_shape(x)
        x = tf.keras.layers.Reshape((shape[1] * shape[2], shape[3]))(x)
        
        spec_features = tf.keras.layers.LSTM(256, return_sequences=True)(x)
    
    # Process Word2Vec embeddings
    w2v_features = tf.keras.layers.Dense(256, activation='relu')(w2v_inp)
    w2v_features = tf.keras.layers.LayerNormalization()(w2v_features)
    w2v_features = tf.keras.layers.Dropout(0.3)(w2v_features)
    w2v_features = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(128, return_sequences=True)
    )(w2v_features)
    
    # Match dimensions if needed
    spec_dim = tf.keras.backend.int_shape(spec_features)[-1]
    w2v_dim = tf.keras.backend.int_shape(w2v_features)[-1]
    
    if spec_dim != w2v_dim:
        w2v_features = tf.keras.layers.Dense(spec_dim)(w2v_features)
    
    # Fuse spectrogram and Word2Vec features
    fused_features = tf.keras.layers.Add()([spec_features, w2v_features])
    fused_features = tf.keras.layers.LayerNormalization()(fused_features)
    
    # Additional processing
    fused_features = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(128, return_sequences=True)
    )(fused_features)
    fused_features = tf.keras.layers.Dropout(0.3)(fused_features)
    
    # Utterance-level classification head
    pooled = tf.keras.layers.GlobalAveragePooling1D()(fused_features)
    pooled = tf.keras.layers.Dense(256, activation='relu')(pooled)
    pooled = tf.keras.layers.Dropout(0.3)(pooled)
    utterance_out = tf.keras.layers.Dense(num_classes, activation='softmax', name='utterance')(pooled)
    
    # Frame-level detection head (binary: spoof or not)
    frame_out = tf.keras.layers.TimeDistributed(
        tf.keras.layers.Dense(1, activation='sigmoid'),
        name='frame'
    )(fused_features)
    
    model = tf.keras.models.Model(
        inputs=[spec_inp, w2v_inp],
        outputs=[utterance_out, frame_out]
    )
    
    return model

# ============================================================================
# EVALUATION FUNCTIONS
# ============================================================================
def evaluate_model(model, dataset):
    """Evaluate model and return predictions"""
    all_preds = []
    all_labels = []
    all_probs = []
    
    for batch in tqdm(dataset, desc="Evaluating"):
        if len(batch) == 4:
            specs, w2v_embeds, labels, _ = batch
        else:
            specs, w2v_embeds, labels = batch
        
        utterance_probs, _ = model([specs, w2v_embeds], training=False)
        preds = tf.argmax(utterance_probs, axis=1)
        
        all_preds.extend(preds.numpy())
        all_labels.extend(tf.argmax(labels, axis=1).numpy())
        all_probs.extend(utterance_probs.numpy())
    
    return np.array(all_preds), np.array(all_labels), np.array(all_probs)

def compute_metrics(y_true, y_pred, y_probs):
    """Compute comprehensive evaluation metrics"""
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )
    
    # Per-class metrics
    precision_per_class, recall_per_class, f1_per_class, support = \
        precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    
    metrics = {
        'accuracy': float(acc),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'per_class': {
            LABEL_NAMES[i]: {
                'precision': float(precision_per_class[i]),
                'recall': float(recall_per_class[i]),
                'f1_score': float(f1_per_class[i]),
                'support': int(support[i])
            } for i in range(len(LABEL_NAMES))
        }
    }
    
    return metrics

# ============================================================================
# PLOTTING FUNCTIONS
# ============================================================================
def plot_confusion_matrix(y_true, y_pred, save_path, normalize=True):
    """Plot confusion matrix with counts and percentages"""
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm_norm = np.nan_to_num(cm_norm)
    else:
        cm_norm = cm
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    sns.heatmap(cm_norm, annot=True, fmt='.2%' if normalize else 'd',
                cmap='Blues', xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
                ax=ax, cbar_kws={'label': 'Percentage' if normalize else 'Count'})
    
    # Add counts as text
    if normalize:
        for i in range(len(LABEL_NAMES)):
            for j in range(len(LABEL_NAMES)):
                text = ax.text(j + 0.5, i + 0.7, f'({cm[i, j]})',
                              ha="center", va="center", color="gray", fontsize=9)
    
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved confusion matrix to {save_path}")

def plot_roc_curves(y_true, y_probs, save_path):
    """Plot ROC curves for each class (One-vs-Rest)"""
    plt.figure(figsize=(10, 8))
    
    aucs = []
    for i, label_name in enumerate(LABEL_NAMES):
        y_true_binary = (y_true == i).astype(int)
        y_score = y_probs[:, i]
        
        if len(np.unique(y_true_binary)) < 2:
            print(f"Warning: Only one class present for {label_name}, skipping ROC curve")
            continue
        
        fpr, tpr, _ = roc_curve(y_true_binary, y_score)
        auc = roc_auc_score(y_true_binary, y_score)
        aucs.append(auc)
        
        plt.plot(fpr, tpr, linewidth=2, label=f'{label_name} (AUC = {auc:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random (AUC = 0.500)')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves (One-vs-Rest)', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved ROC curves to {save_path}")

def plot_training_history(history, save_path):
    """Plot comprehensive training history"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss
    axes[0, 0].plot(history['loss'], 'o-', label='Train', linewidth=2, markersize=6)
    axes[0, 0].plot(history['val_loss'], 's-', label='Validation', linewidth=2, markersize=6)
    axes[0, 0].set_title('Total Loss', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch', fontsize=10)
    axes[0, 0].set_ylabel('Loss', fontsize=10)
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy
    if 'utterance_accuracy' in history:
        acc_key = 'utterance_accuracy'
        val_acc_key = 'val_utterance_accuracy'
    else:
        acc_key = 'accuracy'
        val_acc_key = 'val_accuracy'
    
    axes[0, 1].plot(history[acc_key], 'o-', label='Train', linewidth=2, markersize=6)
    axes[0, 1].plot(history[val_acc_key], 's-', label='Validation', linewidth=2, markersize=6)
    axes[0, 1].set_title('Utterance Accuracy', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch', fontsize=10)
    axes[0, 1].set_ylabel('Accuracy', fontsize=10)
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)
    
    # Mark best epoch
    best_epoch = np.argmax(history[val_acc_key])
    best_acc = history[val_acc_key][best_epoch]
    axes[0, 1].scatter(best_epoch, best_acc, s=200, c='red', marker='*', 
                       zorder=5, label=f'Best: {best_acc:.4f}')
    axes[0, 1].legend(fontsize=10)
    
    # Utterance Loss
    if 'utterance_loss' in history:
        axes[1, 0].plot(history['utterance_loss'], 'o-', label='Train', linewidth=2, markersize=6)
        axes[1, 0].plot(history['val_utterance_loss'], 's-', label='Validation', linewidth=2, markersize=6)
        axes[1, 0].set_title('Utterance Loss', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Epoch', fontsize=10)
        axes[1, 0].set_ylabel('Loss', fontsize=10)
        axes[1, 0].legend(fontsize=10)
        axes[1, 0].grid(True, alpha=0.3)
    
    # Frame Loss
    if 'frame_loss' in history:
        axes[1, 1].plot(history['frame_loss'], 'o-', label='Train', linewidth=2, markersize=6)
        axes[1, 1].plot(history['val_frame_loss'], 's-', label='Validation', linewidth=2, markersize=6)
        axes[1, 1].set_title('Frame-level Loss', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Epoch', fontsize=10)
        axes[1, 1].set_ylabel('Loss', fontsize=10)
        axes[1, 1].legend(fontsize=10)
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved training history to {save_path}")

def plot_class_distribution(train_labels, val_labels, test_labels, save_path):
    """Plot class distribution across splits"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    splits = [
        (train_labels, 'Train'),
        (val_labels, 'Validation'),
        (test_labels, 'Test')
    ]
    
    for idx, (labels, title) in enumerate(splits):
        unique, counts = np.unique(labels, return_counts=True)
        colors = ['#2ecc71', '#e74c3c', '#f39c12']
        
        axes[idx].bar([LABEL_NAMES[i] for i in unique], counts, color=colors)
        axes[idx].set_title(f'{title} Set', fontsize=12, fontweight='bold')
        axes[idx].set_ylabel('Count', fontsize=10)
        axes[idx].grid(True, alpha=0.3, axis='y')
        
        # Add count labels on bars
        for i, (u, c) in enumerate(zip(unique, counts)):
            axes[idx].text(i, c + max(counts)*0.01, str(c), 
                          ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved class distribution to {save_path}")

def plot_word2vec_embeddings(w2v_model, save_path):
    """Visualize Word2Vec embeddings using t-SNE"""
    from sklearn.manifold import TSNE
    
    # Get all word embeddings
    words = [str(i) for i in range(CFG.w2v_num_clusters)]
    embeddings = []
    valid_words = []
    
    for word in words:
        if word in w2v_model.wv:
            embeddings.append(w2v_model.wv[word])
            valid_words.append(word)
    
    if len(embeddings) == 0:
        print("No embeddings to visualize")
        return
    
    embeddings = np.array(embeddings)
    
    # Apply t-SNE
    print("Applying t-SNE to Word2Vec embeddings...")
    tsne = TSNE(n_components=2, random_state=CFG.seed, perplexity=min(30, len(embeddings)-1))
    embeddings_2d = tsne.fit_transform(embeddings)
    
    # Plot
    plt.figure(figsize=(12, 10))
    plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], alpha=0.6, s=50)
    
    # Annotate some points
    sample_indices = np.random.choice(len(valid_words), min(20, len(valid_words)), replace=False)
    for idx in sample_indices:
        plt.annotate(valid_words[idx], 
                    xy=(embeddings_2d[idx, 0], embeddings_2d[idx, 1]),
                    xytext=(5, 5), textcoords='offset points', fontsize=8, alpha=0.7)
    
    plt.title('t-SNE Visualization of Acoustic Word2Vec Embeddings', fontsize=14, fontweight='bold')
    plt.xlabel('t-SNE Dimension 1', fontsize=12)
    plt.ylabel('t-SNE Dimension 2', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved Word2Vec embedding visualization to {save_path}")

# ============================================================================
# DATA PIPELINE WITH WORD2VEC
# ============================================================================
def create_tf_pipeline_with_w2v(audios, labels, frame_labels, w2v_embeddings, batch_size, 
                                shuffle=False, augment=False, repeat=False):
    """Create TensorFlow data pipeline with Word2Vec embeddings"""
    AUTO = tf.data.experimental.AUTOTUNE
    
    # Convert labels to one-hot
    labels_onehot = tf.keras.utils.to_categorical(labels, num_classes=CFG.num_classes)
    
    dataset = tf.data.Dataset.from_tensor_slices((audios, labels_onehot, frame_labels, w2v_embeddings))
    
    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(audios), seed=CFG.seed)
    
    if repeat:
        dataset = dataset.repeat()
    
    # Map function to process audio
    def process_audio(audio, label, frame_label, w2v_embed):
        # Trim
        audio = TrimAudio(audio)
        
        # Crop or Pad
        audio = CropOrPad(audio, CFG.audio_len)
        
        # Normalize
        if CFG.normalize:
            audio = Normalize(audio)
        
        # Audio augmentation
        if augment:
            audio = AudioAug(audio)
        
        # Convert to spectrogram
        spec = Audio2Spec(audio, spec_shape=CFG.spec_shape)
        
        # Spectrogram augmentation
        if augment:
            spec = SpecAug(spec)
        
        # Convert to image
        img = Spec2Img(spec, num_channels=1)
        
        # Clip values
        if CFG.clip:
            img = tf.clip_by_value(img, 0, 1)
        
        img = tf.reshape(img, [*CFG.spec_shape, 1])
        
        # Downsample frame labels to match spec time dimension
        frame_label_downsampled = tf.image.resize(
            tf.expand_dims(tf.expand_dims(frame_label, axis=0), axis=-1),
            [1, CFG.spec_time]
        )
        frame_label_downsampled = tf.reshape(frame_label_downsampled, [CFG.spec_time])
        
        return img, w2v_embed, label, frame_label_downsampled
    
    dataset = dataset.map(process_audio, num_parallel_calls=AUTO)
    dataset = dataset.batch(batch_size, drop_remainder=CFG.drop_remainder)
    
    # Apply MixUp and CutMix
    if augment:
        if CFG.mixup_prob > 0:
            dataset = dataset.map(
                get_mixup(alpha=CFG.mixup_alpha, prob=CFG.mixup_prob),
                num_parallel_calls=AUTO
            )
        if CFG.cutmix_prob > 0:
            dataset = dataset.map(
                get_cutmix(alpha=CFG.cutmix_alpha, prob=CFG.cutmix_prob),
                num_parallel_calls=AUTO
            )
    
    dataset = dataset.prefetch(AUTO)
    
    return dataset

# ============================================================================
# LEARNING RATE SCHEDULE
# ============================================================================
def get_lr_callback(mode='cosine', epochs=30):
    """Learning rate scheduler"""
    lr_start = 1e-5
    lr_max = CFG.lr
    lr_min = 1e-6
    lr_ramp_ep = 3
    lr_sus_ep = 0
    lr_decay = 0.8
    
    def lrfn(epoch):
        if epoch < lr_ramp_ep:
            lr = (lr_max - lr_start) / lr_ramp_ep * epoch + lr_start
        elif epoch < lr_ramp_ep + lr_sus_ep:
            lr = lr_max
        elif mode == 'exp':
            lr = (lr_max - lr_min) * lr_decay**(epoch - lr_ramp_ep - lr_sus_ep) + lr_min
        elif mode == 'step':
            lr = lr_max * lr_decay**((epoch - lr_ramp_ep - lr_sus_ep) // 2)
        elif mode == 'cosine':
            import math
            decay_total_epochs = epochs - lr_ramp_ep - lr_sus_ep + 3
            decay_epoch_index = epoch - lr_ramp_ep - lr_sus_ep
            phase = math.pi * decay_epoch_index / decay_total_epochs
            cosine_decay = 0.5 * (1 + math.cos(phase))
            lr = (lr_max - lr_min) * cosine_decay + lr_min
        else:
            lr = lr_max
        return lr
    
    return tf.keras.callbacks.LearningRateScheduler(lrfn, verbose=CFG.verbose)

# ============================================================================
# MAIN TRAINING FUNCTION
# ============================================================================
def main():
    """Main training pipeline with Word2Vec"""
    
    # Create save directory
    os.makedirs(CFG.save_dir, exist_ok=True)
    
    print("="*80)
    print(" PARTIAL SPOOF DETECTION WITH WORD2VEC - TRAINING PIPELINE")
    print("="*80)
    print(f"Experiment: {CFG.exp_name}")
    print(f"Model: {CFG.model_name}")
    print(f"Spectrogram Shape: {CFG.spec_shape}")
    print(f"Word2Vec Enabled: {CFG.use_word2vec}")
    print(f"Word2Vec Vector Size: {CFG.w2v_vector_size}")
    print(f"Acoustic Vocabulary Size: {CFG.w2v_num_clusters}")
    print(f"Batch Size: {CFG.batch_size}")
    print(f"Epochs: {CFG.epochs}")
    print(f"Learning Rate: {CFG.lr}")
    print(f"Augmentation: {CFG.augment}")
    print(f"Results directory: {CFG.save_dir}")
    print("="*80)
    
    # Check for GPU
    gpus = tf.config.list_physical_devices('GPU')
    print(f"\nGPU Available: {len(gpus) > 0}")
    if gpus:
        print(f"Number of GPUs: {len(gpus)}")
    
    # ========================================================================
    # LOAD DATA
    # ========================================================================
    print("\n" + "="*80)
    print(" LOADING DATA")
    print("="*80)
    
    # Train data
    print("\nLoading training data...")
    train_samples, train_metadata = create_dataset_from_directory(
        "dataset_split/train",
        metadata_path="metadata.json",
        sr=CFG.sample_rate,
        max_len=CFG.duration
    )
    train_audios, train_labels, train_frame_labels = create_tfrecord_data(
        train_samples, train_metadata, sr=CFG.sample_rate, max_len=CFG.duration
    )
    
    # Validation data
    print("\nLoading validation data...")
    val_samples, val_metadata = create_dataset_from_directory(
        "dataset_split/val",
        metadata_path="metadata.json",
        sr=CFG.sample_rate,
        max_len=CFG.duration
    )
    val_audios, val_labels, val_frame_labels = create_tfrecord_data(
        val_samples, val_metadata, sr=CFG.sample_rate, max_len=CFG.duration
    )
    
    # Test data
    print("\nLoading test data...")
    test_samples, test_metadata = create_dataset_from_directory(
        "dataset_split/test",
        metadata_path="metadata.json",
        sr=CFG.sample_rate,
        max_len=CFG.duration
    )
    test_audios, test_labels, test_frame_labels = create_tfrecord_data(
        test_samples, test_metadata, sr=CFG.sample_rate, max_len=CFG.duration
    )
    
    print("\n" + "="*80)
    print(" DATA SUMMARY")
    print("="*80)
    print(f"Train samples: {len(train_audios)}")
    print(f"Validation samples: {len(val_audios)}")
    print(f"Test samples: {len(test_audios)}")
    
    # Plot class distribution
    plot_class_distribution(
        train_labels, val_labels, test_labels,
        os.path.join(CFG.save_dir, 'class_distribution.png')
    )
    
    # ========================================================================
    # TRAIN WORD2VEC MODEL
    # ========================================================================
    if CFG.use_word2vec:
        print("\n" + "="*80)
        print(" TRAINING WORD2VEC MODEL")
        print("="*80)
        
        # Initialize Word2Vec
        acoustic_w2v = AcousticWord2Vec(
            vector_size=CFG.w2v_vector_size,
            window=CFG.w2v_window,
            min_count=CFG.w2v_min_count,
            epochs=CFG.w2v_epochs,
            workers=CFG.w2v_workers
        )
        
        # Train on all audio data
        all_audios = np.concatenate([train_audios, val_audios, test_audios])
        acoustic_w2v.train(all_audios, sr=CFG.sample_rate)
        
        # Save Word2Vec model
        acoustic_w2v.save(CFG.save_dir)
        
        # Visualize embeddings
        plot_word2vec_embeddings(
            acoustic_w2v.model,
            os.path.join(CFG.save_dir, 'word2vec_embeddings_tsne.png')
        )
        
        # Generate Word2Vec embeddings for all samples
        print("\nGenerating Word2Vec embeddings for training data...")
        train_w2v_embeddings = []
        for audio in tqdm(train_audios):
            embed = acoustic_w2v.audio_to_embedding_sequence(audio, sr=CFG.sample_rate)
            # Resize to match spec_time
            if len(embed) != CFG.spec_time:
                # Simple interpolation
                indices = np.linspace(0, len(embed)-1, CFG.spec_time).astype(int)
                embed = embed[indices]
            train_w2v_embeddings.append(embed)
        train_w2v_embeddings = np.array(train_w2v_embeddings)
        
        print("\nGenerating Word2Vec embeddings for validation data...")
        val_w2v_embeddings = []
        for audio in tqdm(val_audios):
            embed = acoustic_w2v.audio_to_embedding_sequence(audio, sr=CFG.sample_rate)
            if len(embed) != CFG.spec_time:
                indices = np.linspace(0, len(embed)-1, CFG.spec_time).astype(int)
                embed = embed[indices]
            val_w2v_embeddings.append(embed)
        val_w2v_embeddings = np.array(val_w2v_embeddings)
        
        print("\nGenerating Word2Vec embeddings for test data...")
        test_w2v_embeddings = []
        for audio in tqdm(test_audios):
            embed = acoustic_w2v.audio_to_embedding_sequence(audio, sr=CFG.sample_rate)
            if len(embed) != CFG.spec_time:
                indices = np.linspace(0, len(embed)-1, CFG.spec_time).astype(int)
                embed = embed[indices]
            test_w2v_embeddings.append(embed)
        test_w2v_embeddings = np.array(test_w2v_embeddings)
        
        print(f"\nWord2Vec embedding shapes:")
        print(f"  Train: {train_w2v_embeddings.shape}")
        print(f"  Val: {val_w2v_embeddings.shape}")
        print(f"  Test: {test_w2v_embeddings.shape}")
    else:
        # Use dummy embeddings if Word2Vec is disabled
        train_w2v_embeddings = np.zeros((len(train_audios), CFG.spec_time, CFG.w2v_vector_size))
        val_w2v_embeddings = np.zeros((len(val_audios), CFG.spec_time, CFG.w2v_vector_size))
        test_w2v_embeddings = np.zeros((len(test_audios), CFG.spec_time, CFG.w2v_vector_size))
    
    # ========================================================================
    # CREATE DATASETS
    # ========================================================================
    print("\n" + "="*80)
    print(" CREATING TF DATASETS")
    print("="*80)
    
    train_dataset = create_tf_pipeline_with_w2v(
        train_audios, train_labels, train_frame_labels, train_w2v_embeddings,
        batch_size=CFG.batch_size,
        shuffle=True,
        augment=CFG.augment,
        repeat=True
    )
    
    val_dataset = create_tf_pipeline_with_w2v(
        val_audios, val_labels, val_frame_labels, val_w2v_embeddings,
        batch_size=CFG.batch_size,
        shuffle=False,
        augment=False,
        repeat=False
    )
    
    test_dataset = create_tf_pipeline_with_w2v(
        test_audios, test_labels, test_frame_labels, test_w2v_embeddings,
        batch_size=CFG.batch_size,
        shuffle=False,
        augment=False,
        repeat=False
    )
    
    steps_per_epoch = len(train_audios) // CFG.batch_size
    validation_steps = len(val_audios) // CFG.batch_size
    
    print(f"Steps per epoch: {steps_per_epoch}")
    print(f"Validation steps: {validation_steps}")
    
    # ========================================================================
    # BUILD MODEL
    # ========================================================================
    print("\n" + "="*80)
    print(" BUILDING MODEL WITH WORD2VEC")
    print("="*80)
    
    model = ConformerWord2VecModel(
        input_shape=(*CFG.spec_shape, 1),
        w2v_input_shape=(CFG.spec_time, CFG.w2v_vector_size),
        num_classes=CFG.num_classes,
        pretrain=True
    )
    
    # Compile model
    if CFG.optimizer == "Adam":
        optimizer = tf.keras.optimizers.Adam(learning_rate=CFG.lr)
    elif CFG.optimizer == "AdamW":
        optimizer = tfa.optimizers.AdamW(learning_rate=CFG.lr, weight_decay=CFG.lr)
    else:
        optimizer = tf.keras.optimizers.Adam(learning_rate=CFG.lr)
    
    model.compile(
        optimizer=optimizer,
        loss={
            'utterance': 'categorical_crossentropy',
            'frame': 'binary_crossentropy'
        },
        loss_weights={
            'utterance': 1.0,
            'frame': CFG.lambda_frame
        },
        metrics={
            'utterance': ['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()],
            'frame': ['binary_accuracy']
        }
    )
    
    print("\nModel Summary:")
    model.summary()
    
    # ========================================================================
    # CALLBACKS
    # ========================================================================
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(CFG.save_dir, 'best_model.h5'),
            monitor='val_utterance_accuracy',
            mode='max',
            save_best_only=True,
            save_weights_only=False,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(CFG.save_dir, 'best_weights.h5'),
            monitor='val_utterance_accuracy',
            mode='max',
            save_best_only=True,
            save_weights_only=True,
            verbose=0
        ),
        get_lr_callback(mode=CFG.lr_schedule, epochs=CFG.epochs),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_utterance_accuracy',
            patience=5,
            mode='max',
            verbose=1,
            restore_best_weights=True
        ),
        tf.keras.callbacks.CSVLogger(
            os.path.join(CFG.save_dir, 'training_log.csv')
        )
    ]
    
    # ========================================================================
    # TRAINING
    # ========================================================================
    print("\n" + "="*80)
    print(" STARTING TRAINING")
    print("="*80)
    
    history = model.fit(
        train_dataset,
        epochs=CFG.epochs,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_dataset,
        validation_steps=validation_steps,
        callbacks=callbacks,
        verbose=CFG.verbose
    )
    
    # Save final model
    model.save(os.path.join(CFG.save_dir, 'final_model.h5'))
    
    # Save training history
    history_df = pd.DataFrame(history.history)
    history_df.to_csv(os.path.join(CFG.save_dir, 'history.csv'), index=False)
    
    # Plot training history
    plot_training_history(
        history.history,
        os.path.join(CFG.save_dir, 'training_history.png')
    )
    
    # ========================================================================
    # EVALUATION
    # ========================================================================
    print("\n" + "="*80)
    print(" EVALUATION")
    print("="*80)
    
    # Load best model
    model = tf.keras.models.load_model(os.path.join(CFG.save_dir, 'best_model.h5'))
    
    # Evaluate on validation set
    print("\nValidation Set Evaluation:")
    val_preds, val_true, val_probs = evaluate_model(model, val_dataset)
    val_metrics = compute_metrics(val_true, val_preds, val_probs)
    
    print(f"\nValidation Metrics:")
    print(f"  Accuracy:  {val_metrics['accuracy']:.4f}")
    print(f"  Precision: {val_metrics['precision']:.4f}")
    print(f"  Recall:    {val_metrics['recall']:.4f}")
    print(f"  F1 Score:  {val_metrics['f1_score']:.4f}")
    
    print(f"\nPer-Class Metrics (Validation):")
    for class_name, class_metrics in val_metrics['per_class'].items():
        print(f"  {class_name}:")
        print(f"    Precision: {class_metrics['precision']:.4f}")
        print(f"    Recall:    {class_metrics['recall']:.4f}")
        print(f"    F1 Score:  {class_metrics['f1_score']:.4f}")
        print(f"    Support:   {class_metrics['support']}")
    
    # Evaluate on test set
    print("\nTest Set Evaluation:")
    test_preds, test_true, test_probs = evaluate_model(model, test_dataset)
    test_metrics = compute_metrics(test_true, test_preds, test_probs)
    
    print(f"\nTest Metrics:")
    print(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall:    {test_metrics['recall']:.4f}")
    print(f"  F1 Score:  {test_metrics['f1_score']:.4f}")
    
    print(f"\nPer-Class Metrics (Test):")
    for class_name, class_metrics in test_metrics['per_class'].items():
        print(f"  {class_name}:")
        print(f"    Precision: {class_metrics['precision']:.4f}")
        print(f"    Recall:    {class_metrics['recall']:.4f}")
        print(f"    F1 Score:  {class_metrics['f1_score']:.4f}")
        print(f"    Support:   {class_metrics['support']}")
    
    # ========================================================================
    # SAVE RESULTS
    # ========================================================================
    print("\n" + "="*80)
    print(" SAVING RESULTS")
    print("="*80)
    
    # Save metrics
    results = {
        'config': {k: str(v) for k, v in vars(CFG).items() if not k.startswith('_')},
        'validation': val_metrics,
        'test': test_metrics
    }
    
    with open(os.path.join(CFG.save_dir, 'metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save classification report
    with open(os.path.join(CFG.save_dir, 'classification_report.txt'), 'w') as f:
        f.write("VALIDATION SET\n")
        f.write("="*80 + "\n")
        f.write(classification_report(val_true, val_preds, target_names=LABEL_NAMES))
        f.write("\n\nTEST SET\n")
        f.write("="*80 + "\n")
        f.write(classification_report(test_true, test_preds, target_names=LABEL_NAMES))
    
    # Generate plots
    plot_confusion_matrix(
        val_true, val_preds,
        os.path.join(CFG.save_dir, 'confusion_matrix_val.png')
    )
    
    plot_confusion_matrix(
        test_true, test_preds,
        os.path.join(CFG.save_dir, 'confusion_matrix_test.png')
    )
    
    plot_roc_curves(
        val_true, val_probs,
        os.path.join(CFG.save_dir, 'roc_curves_val.png')
    )
    
    plot_roc_curves(
        test_true, test_probs,
        os.path.join(CFG.save_dir, 'roc_curves_test.png')
    )
    
    # ========================================================================
    # FINAL SUMMARY
    # ========================================================================
    print("\n" + "="*80)
    print(" TRAINING COMPLETE")
    print("="*80)
    print(f"\nAll results saved to: {CFG.save_dir}/")
    print("\nGenerated files:")
    print("  - best_model.h5 (complete model)")
    print("  - best_weights.h5 (weights only)")
    print("  - final_model.h5 (final epoch model)")
    print("  - word2vec_model.bin (Word2Vec model)")
    print("  - kmeans_model.pkl (K-means quantizer)")
    print("  - scaler.pkl (feature scaler)")
    print("  - metrics.json (all metrics)")
    print("  - classification_report.txt")
    print("  - training_log.csv")
    print("  - history.csv")
    print("  - training_history.png")
    print("  - confusion_matrix_val.png")
    print("  - confusion_matrix_test.png")
    print("  - roc_curves_val.png")
    print("  - roc_curves_test.png")
    print("  - class_distribution.png")
    print("  - word2vec_embeddings_tsne.png")
    
    print("\n" + "="*80)
    print(f" Best Validation Accuracy: {val_metrics['accuracy']:.4f}")
    print(f" Best Test Accuracy: {test_metrics['accuracy']:.4f}")
    print("="*80)


if __name__ == "__main__":
    main()