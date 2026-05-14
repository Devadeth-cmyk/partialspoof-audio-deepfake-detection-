import os
import tensorflow as tf
import numpy as np
import librosa
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_curve, roc_auc_score
from train_model import ConformerWord2VecModel, CFG

# -------------------------------------------------
# SETTINGS
# -------------------------------------------------

TEST_PATH = "dataset_split/test"
RESULT_DIR = "evaluation_results_new"

os.makedirs(RESULT_DIR, exist_ok=True)

LABEL_MAP = {
    "bonafide":0,
    "spoof":1,
    "partial_spoof":2
}

LABEL_NAMES = ["Bonafide","Spoof","Partial Spoof"]

# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------

print("Building model...")

model = ConformerWord2VecModel(
    input_shape=(*CFG.spec_shape,1),
    w2v_input_shape=(CFG.spec_time,CFG.w2v_vector_size),
    num_classes=CFG.num_classes,
    pretrain=False
)

model.load_weights("final_model.h5", by_name=True, skip_mismatch=True)

print("Model loaded.")

# -------------------------------------------------
# AUDIO → SPECTROGRAM
# -------------------------------------------------

def audio_to_spec(audio):

    spec = librosa.feature.melspectrogram(
        y=audio,
        sr=CFG.sample_rate,
        n_fft=CFG.n_fft,
        hop_length=CFG.hop_len,
        n_mels=CFG.spec_freq
    )

    spec = librosa.power_to_db(spec)

    spec = spec.T   # (time, freq)

    # force time dimension
    if spec.shape[0] > CFG.spec_time:
        spec = spec[:CFG.spec_time, :]
    else:
        pad = CFG.spec_time - spec.shape[0]
        spec = np.pad(spec, ((0,pad),(0,0)))

    # force frequency dimension
    if spec.shape[1] > CFG.spec_freq:
        spec = spec[:, :CFG.spec_freq]
    else:
        pad = CFG.spec_freq - spec.shape[1]
        spec = np.pad(spec, ((0,0),(0,pad)))

    return spec

# -------------------------------------------------
# LOAD DATASET
# -------------------------------------------------

X_spec=[]
X_w2v=[]
y_true=[]

print("Loading test dataset...")

for label in LABEL_MAP:

    folder=os.path.join(TEST_PATH,label)

    for file in os.listdir(folder):

        path=os.path.join(folder,file)

        audio,_=librosa.load(path,sr=CFG.sample_rate)

        spec=audio_to_spec(audio)

        spec=np.expand_dims(spec,-1)

        w2v = np.zeros((CFG.spec_time, CFG.w2v_vector_size))

        X_spec.append(spec)
        X_w2v.append(w2v)
        y_true.append(LABEL_MAP[label])

X_spec=np.array(X_spec)
X_w2v=np.array(X_w2v)
y_true=np.array(y_true)

print("Samples:",len(X_spec))

# -------------------------------------------------
# PREDICTION
# -------------------------------------------------

probs,_ = model.predict([X_spec,X_w2v],batch_size=4)

y_pred=np.argmax(probs,axis=1)

# -------------------------------------------------
# METRICS
# -------------------------------------------------

acc=accuracy_score(y_true,y_pred)

precision,recall,f1,_ = precision_recall_fscore_support(
    y_true,y_pred,average="weighted"
)

print("\nRESULTS")
print("Accuracy :",acc)
print("Precision:",precision)
print("Recall   :",recall)
print("F1 Score :",f1)

# -------------------------------------------------
# CONFUSION MATRIX
# -------------------------------------------------

cm=confusion_matrix(y_true,y_pred)

plt.figure(figsize=(7,6))

sns.heatmap(cm,annot=True,fmt="d",
            xticklabels=LABEL_NAMES,
            yticklabels=LABEL_NAMES,
            cmap="Blues")

plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")

plt.savefig(os.path.join(RESULT_DIR,"confusion_matrix.png"))
plt.close()

# -------------------------------------------------
# ROC CURVE
# -------------------------------------------------

plt.figure()

for i in range(3):

    y_bin=(y_true==i).astype(int)

    fpr,tpr,_ = roc_curve(y_bin,probs[:,i])

    auc=roc_auc_score(y_bin,probs[:,i])

    plt.plot(fpr,tpr,label=f"{LABEL_NAMES[i]} AUC={auc:.3f}")

plt.plot([0,1],[0,1],'k--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves")

plt.legend()

plt.savefig(os.path.join(RESULT_DIR,"roc_curve.png"))
plt.close()

print("\nGraphs saved in:",RESULT_DIR)