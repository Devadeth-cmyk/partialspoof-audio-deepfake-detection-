import tensorflow as tf
from train_model import ConformerWord2VecModel, CFG

print("Building model architecture...")

model = ConformerWord2VecModel(
    input_shape=(*CFG.spec_shape,1),
    w2v_input_shape=(CFG.spec_time,CFG.w2v_vector_size),
    num_classes=CFG.num_classes,
    pretrain=False
)

print("Loading weights...")

model.load_weights("final_model.h5", by_name=True, skip_mismatch=True)

print("Saving reconstructed full model...")

model.save("reconstructed_model.h5")

print("Model saved successfully!")