"""
IronGPT - TensorFlow / Keras implementation
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

DEVICE = "/GPU:0" if tf.config.list_physical_devices("GPU") else "/CPU:0"
EMBEDDING_DIM = 3; HIDDEN_DIM = 6; BATCH_SIZE = 3; LEARNING_RATE = 0.001; EPOCHS = 5; SEQUENCE_LENGTH = 50; DROPOUT = 0.2; MODEL_PATH = "ramanujan.keras"
print("Using device:", DEVICE)
print("TensorFlow:", tf.__version__)

def prepare_data(text): chars = sorted(set(text)); char_to_idx = {c: i for i, c in enumerate(chars)}; idx_to_char = {i: c for c, i in char_to_idx.items()}; vocab_size = len(chars); encoded = np.array([char_to_idx[c] for c in text], dtype=np.int32); return encoded, char_to_idx, idx_to_char, vocab_size
def create_dataset(encoded): inputs = encoded[:-1]; targets = encoded[SEQUENCE_LENGTH:]; dataset = tf.keras.utils.timeseries_dataset_from_array(data=inputs, targets=targets, sequence_length=SEQUENCE_LENGTH, sequence_stride=1, batch_size=BATCH_SIZE, shuffle=True); return dataset.prefetch(tf.data.AUTOTUNE)
def build_model(vocab_size): model = models.Sequential([layers.Input(shape=(SEQUENCE_LENGTH,)), layers.Embedding(input_dim=vocab_size, output_dim=EMBEDDING_DIM), layers.Dropout(DROPOUT), layers.LSTM(HIDDEN_DIM, return_sequences=False), layers.Dropout(DROPOUT), layers.Dense(vocab_size)]); model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE), loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"]); return model
def train_model(model, train_data, val_data): callbacks = [tf.keras.callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_loss", save_best_only=True), tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2), tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)]; model.fit(train_data, validation_data=val_data, epochs=EPOCHS, callbacks=callbacks); return model

def generate_text(model, prompt, char_to_idx, idx_to_char, length=100, temperature=0.8):
    model_input = []
    for char in prompt:
        if char in char_to_idx: model_input.append(char_to_idx[char])
    if not model_input: return prompt
    text = prompt
    for _ in range(length):
        sequence = model_input[-SEQUENCE_LENGTH:]
        if len(sequence) < SEQUENCE_LENGTH: sequence = [0] * (SEQUENCE_LENGTH - len(sequence)) + sequence
        x = np.array([sequence], dtype=np.int32); predictions = model.predict(x, verbose=0)[0]; temperature = max(temperature, 0.01); predictions = predictions / temperature; probabilities = tf.nn.softmax(predictions).numpy(); next_idx = np.random.choice(len(probabilities), p=probabilities); next_char = idx_to_char[next_idx]; text += next_char; model_input.append(next_idx)
        if next_char in ".!?\n": break
    return text

if __name__ == "__main__":
    print("\nLoading training data...")
    from probgen_basic import format_as_sample_text
    sample_text = format_as_sample_text(); print("Dataset size:", len(sample_text)); encoded, char_to_idx, idx_to_char, vocab_size = (prepare_data(sample_text)); print("Vocabulary size:", vocab_size)
    if len(encoded) <= SEQUENCE_LENGTH: raise ValueError("Training text is too short.")
    dataset = create_dataset(encoded); total_batches = sum(1 for _ in dataset)
    if total_batches < 2: raise ValueError("Not enough training samples.")
    split = int(total_batches * 0.8); train_data = dataset.take(split); val_data = dataset.skip(split); print("Training batches:", split); print("Validation batches:", total_batches - split)
    with tf.device(DEVICE): model = build_model(vocab_size); model.summary(); print("\nStarting training...\n"); model = train_model(model, train_data, val_data)
    print("\nTraining complete!")
