# %% [markdown]
# # TinyML Gesture Recognition: Training
#
# This notebook:
# 1. Loads the gesture recordings you collected (`1_collect/data/<gesture>/*.csv`)
# 2. Trains a small 1D convolutional neural network in Keras
# 3. Quantizes it to **int8** with the TensorFlow Lite converter
# 4. Checks the quantized model's accuracy
# 5. Exports it as a C array (`model_data.h`) for the ESP32
#
# Run the cells from top to bottom. To try the whole pipeline before you've
# collected any data, set `USE_SYNTHETIC_DATA = True` in the next cell.

# %%
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

# ---------- Settings (must match the ESP32 sketches) ----------
DATA_DIR   = "../1_collect/data"
DEPLOY_DIR = "../3_deploy/gesture_classifier"
WINDOW_LEN = 75        # samples per gesture
NUM_AXES   = 6         # ax, ay, az, gx, gy, gz
SAMPLE_HZ  = 50
ACCEL_SCALE = 4.0      # divide accel (g) by this     -> roughly -1..1
GYRO_SCALE  = 500.0    # divide gyro (deg/s) by this  -> roughly -1..1

USE_SYNTHETIC_DATA = False   # True = fake data to test the pipeline
SEED = 42
# ---------------------------------------------------------------

np.random.seed(SEED)
tf.random.set_seed(SEED)
print("TensorFlow", tf.__version__)

# %% [markdown]
# ## 1. Load the data

# %%
def load_dataset(data_dir):
    labels = sorted(d for d in os.listdir(data_dir)
                    if os.path.isdir(os.path.join(data_dir, d)))
    X, y = [], []
    for idx, label in enumerate(labels):
        files = sorted(glob.glob(os.path.join(data_dir, label, "*.csv")))
        for f in files:
            arr = np.loadtxt(f, delimiter=",", skiprows=1, dtype=np.float32)
            if arr.shape != (WINDOW_LEN, NUM_AXES):
                print(f"Skipping {f}: shape {arr.shape}")
                continue
            X.append(arr)
            y.append(idx)
        print(f"{label:>10}: {len(files)} recordings")
    return np.array(X), np.array(y), labels


def make_synthetic_dataset(n_per_class=60):
    """Fake gestures: each class is a different motion pattern + noise."""
    labels = ["circle", "idle", "punch", "wave"]
    t = np.linspace(0, 1.5, WINDOW_LEN)
    X, y = [], []
    for idx, label in enumerate(labels):
        for _ in range(n_per_class):
            w = np.zeros((WINDOW_LEN, NUM_AXES), dtype=np.float32)
            w[:, 2] = 1.0                                   # gravity on Z
            a = np.random.uniform(0.7, 1.3)
            if label == "wave":
                w[:, 1] += 0.8 * a * np.sin(2 * np.pi * 2.0 * t)
                w[:, 5] += 200 * a * np.cos(2 * np.pi * 2.0 * t)
            elif label == "punch":
                c = np.random.uniform(0.6, 0.9)
                w[:, 0] += 2.0 * a * np.exp(-((t - c) ** 2) / 0.005)
            elif label == "circle":
                w[:, 0] += 0.7 * a * np.sin(2 * np.pi * 0.8 * t)
                w[:, 1] += 0.7 * a * np.cos(2 * np.pi * 0.8 * t)
                w[:, 3] += 150 * a * np.sin(2 * np.pi * 0.8 * t)
            w[:, :3] += np.random.normal(0, 0.05, (WINDOW_LEN, 3))
            w[:, 3:] += np.random.normal(0, 8, (WINDOW_LEN, 3))
            X.append(w)
            y.append(idx)
    return np.array(X, dtype=np.float32), np.array(y), labels


if USE_SYNTHETIC_DATA:
    X_raw, y, LABELS = make_synthetic_dataset()
    print("Using SYNTHETIC data")
else:
    X_raw, y, LABELS = load_dataset(DATA_DIR)

NUM_CLASSES = len(LABELS)
print("Gestures:", LABELS)
print("Data shape:", X_raw.shape)

# %% [markdown]
# ## 2. Look at one example of each gesture
# Plotting your data is the best way to catch bad recordings.

# %%
fig, axes = plt.subplots(1, NUM_CLASSES, figsize=(4 * NUM_CLASSES, 3), sharey=True)
axes = np.atleast_1d(axes)
for i, label in enumerate(LABELS):
    sample = X_raw[np.where(y == i)[0][0]]
    for a, name in enumerate(["ax", "ay", "az"]):
        axes[i].plot(sample[:, a], label=name)
    axes[i].set_title(label)
axes[0].set_ylabel("acceleration (g)")
axes[0].legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Normalize and split
# Fixed scaling (not mean/std) so the ESP32 can do the exact same math.

# %%
def normalize(X):
    Xn = X.copy()
    Xn[..., :3] /= ACCEL_SCALE
    Xn[..., 3:] /= GYRO_SCALE
    return Xn.astype(np.float32)

X = normalize(X_raw)
X_train, X_tmp, y_train, y_tmp = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=SEED)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)
print(f"train {len(X_train)}  val {len(X_val)}  test {len(X_test)}")

# %% [markdown]
# ## 4. Data augmentation
# Make extra training examples by adding noise, changing strength, and shifting
# in time. Helps a lot when you only have ~40 recordings per gesture.

# %%
def augment(X, y, copies=4):
    Xa, ya = [X], [y]
    for _ in range(copies):
        scale = np.random.uniform(0.85, 1.15, (len(X), 1, 1)).astype(np.float32)
        noise = np.random.normal(0, 0.02, X.shape).astype(np.float32)
        shifted = np.array([np.roll(s, np.random.randint(-6, 7), axis=0) for s in X])
        Xa.append(shifted * scale + noise)
        ya.append(y)
    return np.concatenate(Xa), np.concatenate(ya)

X_train_aug, y_train_aug = augment(X_train, y_train)
print("Training examples after augmentation:", len(X_train_aug))

# %% [markdown]
# ## 5. Build and train the model
# A small 1D CNN: convolutions slide along time and learn motion patterns.

# %%
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(WINDOW_LEN, NUM_AXES)),
    tf.keras.layers.Conv1D(16, 5, padding="same", activation="relu"),
    tf.keras.layers.MaxPooling1D(2),
    tf.keras.layers.Conv1D(32, 3, padding="same", activation="relu"),
    tf.keras.layers.MaxPooling1D(2),
    tf.keras.layers.Conv1D(32, 3, padding="same", activation="relu"),
    tf.keras.layers.GlobalAveragePooling1D(),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(NUM_CLASSES, activation="softmax"),
])
model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
model.summary()

history = model.fit(
    X_train_aug, y_train_aug,
    validation_data=(X_val, y_val),
    epochs=100, batch_size=32, verbose=2,
    callbacks=[tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=15, restore_best_weights=True)],
)

# %%
plt.figure(figsize=(10, 3))
plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="train")
plt.plot(history.history["val_accuracy"], label="val")
plt.title("accuracy"); plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="train")
plt.plot(history.history["val_loss"], label="val")
plt.title("loss"); plt.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Evaluate on the test set (data the model never saw)

# %%
float_acc = model.evaluate(X_test, y_test, verbose=0)[1]
print(f"Float model test accuracy: {float_acc * 100:.1f}%")

def plot_confusion(y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES))
    plt.figure(figsize=(4.5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.xticks(range(NUM_CLASSES), LABELS, rotation=45)
    plt.yticks(range(NUM_CLASSES), LABELS)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.xlabel("predicted"); plt.ylabel("actual"); plt.title(title)
    plt.tight_layout()
    plt.show()

plot_confusion(y_test, np.argmax(model.predict(X_test, verbose=0), axis=1), "Float model")

# %% [markdown]
# ## 7. Quantize to int8 with TensorFlow Lite
# int8 weights are 4x smaller than float32, and integer math is much faster on a microcontroller.
# The "representative dataset" lets the converter measure value ranges.

# %%
def representative_data():
    for i in range(min(300, len(X_train_aug))):
        yield [X_train_aug[i:i + 1]]

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8
tflite_int8 = converter.convert()

float_converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_float = float_converter.convert()

print(f"Float32 TFLite model: {len(tflite_float) / 1024:.1f} KB")
print(f"Int8 TFLite model:    {len(tflite_int8) / 1024:.1f} KB")

# %% [markdown]
# ## 8. Check the int8 model's accuracy
# Quantization can lose a little accuracy, so test it with the TFLite interpreter.

# %%
try:                                   # newer package (pip install ai-edge-litert)
    from ai_edge_litert.interpreter import Interpreter
except ImportError:                    # older TensorFlow versions
    Interpreter = tf.lite.Interpreter

interp = Interpreter(model_content=tflite_int8)
interp.allocate_tensors()
inp = interp.get_input_details()[0]
out = interp.get_output_details()[0]
in_scale, in_zp = inp["quantization"]
print(f"Input quantization:  scale={in_scale:.6f} zero_point={in_zp}")

preds = []
for x in X_test:
    q = np.clip(np.round(x / in_scale + in_zp), -128, 127).astype(np.int8)
    interp.set_tensor(inp["index"], q[np.newaxis])
    interp.invoke()
    preds.append(np.argmax(interp.get_tensor(out["index"])[0]))
preds = np.array(preds)
int8_acc = np.mean(preds == y_test)
print(f"Int8 model test accuracy: {int8_acc * 100:.1f}%")
plot_confusion(y_test, preds, "Int8 model")

# %% [markdown]
# ## 9. Export for the ESP32
# Writes `model_data.h` (the model as a C array) and `gesture_config.h`
# (labels + settings) into the classifier sketch folder.

# %%
def to_c_array(data, var_name):
    lines = []
    for i in range(0, len(data), 12):
        lines.append("  " + ", ".join(f"0x{b:02x}" for b in data[i:i + 12]) + ",")
    return (f"// Generated by train_gestures - do not edit by hand\n"
            f"#pragma once\n\n"
            f"alignas(16) const unsigned char {var_name}[] = {{\n"
            + "\n".join(lines) +
            f"\n}};\nconst unsigned int {var_name}_len = {len(data)};\n")

os.makedirs(DEPLOY_DIR, exist_ok=True)
with open(os.path.join(DEPLOY_DIR, "model_data.h"), "w") as f:
    f.write(to_c_array(tflite_int8, "g_model"))

label_list = ", ".join(f'"{l}"' for l in LABELS)
with open(os.path.join(DEPLOY_DIR, "gesture_config.h"), "w") as f:
    f.write(f"""// Generated by train_gestures - do not edit by hand
#pragma once

#define SAMPLE_HZ    {SAMPLE_HZ}
#define WINDOW_LEN   {WINDOW_LEN}
#define NUM_AXES     {NUM_AXES}
#define NUM_GESTURES {NUM_CLASSES}

const float ACCEL_SCALE = {ACCEL_SCALE}f;
const float GYRO_SCALE  = {GYRO_SCALE}f;

const char* const GESTURE_LABELS[NUM_GESTURES] = {{{label_list}}};
""")

with open("gesture_model_int8.tflite", "wb") as f:
    f.write(tflite_int8)

print("Exported model_data.h and gesture_config.h to", os.path.abspath(DEPLOY_DIR))

# %% [markdown]
# ## 10. Results summary (put these on your resume / README)

# %%
print("=" * 44)
print(f"Gestures:             {', '.join(LABELS)}")
print(f"Recordings:           {len(X_raw)} ({len(X_test)} held out for testing)")
print(f"Parameters:           {model.count_params():,}")
print(f"Float test accuracy:  {float_acc * 100:.1f}%")
print(f"Int8 test accuracy:   {int8_acc * 100:.1f}%")
print(f"Int8 model size:      {len(tflite_int8) / 1024:.1f} KB "
      f"({len(tflite_float) / len(tflite_int8):.1f}x smaller than float)")
print("=" * 44)
print("Next: open 3_deploy/gesture_classifier in Arduino and upload.")
