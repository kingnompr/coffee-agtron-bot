"""
train_model.py
==============
Training MobileNetV2 untuk Estimasi Skor Agtron Biji Kopi
Menggunakan ruang warna CIELAB dan pendekatan regresi numerik.

Paper  : Estimasi Skor Agtron Biji Kopi Menggunakan MobileNetV2
         Berbasis Ruang Warna CIELAB pada Bot Telegram
Penulis: Nomensen Melkisedek Pardosi
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam
from skimage import color
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import cv2

# ─────────────────────────────────────────────
# KONSTANTA
# ─────────────────────────────────────────────
IMG_SIZE    = 224          # Input MobileNetV2
BATCH_SIZE  = 32
EPOCHS      = 20
LR          = 0.0001

# Mapping kategori → rentang skor Agtron (nilai tengah dipakai sebagai label regresi)
# Referensi: SCAA Agtron Color Standard
CATEGORY_AGTRON = {
    "green":  95.0,   # belum disangrai, sangat terang
    "light":  75.0,   # light roast
    "medium": 55.0,   # medium roast
    "dark":   35.0,   # dark roast
}

# ─────────────────────────────────────────────
# PREPROCESSING: RGB → CIELAB
# ─────────────────────────────────────────────

def rgb_to_lab_array(img_rgb: np.ndarray) -> np.ndarray:
    """
    Konversi citra RGB [0-255] uint8 ke ruang warna CIELAB,
    lalu normalisasi ke [-1, 1] agar sesuai input MobileNetV2.
      L*  : [0, 100]   → dinormalisasi ke [-1, 1]
      a*  : [-128,127] → dinormalisasi ke [-1, 1]
      b*  : [-128,127] → dinormalisasi ke [-1, 1]
    """
    img_float = img_rgb.astype(np.float32) / 255.0
    lab = color.rgb2lab(img_float)          # skimage mengembalikan float64

    # Normalisasi ke [-1, 1]
    lab[:, :, 0] = (lab[:, :, 0] / 50.0) - 1.0       # L*
    lab[:, :, 1] = lab[:, :, 1] / 128.0               # a*
    lab[:, :, 2] = lab[:, :, 2] / 128.0               # b*

    return lab.astype(np.float32)


def load_image_lab(path: str) -> np.ndarray:
    """Baca gambar dari disk, resize ke 224×224, konversi ke CIELAB."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Gambar tidak ditemukan: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return rgb_to_lab_array(img)

# ─────────────────────────────────────────────
# LOAD DATASET
# ─────────────────────────────────────────────

def load_dataset(dataset_dir: str):
    """
    Struktur folder dataset yang diharapkan (sesuai Kaggle):
        dataset_dir/
            green/   *.jpg
            light/   *.jpg
            medium/  *.jpg
            dark/    *.jpg

    Mengembalikan (X, y) dimana:
        X : np.ndarray (N, 224, 224, 3)  – citra CIELAB
        y : np.ndarray (N,)              – skor Agtron numerik
    """
    X, y = [], []

    for category, agtron_score in CATEGORY_AGTRON.items():
        cat_dir = os.path.join(dataset_dir, category)
        if not os.path.isdir(cat_dir):
            print(f"[WARN] Folder tidak ditemukan: {cat_dir}")
            continue

        files = [f for f in os.listdir(cat_dir)
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))]

        print(f"  Kategori '{category}': {len(files)} gambar  →  Agtron ≈ {agtron_score}")

        for fname in files:
            fpath = os.path.join(cat_dir, fname)
            try:
                lab_img = load_image_lab(fpath)
                X.append(lab_img)
                y.append(agtron_score)
            except Exception as e:
                print(f"    [SKIP] {fname}: {e}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    print(f"\nTotal dataset: {len(X)} gambar")
    return X, y

# ─────────────────────────────────────────────
# ARSITEKTUR MODEL
# ─────────────────────────────────────────────

def build_model() -> Model:
    """
    MobileNetV2 (pretrained ImageNet) + Regression Head untuk Agtron score.
    Output: satu neuron linear (skor 0–100).
    """
    base_model = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )
    # Freeze base layers; fine-tuning bisa dilakukan setelah epoch awal
    base_model.trainable = False

    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    # Regression output – linear activation, rentang 0–100
    outputs = layers.Dense(1, activation="linear", name="agtron_score")(x)

    model = Model(inputs, outputs, name="MobileNetV2_Agtron_CIELAB")
    return model

# ─────────────────────────────────────────────
# CUSTOM METRIC: MAE
# ─────────────────────────────────────────────

def mae_metric(y_true, y_pred):
    return tf.reduce_mean(tf.abs(y_true - y_pred))

# ─────────────────────────────────────────────
# VISUALISASI TRAINING
# ─────────────────────────────────────────────

def plot_training(history, save_path="training_history.png"):
    plt.figure(figsize=(10, 5))
    plt.plot(history.history["mae_metric"], marker="o", label="Training MAE")
    if "val_mae_metric" in history.history:
        plt.plot(history.history["val_mae_metric"], marker="s", label="Validation MAE")
    plt.title("Grafik Konvergensi Pelatihan Model (MAE vs Epoch)")
    plt.xlabel("Epoch")
    plt.ylabel("Mean Absolute Error (MAE)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"[INFO] Grafik disimpan: {save_path}")

# ─────────────────────────────────────────────
# MAIN TRAINING
# ─────────────────────────────────────────────

def train(dataset_dir: str, output_model: str = "agtron_model.keras"):
    print("=" * 55)
    print("  Training MobileNetV2 Estimasi Skor Agtron (CIELAB)")
    print("=" * 55)

    # 1. Load & split dataset
    print("\n[1] Memuat dataset...")
    X, y = load_dataset(dataset_dir)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print(f"  Train : {len(X_train)} | Test : {len(X_test)}")

    # 2. Build model
    print("\n[2] Membangun model...")
    model = build_model()
    model.compile(
        optimizer=Adam(learning_rate=LR),
        loss="mean_absolute_error",
        metrics=[mae_metric]
    )
    model.summary()

    # 3. Training
    print(f"\n[3] Training {EPOCHS} epoch...")
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6
        )
    ]

    history = model.fit(
        X_train, y_train,
        validation_split=0.15,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    # 4. Evaluasi
    print("\n[4] Evaluasi pada data test...")
    test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
    print(f"  Test MAE  : {test_mae:.2f}")
    print(f"  Test Loss : {test_loss:.2f}")

    # 5. Simpan model
    model.save(output_model)
    print(f"\n[5] Model disimpan: {output_model}")

    # 6. Plot
    plot_training(history)

    return model, history


# ─────────────────────────────────────────────
# FINE-TUNING (Opsional – jalankan setelah train())
# ─────────────────────────────────────────────

def fine_tune(model_path: str, X_train, y_train, X_test, y_test,
              fine_tune_at: int = 100, epochs: int = 10):
    """
    Buka sebagian layer base MobileNetV2 untuk fine-tuning lanjutan.
    fine_tune_at: layer ke-N dan seterusnya akan di-unfreeze.
    """
    model = tf.keras.models.load_model(
        model_path, custom_objects={"mae_metric": mae_metric}
    )
    base = model.get_layer("mobilenetv2_1.00_224")
    base.trainable = True

    for layer in base.layers[:fine_tune_at]:
        layer.trainable = False

    model.compile(
        optimizer=Adam(learning_rate=LR / 10),
        loss="mean_absolute_error",
        metrics=[mae_metric]
    )

    history_ft = model.fit(
        X_train, y_train,
        validation_split=0.15,
        epochs=epochs,
        batch_size=BATCH_SIZE,
        verbose=1
    )

    test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
    print(f"[Fine-tune] Test MAE: {test_mae:.2f}")
    model.save("agtron_model_finetuned.keras")
    return model


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Training Agtron Score Estimator")
    parser.add_argument(
        "--dataset", type=str, default="dataset",
        help="Path folder dataset (default: ./dataset)"
    )
    parser.add_argument(
        "--output", type=str, default="agtron_model.keras",
        help="Nama file model output (default: agtron_model.keras)"
    )
    args = parser.parse_args()

    train(dataset_dir=args.dataset, output_model=args.output)
