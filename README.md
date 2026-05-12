# ☕ CoffeeAgtronBot

<div align="center">

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-orange?logo=tensorflow)
![Telegram](https://img.shields.io/badge/Telegram-Bot-2CA5E0?logo=telegram)
![License](https://img.shields.io/badge/License-MIT-green)

**Estimasi Skor Agtron Biji Kopi menggunakan MobileNetV2 + CIELAB pada Bot Telegram**

*Nomensen Melkisedek Pardosi — Telkom University Jakarta (2026)*

</div>

---

## 📌 Tentang Proyek

Sistem ini menggunakan arsitektur **MobileNetV2** dengan preprocessing ruang warna **CIELAB (L\*a\*b\*)** untuk mengestimasi **Skor Agtron** biji kopi secara otomatis melalui **Bot Telegram**.

Skor Agtron adalah standar industri berbasis spektrofotometri dengan rentang nilai 0 (sangat gelap) hingga 100 (sangat terang) yang merepresentasikan tingkat kematangan sangrai biji kopi.

### ✨ Keunggulan Sistem
- ✅ Estimasi numerik presisi (bukan sekadar kategori)
- ✅ Tahan terhadap variasi pencahayaan (CIELAB)
- ✅ Waktu respons < 2 detik per gambar
- ✅ Aksesibel via Telegram tanpa instalasi tambahan
- ✅ Kompatibel Python 3.13 (Monkey Patching)

---

## 📊 Hasil Evaluasi

| Skenario Pengujian | Akurasi | MAE (Agtron) |
|---|---|---|
| Data Internal (Kaggle) | 98.50% | 9.79 |
| Data Eksternal (Latar Netral) | 85.60% | 10.2 |
| Data Eksternal (Latar Berwarna) | < 50% | > 40.0 |

---

## 🗂️ Struktur Proyek

```
coffee-agtron-bot/
├── 📄 train_model.py     # Training MobileNetV2 + CIELAB
├── 🤖 bot.py             # Bot Telegram (Monkey Patching Python 3.13)
├── 📋 requirements.txt   # Dependensi
└── 📖 README.md          # Dokumentasi
```

> ⚠️ `dataset/`, `agtron_model.keras`, dan `.env` tidak disertakan di repo ini.

---

## 🚀 Cara Penggunaan

### 1. Clone & Install

```bash
git clone https://github.com/kingnompr/coffee-agtron-bot.git
cd coffee-agtron-bot

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

pip install -r requirements.txt
```

### 2. Download Dataset

Dataset tersedia di Kaggle:
🔗 [Coffee Bean Dataset - Resized 224x224](https://www.kaggle.com/datasets/gpiosenka/coffee-bean-dataset-resized-224-x-224/data)

Susun folder dataset:
```
dataset/
├── green/
├── light/
├── medium/
└── dark/
```

### 3. Training Model

```bash
python train_model.py --dataset ./dataset
```

### 4. Setup Bot Telegram

Buat file `.env` di folder proyek:
```
TELEGRAM_BOT_TOKEN=token_dari_botfather
MODEL_PATH=agtron_model.keras
```

### 5. Jalankan Bot

```bash
python bot.py
```

---

## ☕ Skala Skor Agtron

| Skor | Kategori | Karakteristik |
|---|---|---|
| 🟢 80–100 | Green / Mentah | Belum disangrai |
| 🟡 60–79 | Light Roast | Asam tinggi, aroma bunga/buah |
| 🟠 45–59 | Medium Roast | Seimbang asam dan pahit |
| 🟤 25–44 | Dark Roast | Pahit dominan, aroma smoky |
| ⚫ 0–24 | Very Dark Roast | Sangat pahit, hampir gosong |

---

## 🔬 Metodologi

```
Gambar Biji Kopi
      ↓
Resize 224×224
      ↓
RGB → CIELAB (L*a*b*)
      ↓
MobileNetV2 (pretrained ImageNet)
      ↓
Regression Head
      ↓
Skor Agtron (0–100)
```

---

## 📚 Referensi

- Pardosi, N. M. (2026). *Estimasi Skor Agtron Biji Kopi Menggunakan MobileNetV2 Berbasis Ruang Warna CIELAB pada Bot Telegram*. Met. Lit. Ta. Tul.
- Dataset: [Kaggle - Coffee Bean Dataset](https://www.kaggle.com/datasets/gpiosenka/coffee-bean-dataset-resized-224-x-224/data)

---

<div align="center">
Made with ☕ by <a href="https://github.com/kingnompr">Nomensen Melkisedek Pardosi</a>
</div>
