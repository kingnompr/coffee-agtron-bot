# ☕ CoffeeAgtronBot

> Estimasi Skor Agtron Biji Kopi menggunakan MobileNetV2 + CIELAB pada Bot Telegram  
> Penulis: Nomensen Melkisedek Pardosi — Telkom University Jakarta (2026)

---

## 📁 Struktur Proyek

```
coffee_agtron_bot/
├── train_model.py      # Training MobileNetV2 + CIELAB
├── bot.py              # Bot Telegram (Monkey Patching Python 3.13)
├── requirements.txt    # Dependensi
├── README.md           # Panduan ini
├── dataset/            # Letakkan dataset di sini (lihat Langkah 2)
│   ├── green/
│   ├── light/
│   ├── medium/
│   └── dark/
└── agtron_model.keras  # Model hasil training (dihasilkan otomatis)
```

---

## 🚀 Langkah-langkah Setup

### 1. Persiapan Lingkungan

```bash
# Buat virtual environment
python -m venv venv

# Aktifkan (Linux/Mac)
source venv/bin/activate

# Aktifkan (Windows)
venv\Scripts\activate

# Install semua dependensi
pip install -r requirements.txt
```

### 2. Siapkan Dataset

Dataset diunduh dari Kaggle:  
🔗 https://www.kaggle.com/datasets/gpiosenka/coffee-bean-dataset-resized-224-x-224/data

Setelah diunduh, susun folder seperti ini:

```
dataset/
├── green/     # Biji mentah (±400 gambar)
├── light/     # Light roast (±400 gambar)
├── medium/    # Medium roast (±400 gambar)
└── dark/      # Dark roast (±400 gambar)
```

> Total: 1.600 gambar (sesuai paper)

### 3. Training Model

```bash
# Training dengan folder dataset default
python train_model.py

# Atau tentukan path dataset dan nama output
python train_model.py --dataset ./dataset --output agtron_model.keras
```

Proses training akan menghasilkan:
- `agtron_model.keras` — model yang siap dipakai
- `training_history.png` — grafik MAE vs Epoch

**Parameter Training (sesuai paper):**
| Parameter    | Nilai       |
|-------------|-------------|
| Optimizer    | Adam        |
| Learning Rate| 0.0001      |
| Batch Size   | 32          |
| Epoch        | 20          |
| Input Size   | 224 × 224   |
| Target MAE   | < 10.0      |

### 4. Buat Bot Telegram

1. Buka Telegram, cari **@BotFather**
2. Ketik `/newbot` dan ikuti instruksinya
3. Salin **token** yang diberikan

### 5. Jalankan Bot

```bash
# Set token sebagai environment variable (DIREKOMENDASIKAN)
export TELEGRAM_BOT_TOKEN="token_anda_di_sini"
export MODEL_PATH="agtron_model.keras"

python bot.py
```

Atau langsung edit `bot.py` pada baris:
```python
BOT_TOKEN = "token_anda_di_sini"
```

---

## 🤖 Cara Pakai Bot

| Perintah  | Fungsi                          |
|-----------|---------------------------------|
| `/start`  | Pesan sambutan & cara pakai     |
| `/help`   | Tips pengambilan foto           |
| `/info`   | Informasi model & skala Agtron  |
| Kirim foto | Prediksi skor Agtron otomatis  |

**Contoh output bot:**
```
🟤 Hasil Prediksi Agtron

📊 Skor Agtron : 34.85
☕ Kategori    : Dark Roast
📝 Deskripsi   : Sangrai gelap. Rasa pahit dominan, aroma smoky/cokelat.
⏱️ Waktu       : 847 ms
```

---

## ⚙️ Monkey Patching Python 3.13

Python 3.13 menghapus beberapa alias di modul `collections` dan `inspect`
yang masih digunakan oleh versi lama `python-telegram-bot`.

Patch telah diterapkan di bagian atas `bot.py` — **tidak perlu diubah**.
Patch ini akan:
- Mengembalikan alias `collections.Callable`, `collections.Mapping`, dll.
- Memperbaiki `inspect.getargspec` yang dihapus sejak Python 3.11

---

## 📊 Skala Skor Agtron

| Skor      | Kategori        | Karakteristik                          |
|-----------|-----------------|----------------------------------------|
| 80 – 100  | 🟢 Green/Mentah | Belum disangrai                        |
| 60 – 79   | 🟡 Light Roast  | Asam tinggi, aroma bunga/buah          |
| 45 – 59   | 🟠 Medium Roast | Seimbang antara asam dan pahit         |
| 25 – 44   | 🟤 Dark Roast   | Pahit dominan, aroma smoky/cokelat     |
| 0 – 24    | ⚫ Very Dark    | Sangat pahit, hampir gosong            |

---

## ⚠️ Keterbatasan Sistem

Berdasarkan hasil pengujian di paper:

| Skenario Pengujian         | Akurasi | MAE      |
|----------------------------|---------|----------|
| Data Internal (Kaggle)     | 98.50%  | 9.79     |
| Data Eksternal (Latar Netral)  | 85.60%  | 10.2 |
| Data Eksternal (Latar Berwarna)| < 50%  | > 40.0  |

**Rekomendasi:**
- Selalu gunakan **latar belakang putih/abu-abu netral**
- Hindari pantulan cahaya (oil glare) pada biji dark roast
- Gunakan pencahayaan merata dari atas

---

## 📚 Referensi

- Pardosi, N. M. (2026). *Estimasi Skor Agtron Biji Kopi Menggunakan MobileNetV2 Berbasis Ruang Warna CIELAB pada Bot Telegram*. Met. Lit. Ta. Tul.
- Dataset: https://www.kaggle.com/datasets/gpiosenka/coffee-bean-dataset-resized-224-x-224/data
