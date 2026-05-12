"""
bot.py
======
Bot Telegram "CoffeeAgtronBot" – Estimasi Skor Agtron Biji Kopi
Menggunakan MobileNetV2 + CIELAB preprocessing.

Kompatibel dengan Python 3.13 menggunakan teknik Monkey Patching
untuk mengatasi isu kompatibilitas pustaka python-telegram-bot.

Paper  : Estimasi Skor Agtron Biji Kopi Menggunakan MobileNetV2
         Berbasis Ruang Warna CIELAB pada Bot Telegram
Penulis: Nomensen Melkisedek Pardosi
"""

# ─────────────────────────────────────────────
# MONKEY PATCHING – Python 3.13 Compatibility
# ─────────────────────────────────────────────
# Python 3.13 menghapus beberapa atribut dari modul `collections` dan `inspect`
# yang masih dipakai oleh versi lama python-telegram-bot.
# Patch ini harus dipanggil SEBELUM import telegram.

import collections
import collections.abc

# Patch 1: Kembalikan alias yang dihapus di Python 3.10+
for _name in ("Callable", "Mapping", "MutableMapping", "Sequence",
              "MutableSequence", "Iterable", "Iterator", "Generator",
              "AsyncGenerator", "Awaitable", "Coroutine"):
    if not hasattr(collections, _name):
        setattr(collections, _name, getattr(collections.abc, _name))

# Patch 2: inspect.getargspec dihapus di Python 3.11+
import inspect
if not hasattr(inspect, "getargspec"):
    def _getargspec(func):
        sig   = inspect.getfullargspec(func)
        return inspect.ArgSpec(sig.args, sig.varargs, sig.varkw, sig.defaults)
    inspect.getargspec = _getargspec

from dotenv import load_dotenv
load_dotenv()
# ─────────────────────────────────────────────
# IMPORT UTAMA
# ─────────────────────────────────────────────

import os
import io
import logging
import time
import numpy as np
import cv2
from skimage import color as skcolor
import tensorflow as tf
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes,
)

# ─────────────────────────────────────────────
# KONFIGURASI
# ─────────────────────────────────────────────

BOT_TOKEN  = os.getenv("TELEGRAM_BOT_TOKEN", "MASUKKAN_TOKEN_ANDA_DI_SINI")
MODEL_PATH = os.getenv("MODEL_PATH", "agtron_model.keras")
IMG_SIZE   = 224

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# LOAD MODEL (sekali saat startup)
# ─────────────────────────────────────────────

def mae_metric(y_true, y_pred):
    """Custom metric – harus di-register saat load model."""
    return tf.reduce_mean(tf.abs(y_true - y_pred))


logger.info(f"Memuat model dari: {MODEL_PATH}")
model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={"mae_metric": mae_metric}
)
logger.info("Model berhasil dimuat.")

# ─────────────────────────────────────────────
# PREPROCESSING: RGB → CIELAB
# ─────────────────────────────────────────────

def preprocess_image(img_bytes: bytes) -> np.ndarray:
    """
    Konversi bytes gambar → CIELAB tensor siap prediksi.
    Returns: np.ndarray shape (1, 224, 224, 3)
    """
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    # RGB [0-255] → CIELAB
    img_float = img.astype(np.float32) / 255.0
    lab = skcolor.rgb2lab(img_float).astype(np.float32)

    # Normalisasi ke [-1, 1]
    lab[:, :, 0] = (lab[:, :, 0] / 50.0) - 1.0   # L*
    lab[:, :, 1] =  lab[:, :, 1] / 128.0           # a*
    lab[:, :, 2] =  lab[:, :, 2] / 128.0           # b*

    return np.expand_dims(lab, axis=0)   # (1, 224, 224, 3)

# ─────────────────────────────────────────────
# INFERENSI & INTERPRETASI SKOR
# ─────────────────────────────────────────────

def interpret_agtron(score: float) -> dict:
    """
    Kembalikan kategori, emoji, dan deskripsi berdasarkan skor Agtron.
    Referensi rentang: SCAA Agtron Color Standard.
    """
    score = float(np.clip(score, 0, 100))

    if score >= 80:
        return {"kategori": "Green (Mentah)",  "emoji": "🟢",
                "deskripsi": "Biji belum disangrai. Skor sangat tinggi."}
    elif score >= 60:
        return {"kategori": "Light Roast",     "emoji": "🟡",
                "deskripsi": "Sangrai ringan. Rasa asam tinggi, aroma bunga/buah menonjol."}
    elif score >= 45:
        return {"kategori": "Medium Roast",    "emoji": "🟠",
                "deskripsi": "Sangrai sedang. Keseimbangan rasa asam & pahit yang baik."}
    elif score >= 25:
        return {"kategori": "Dark Roast",      "emoji": "🟤",
                "deskripsi": "Sangrai gelap. Rasa pahit dominan, aroma smoky/cokelat."}
    else:
        return {"kategori": "Very Dark Roast", "emoji": "⚫",
                "deskripsi": "Sangrai sangat gelap. Pahit intens, hampir gosong."}


def predict_agtron(img_bytes: bytes) -> dict:
    """
    Pipeline lengkap: bytes → preprocessing → prediksi → interpretasi.
    Returns dict berisi skor, kategori, dan waktu inferensi.
    """
    t0 = time.perf_counter()
    tensor   = preprocess_image(img_bytes)
    raw_pred = model.predict(tensor, verbose=0)
    score    = float(raw_pred[0][0])
    elapsed  = time.perf_counter() - t0

    info = interpret_agtron(score)
    return {
        "score"    : round(score, 2),
        "kategori" : info["kategori"],
        "emoji"    : info["emoji"],
        "deskripsi": info["deskripsi"],
        "waktu_ms" : round(elapsed * 1000, 1),
    }

# ─────────────────────────────────────────────
# HANDLER TELEGRAM
# ─────────────────────────────────────────────

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handler perintah /start."""
    nama = update.effective_user.first_name or "Sobat Kopi"
    pesan = (
        f"☕ Halo, *{nama}*! Selamat datang di *CoffeeAgtronBot*.\n\n"
        "Bot ini mampu mengestimasi *Skor Agtron* biji kopi dari foto "
        "menggunakan model AI MobileNetV2 berbasis ruang warna CIELAB.\n\n"
        "📌 *Cara pakai:*\n"
        "  1️⃣ Kirim foto biji kopi (pastikan latar belakang netral)\n"
        "  2️⃣ Bot akan memproses & mengembalikan skor Agtron + kategori roasting\n\n"
        "📎 *Perintah tersedia:*\n"
        "  /start – Tampilkan pesan ini\n"
        "  /help  – Panduan pengambilan foto\n"
        "  /info  – Tentang sistem\n\n"
        "Kirim foto sekarang untuk mencoba! 📸"
    )
    await update.message.reply_text(pesan, parse_mode="Markdown")


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handler perintah /help."""
    pesan = (
        "📸 *Tips Pengambilan Foto yang Baik:*\n\n"
        "✅ Gunakan *latar belakang putih atau abu-abu netral*\n"
        "✅ Pastikan *pencahayaan merata* (hindari bayangan keras)\n"
        "✅ Foto dari *atas langsung* (sudut 90°)\n"
        "✅ Biji kopi *mengisi sebagian besar frame*\n"
        "✅ Gunakan *pencahayaan alami* atau lampu putih\n\n"
        "❌ Hindari:\n"
        "  • Latar belakang berwarna warni\n"
        "  • Pantulan cahaya (oil glare) pada biji dark roast\n"
        "  • Foto blur atau terlalu gelap\n\n"
        "⚠️ Akurasi terbaik dicapai pada kondisi pencahayaan terkontrol."
    )
    await update.message.reply_text(pesan, parse_mode="Markdown")


async def cmd_info(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handler perintah /info."""
    pesan = (
        "🔬 *Tentang CoffeeAgtronBot*\n\n"
        "*Model:* MobileNetV2 + Regression Head\n"
        "*Preprocessing:* Ruang Warna CIELAB (L\\*a\\*b\\*)\n"
        "*Metrik:* Mean Absolute Error (MAE) = 9,79\n"
        "*Waktu Respons:* < 2 detik per gambar\n"
        "*Platform:* Python 3.13 + Telegram Bot API\n\n"
        "*Skala Skor Agtron:*\n"
        "  🟢 80–100 : Green / Mentah\n"
        "  🟡 60–79  : Light Roast\n"
        "  🟠 45–59  : Medium Roast\n"
        "  🟤 25–44  : Dark Roast\n"
        "  ⚫ 0–24   : Very Dark Roast\n\n"
        "📄 Penelitian: Pardosi, N. M. (2026)"
    )
    await update.message.reply_text(pesan, parse_mode="Markdown")


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Handler utama: terima foto → prediksi → kirim hasil ke pengguna.
    """
    await update.message.reply_text("⏳ Menganalisis citra biji kopi...")

    try:
        # Ambil foto resolusi tertinggi
        photo   = update.message.photo[-1]
        file    = await photo.get_file()
        buf     = io.BytesIO()
        await file.download_to_memory(buf)
        img_bytes = buf.getvalue()

        # Prediksi
        hasil = predict_agtron(img_bytes)

        # Format respons
        respons = (
            f"{hasil['emoji']} *Hasil Prediksi Agtron*\n\n"
            f"📊 *Skor Agtron* : `{hasil['score']}`\n"
            f"☕ *Kategori*    : {hasil['kategori']}\n"
            f"📝 *Deskripsi*   : {hasil['deskripsi']}\n"
            f"⏱️ *Waktu*       : {hasil['waktu_ms']} ms\n\n"
            "─────────────────────────\n"
            "💡 _Pastikan foto memiliki latar belakang netral "
            "untuk akurasi terbaik._"
        )
        await update.message.reply_text(respons, parse_mode="Markdown")
        logger.info(
            f"Prediksi: skor={hasil['score']} | "
            f"kategori={hasil['kategori']} | {hasil['waktu_ms']}ms"
        )

    except Exception as exc:
        logger.error(f"Error saat prediksi: {exc}", exc_info=True)
        await update.message.reply_text(
            "❌ Terjadi kesalahan saat memproses gambar.\n"
            "Pastikan gambar valid dan coba lagi."
        )


async def handle_non_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Balas pesan teks / dokumen bukan foto."""
    await update.message.reply_text(
        "📸 Silakan kirim *foto* biji kopi untuk dianalisis.\n"
        "Gunakan /help untuk panduan pengambilan foto.",
        parse_mode="Markdown"
    )

# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

def main():
    if BOT_TOKEN == "MASUKKAN_TOKEN_ANDA_DI_SINI":
        raise ValueError(
            "Token bot belum diatur!\n"
            "Set environment variable: export TELEGRAM_BOT_TOKEN='token_anda'"
        )

    app = Application.builder().token(BOT_TOKEN).build()

    # Daftarkan handler
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help",  cmd_help))
    app.add_handler(CommandHandler("info",  cmd_info))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(
        filters.TEXT | filters.Document.ALL, handle_non_photo
    ))

    logger.info("CoffeeAgtronBot berjalan... Tekan Ctrl+C untuk berhenti.")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
