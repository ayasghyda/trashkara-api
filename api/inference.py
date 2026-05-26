"""
inference.py — TrashKara
========================
Modul untuk load model TensorFlow dan menjalankan klasifikasi gambar sampah.
Dipisah dari main.py agar mudah di-test dan di-maintain.
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image

import tensorflow as tf

# ── Path konfigurasi ─────────────────────────────────────────────────────────
BASE_DIR         = Path(__file__).resolve().parent.parent
MODEL_DIR        = BASE_DIR / "model"
KERAS_PATH       = MODEL_DIR / "trashkara_classifier.keras"
SAVED_MODEL_PATH = MODEL_DIR / "trashkara_saved_model"
METADATA_PATH    = MODEL_DIR / "model_metadata.json"
LE_L1_PATH       = MODEL_DIR / "label_encoder_l1.pkl"
LE_L2_PATH       = MODEL_DIR / "label_encoder_l2.pkl"
CSV_PATH         = BASE_DIR / "data" / "data_tabular.csv"

# ── Konstanta ─────────────────────────────────────────────────────────────────
IMG_SIZE            = (224, 224)
CONFIDENCE_THRESHOLD = 0.5

# ── State global (di-load sekali saat startup) ─────────────────────────────────
_model          = None
_metadata       = None
_tabular_lookup = None


# =============================================================================
#  LOAD FUNGSI
# =============================================================================

# =============================================================================
#  CUSTOM LAYERS — wajib didefinisikan sebelum load model
# =============================================================================

@tf.keras.utils.register_keras_serializable()
class ChannelAttention(tf.keras.layers.Layer):
    def __init__(self, reduction_ratio=16, **kwargs):
        super().__init__(**kwargs)
        self.reduction_ratio = reduction_ratio

    def build(self, input_shape):
        filters = input_shape[-1]
        self.avg_pool = tf.keras.layers.GlobalAveragePooling2D()
        self.max_pool = tf.keras.layers.GlobalMaxPooling2D()
        self.fc1 = tf.keras.layers.Dense(filters // self.reduction_ratio, activation='relu', use_bias=False)
        self.fc2 = tf.keras.layers.Dense(filters, use_bias=False)
        self.sigmoid = tf.keras.layers.Activation('sigmoid')
        super().build(input_shape)

    def call(self, x):
        avg = self.fc2(self.fc1(self.avg_pool(x)))
        max_ = self.fc2(self.fc1(self.max_pool(x)))
        scale = self.sigmoid(avg + max_)
        return x * scale[:, tf.newaxis, tf.newaxis, :]

    def get_config(self):
        config = super().get_config()
        config.update({'reduction_ratio': self.reduction_ratio})
        return config

def load_metadata() -> dict:
    """Load metadata label encoder dari JSON."""
    global _metadata
    if _metadata is None:
        if not METADATA_PATH.exists():
            raise FileNotFoundError(f"❌ model_metadata.json tidak ditemukan di: {METADATA_PATH}")
        with open(METADATA_PATH, "r") as f:
            _metadata = json.load(f)
    return _metadata


def load_model() -> tf.keras.Model:
    """
    Load model TensorFlow. Prioritas:
      1. .keras format  (lebih ringan)
      2. SavedModel format (fallback)
    """
    global _model
    if _model is None:
        if KERAS_PATH.exists():
            print(f"📦 Loading model dari: {KERAS_PATH}")
            _model = tf.keras.models.load_model(str(KERAS_PATH),custom_objects={'ChannelAttention': ChannelAttention},compile=False)
        elif SAVED_MODEL_PATH.exists():
            print(f"📦 Loading model dari SavedModel: {SAVED_MODEL_PATH}")
            _model = tf.keras.models.load_model(str(SAVED_MODEL_PATH),custom_objects={'ChannelAttention': ChannelAttention},compile=False)
        else:
            raise FileNotFoundError(
                f"❌ Model tidak ditemukan!\n"
                f"   Coba cek: {KERAS_PATH}\n"
                f"   Atau    : {SAVED_MODEL_PATH}"
            )
        print("✅ Model berhasil di-load!")
    return _model


def load_tabular_lookup() -> dict:
    """
    Load data_tabular.csv dan buat lookup dict:
      { 'nama_folder' : { 'Nama Sampah': ..., 'Kategori': ..., ... } }
    """
    global _tabular_lookup
    if _tabular_lookup is None:
        if not CSV_PATH.exists():
            print(f"⚠️  data_tabular.csv tidak ditemukan di: {CSV_PATH}. Lookup dinonaktifkan.")
            _tabular_lookup = {}
            return _tabular_lookup

        df = pd.read_csv(CSV_PATH, header=0, on_bad_lines='skip', engine='python', dtype=str)
        df.columns = df.columns.str.replace('\n', ' ').str.strip()

        # Buat kolom Sub Kategori kalau belum ada
        if 'Sub Kategori' not in df.columns:
            df['Sub Kategori'] = df['Nama Folder'].apply(
                lambda x: x.split('_')[1] if isinstance(x, str) and len(x.split('_')) > 1 else 'Lain-lain'
            )

        df['Folder Dataset'] = df['Nama Folder'].str.strip()

        # Kolom yang dipakai untuk lookup
        lookup_cols = [col for col in [
            'Nama Sampah', 'Kategori', 'Sub Kategori',
            'Dapat Terurai', 'Waktu Urai', 'Daur Ulang',
            'Nilai Jual', 'Kesulitan Daur Ulang', 'Potensi Pengolahan',
            'Olahan Sampah', 'Jenis Bahaya', 'Detail Bahaya',
            'Metode Pengolahan', 'Standar Regulasi', 'Emisi CO2e (kg)',
        ] if col in df.columns]

        _tabular_lookup = (
            df[['Folder Dataset'] + lookup_cols]
            .dropna(subset=['Folder Dataset'])
            .drop_duplicates(subset=['Folder Dataset'])
            .set_index('Folder Dataset')
            .to_dict(orient='index')
        )
        print(f"✅ Tabular lookup siap: {len(_tabular_lookup)} jenis sampah.")
    return _tabular_lookup


# =============================================================================
#  PREPROCESSING
# =============================================================================

def preprocess_image(img_path: str) -> np.ndarray:
    """
    Load & preprocess gambar untuk inferensi.
    Returns array shape (1, 224, 224, 3) siap di-feed ke model.
    """
    img = Image.open(img_path).convert("RGB")
    img = img.resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)  # (1, H, W, 3)


def preprocess_bytes(image_bytes: bytes) -> np.ndarray:
    """
    Load & preprocess dari bytes (untuk endpoint FastAPI yang terima upload).
    """
    import io
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


# =============================================================================
#  KLASIFIKASI
# =============================================================================

def classify_waste(
    img_input,                          # str path ATAU bytes
    confidence_threshold: float = CONFIDENCE_THRESHOLD
) -> dict:
    """
    Klasifikasi sampah 2-level + lookup informasi tabular.

    Parameters
    ----------
    img_input : str | bytes
        Path ke file gambar, ATAU bytes dari upload.
    confidence_threshold : float
        Batas confidence untuk flag low_confidence.

    Returns
    -------
    dict dengan key:
        level_1, level_1_conf,
        level_2, level_2_conf,
        top3_level_2,
        tabular_info,
        low_confidence
    """
    model  = load_model()
    meta   = load_metadata()
    lookup = load_tabular_lookup()

    l1_cls = meta['level_1_classes']   # e.g. ['Anorganik', 'B3', 'Organik']
    l2_cls = meta['level_2_classes']   # e.g. ['baterai_AA', 'botol_mineral', ...]

    # Preprocess
    if isinstance(img_input, (str, Path)):
        x = preprocess_image(str(img_input))
    else:
        x = preprocess_bytes(img_input)

    # Inferensi — model returns (l1_logits, l2_logits)
    preds = model(x, training=False)

    # Jaga kompatibilitas: tuple / list / single output
    if isinstance(preds, (list, tuple)) and len(preds) == 2:
        l1_preds, l2_preds = preds
    elif hasattr(preds, 'numpy'):
        raise ValueError("Model hanya return 1 output, harusnya 2")
    else:
        l1_preds, l2_preds = preds[0], preds[1]

    l1_preds = np.array(l1_preds[0])   # shape (num_l1,)
    l2_preds = np.array(l2_preds[0])   # shape (num_l2,)

    # Level 1
    l1_idx  = int(np.argmax(l1_preds))
    l1_conf = float(l1_preds[l1_idx])
    l1_name = l1_cls[l1_idx]

    # Level 2
    l2_idx  = int(np.argmax(l2_preds))
    l2_conf = float(l2_preds[l2_idx])
    l2_name = l2_cls[l2_idx]

    # Top-3 Level 2
    top3_idx   = np.argsort(l2_preds)[::-1][:3]
    top3_level2 = [
        {"label": l2_cls[i], "confidence": round(float(l2_preds[i]), 4)}
        for i in top3_idx
    ]

    # Tabular lookup
    tabular_info = lookup.get(l2_name, {})

    return {
        "level_1"       : l1_name,
        "level_1_conf"  : round(l1_conf, 4),
        "level_2"       : l2_name,
        "level_2_conf"  : round(l2_conf, 4),
        "top3_level_2"  : top3_level2,
        "tabular_info"  : tabular_info,
        "low_confidence": l1_conf < confidence_threshold,
    }


# =============================================================================
#  STARTUP — pre-load semua asset agar request pertama tidak lambat
# =============================================================================

def warm_up():
    """Panggil ini saat app startup untuk pre-load model & lookup."""
    print("🔥 Warming up Trashkara inference engine...")
    load_model()
    load_metadata()
    load_tabular_lookup()
    print("✅ Inference engine siap!")
