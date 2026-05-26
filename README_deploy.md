# 🗑️ TrashKara — Panduan Deployment

> Dokumen ini untuk **AI Engineer** (setup model) dan **Fullstack Developer** (integrasi API).

---

## 📁 Struktur Folder

```
TrashKara/
│
├── api/
│   ├── __init__.py
│   ├── main.py          ← FastAPI (endpoint utama)
│   ├── inference.py     ← load model + classify_waste()
│   └── chatbox.py       ← Groq chatbox + generate_upcycling_guide()
│
├── model/               ← diisi AI Engineer setelah training
│   ├── trashkara_classifier.keras
│   ├── trashkara_saved_model/
│   ├── model_metadata.json
│   ├── label_encoder_l1.pkl
│   └── label_encoder_l2.pkl
│
├── data/
│   └── data_tabular.csv
│
├── logs/                ← TensorBoard logs (AI Engineer only)
│
├── .env                 ← BUAT SENDIRI dari .env.example
├── .env.example         ← template .env
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README_deploy.md     ← file ini
```

---

## 🤖 Untuk AI Engineer

### 1. Setelah training selesai di Colab, download file ini:

```
trashkara_models/
  ├── trashkara_classifier.keras   ← wajib
  ├── trashkara_saved_model/       ← wajib (folder, bukan file)
  ├── model_metadata.json          ← wajib
label_encoder_l1.pkl               ← wajib
label_encoder_l2.pkl               ← wajib
data_tabular.csv                   ← wajib
logs/                              ← opsional (TensorBoard)
```

### 2. Taruh di folder yang benar:

```bash
# Model → folder model/
cp trashkara_classifier.keras     TrashKara/model/
cp -r trashkara_saved_model/      TrashKara/model/
cp model_metadata.json            TrashKara/model/
cp label_encoder_l1.pkl           TrashKara/model/
cp label_encoder_l2.pkl           TrashKara/model/

# CSV → folder data/
cp data_tabular.csv               TrashKara/data/

# TensorBoard logs (opsional)
cp -r logs/                       TrashKara/logs/
```

### 3. Cek TensorBoard (opsional)

```bash
tensorboard --logdir logs/
# Buka: http://localhost:6006
```

---

## 🌐 Untuk Fullstack Developer

### 1. Clone repo dan masuk folder

```bash
git clone <repo-url>
cd TrashKara
```

### 2. Buat virtual environment (direkomendasikan)

```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# Mac/Linux:
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Setup file `.env`

```bash
cp .env.example .env
```

Buka `.env` dan isi API key:
```
GROQ_API_KEY=gsk_xxxxx   ← wajib (minta ke AI Engineer atau daftar sendiri)
GEMINI_API_KEY=AIza...   ← opsional
```

> 🔑 Daftar Groq gratis di: https://console.groq.com

### 5. Jalankan server

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

Server berjalan di: **http://localhost:8000**

---

## 📡 Endpoint API

### `GET /health`
Cek status server.

**Response:**
```json
{ "status": "healthy", "model": "HierarchicalWasteClassifier", "version": "1.0.0" }
```

---

### `POST /classify`
Upload foto sampah → dapat hasil klasifikasi.

**Request:** `multipart/form-data`
- `file` — foto sampah (JPEG/PNG/WebP)
- `include_guide` *(opsional, default false)* — tambahkan panduan AI

**Response:**
```json
{
  "level_1": "Anorganik",
  "level_1_confidence": 0.97,
  "level_2": "botol_mineral",
  "level_2_confidence": 0.89,
  "top3_level_2": [
    { "label": "botol_mineral", "confidence": 0.89 },
    { "label": "gelas_plastik", "confidence": 0.06 },
    { "label": "botol_sabun",   "confidence": 0.03 }
  ],
  "tabular_info": {
    "Nama Sampah": "Botol Mineral (PET)",
    "Nilai Jual": "Rp 3.000–5.000/kg",
    "Metode Pengolahan": "Jual ke pengepul / bank sampah",
    ...
  },
  "upcycling_guide": null,
  "low_confidence": false
}
```

---

### `POST /classify/guide`
Upload foto → klasifikasi + panduan upcycling AI sekaligus.

**Request:** `multipart/form-data`
- `file` — foto sampah

**Response:** sama seperti `/classify` tapi `upcycling_guide` berisi teks panduan.

---

### `POST /chat`
Chatbox interaktif pengelolaan sampah.

**Request:**
```json
{
  "message": "Berapa harga jual botol mineral bekas?",
  "waste_type": "botol_mineral",
  "category": "Anorganik",
  "history": []
}
```

**Response:**
```json
{
  "reply": "Botol mineral PET biasanya dihargai Rp 3.000–5.000/kg...",
  "history": [
    { "role": "user",      "content": "Berapa harga jual..." },
    { "role": "assistant", "content": "Botol mineral PET..." }
  ]
}
```

> 💡 Simpan `history` dari response, kirimkan kembali di request berikutnya untuk percakapan multi-turn.

---

## 🐳 Deployment dengan Docker (Opsional)

```bash
# Build image
docker build -t trashkara-api .

# Jalankan container
docker run -p 8000:8000 --env-file .env trashkara-api
```

---

## 🔗 Integrasi Frontend (Contoh JavaScript/React)

```javascript
// Klasifikasi gambar
const formData = new FormData();
formData.append('file', imageFile);

const res = await fetch('http://localhost:8000/classify', {
  method: 'POST',
  body: formData,
});
const result = await res.json();
console.log(result.level_1, result.tabular_info);

// Chatbox
const chatRes = await fetch('http://localhost:8000/chat', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    message: userInput,
    waste_type: result.level_2,
    history: chatHistory,   // simpan dan kirim balik setiap request
  }),
});
const { reply, history } = await chatRes.json();
setChatHistory(history);    // update state history
```

---

## ❓ Troubleshooting

| Error | Solusi |
|-------|--------|
| `FileNotFoundError: model_metadata.json` | Pastikan folder `model/` sudah diisi AI Engineer |
| `GROQ_API_KEY tidak ditemukan` | Cek file `.env`, pastikan tidak ada typo |
| `422 Unprocessable Entity` | Format file salah, harus JPEG/PNG/WebP |
| `500 Inferensi gagal` | Model belum di-load atau path salah |
| Port 8000 sudah dipakai | Ganti port: `uvicorn api.main:app --port 8001` |
