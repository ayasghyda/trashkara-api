"""
main.py — TrashKara FastAPI
============================
REST API untuk klasifikasi sampah dan chatbox upcycling.

Cara menjalankan:
  uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

Swagger UI: http://localhost:8000/docs
Health    : http://localhost:8000/health
"""

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from api.inference import classify_waste, warm_up
from api.chatbox import chatbox_upcycling, generate_upcycling_guide


# =============================================================================
#  LIFESPAN — pre-load model saat startup
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load model dan tabular lookup saat server start."""
    warm_up()
    yield
    # Cleanup jika diperlukan bisa ditambah di sini


# =============================================================================
#  INISIALISASI APP
# =============================================================================

app = FastAPI(
    title       = "Trashkara API",
    description = (
        "🗑️ **Trashkara** — Intelligent Waste Classifier & Generative Upcycling Assistant\n\n"
        "Endpoint utama:\n"
        "- `POST /classify` — Upload foto sampah → dapat kategori + info tabular\n"
        "- `POST /classify/guide` — Upload foto + dapat panduan upcycling dari AI\n"
        "- `POST /chat` — Chatbox interaktif seputar pengelolaan sampah\n"
        "- `GET  /health` — Cek status server"
    ),
    version     = "1.0.0",
    lifespan    = lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],   # Ganti dengan domain frontend saat production
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)


# =============================================================================
#  SCHEMA REQUEST / RESPONSE
# =============================================================================

class Top3Item(BaseModel):
    label     : str
    confidence: float

class ClassifyResponse(BaseModel):
    level_1           : str
    level_1_confidence: float
    level_2           : str
    level_2_confidence: float
    top3_level_2      : list[Top3Item]
    tabular_info      : dict
    upcycling_guide   : Optional[str] = None
    low_confidence    : bool

class ChatRequest(BaseModel):
    message     : str
    waste_type  : Optional[str]  = None   # nama folder, e.g. "botol_mineral"
    category    : Optional[str]  = None   # L1 kategori, e.g. "Anorganik"
    history     : Optional[list] = None   # list OpenAI-format messages

class ChatResponse(BaseModel):
    reply  : str
    history: list


# =============================================================================
#  HELPER
# =============================================================================

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}

async def _read_and_validate_image(file: UploadFile) -> bytes:
    """Baca bytes dari UploadFile dan validasi content-type."""
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code = 400,
            detail      = f"Format tidak didukung: {file.content_type}. Gunakan JPEG, PNG, atau WebP."
        )
    return await file.read()


# =============================================================================
#  ENDPOINTS
# =============================================================================

@app.get("/health", tags=["Utility"])
def health_check():
    """Cek apakah API berjalan normal."""
    return {
        "status" : "healthy",
        "model"  : "HierarchicalWasteClassifier",
        "version": "1.0.0",
    }


@app.post(
    "/classify",
    response_model = ClassifyResponse,
    tags           = ["Klasifikasi"],
    summary        = "Klasifikasi gambar sampah (tanpa panduan AI)",
)
async def classify_endpoint(
    file          : UploadFile = File(..., description="Foto sampah (JPEG/PNG/WebP)"),
    include_guide : bool       = Query(False, description="Set true untuk dapat panduan upcycling AI"),
):
    """
    Upload gambar sampah → dapat:
    - Kategori utama (Organik / Anorganik / B3)
    - Sub-kategori (47 jenis sampah)
    - Info tabular: nilai jual, metode pengolahan, emisi CO2, dll.
    - Opsional: panduan upcycling dari Groq AI
    """
    image_bytes = await _read_and_validate_image(file)

    try:
        result = classify_waste(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inferensi gagal: {e}")

    guide = None
    if include_guide:
        try:
            guide = generate_upcycling_guide(result)
        except Exception as e:
            guide = f"⚠️ Gagal generate panduan: {e}"

    return ClassifyResponse(
        level_1            = result["level_1"],
        level_1_confidence = result["level_1_conf"],
        level_2            = result["level_2"],
        level_2_confidence = result["level_2_conf"],
        top3_level_2       = result["top3_level_2"],
        tabular_info       = result["tabular_info"],
        upcycling_guide    = guide,
        low_confidence     = result["low_confidence"],
    )


@app.post(
    "/classify/guide",
    tags    = ["Klasifikasi"],
    summary = "Klasifikasi + panduan upcycling lengkap dari AI",
)
async def classify_with_guide_endpoint(
    file: UploadFile = File(..., description="Foto sampah (JPEG/PNG/WebP)"),
):
    """
    Shortcut endpoint: sama dengan `/classify?include_guide=true`.
    Upload gambar → dapat klasifikasi + panduan upcycling AI sekaligus.
    """
    image_bytes = await _read_and_validate_image(file)

    try:
        result = classify_waste(image_bytes)
        guide  = generate_upcycling_guide(result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return ClassifyResponse(
        level_1            = result["level_1"],
        level_1_confidence = result["level_1_conf"],
        level_2            = result["level_2"],
        level_2_confidence = result["level_2_conf"],
        top3_level_2       = result["top3_level_2"],
        tabular_info       = result["tabular_info"],
        upcycling_guide    = guide,
        low_confidence     = result["low_confidence"],
    )


@app.post(
    "/chat",
    response_model = ChatResponse,
    tags           = ["Chatbox"],
    summary        = "Chatbox interaktif pengelolaan sampah",
)
def chat_endpoint(req: ChatRequest):
    """
    Kirim pesan ke Trashkara AI Assistant.

    - Kalau ada `waste_type`, AI akan menjawab dalam konteks jenis sampah tersebut.
    - Kirim `history` dari respons sebelumnya untuk melanjutkan percakapan multi-turn.
    - Kembalikan `history` yang diperbarui untuk dikirim lagi di request berikutnya.

    Contoh body request:
    ```json
    {
      "message": "Berapa harga jual botol mineral bekas?",
      "waste_type": "botol_mineral",
      "category": "Anorganik",
      "history": []
    }
    ```
    """
    # Bangun pseudo-classification_result dari waste_type jika diberikan
    ctx_result = None
    if req.waste_type:
        from api.inference import load_tabular_lookup
        lookup = load_tabular_lookup()
        ctx_result = {
            "level_1"       : req.category or "Anorganik",
            "level_2"       : req.waste_type,
            "level_1_conf"  : 1.0,
            "low_confidence": False,
            "tabular_info"  : lookup.get(req.waste_type, {}),
        }

    try:
        reply, new_history = chatbox_upcycling(
            user_message          = req.message,
            classification_result = ctx_result,
            chat_history          = req.history,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return ChatResponse(reply=reply, history=new_history)
