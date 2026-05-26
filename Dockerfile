# =============================================================
#  Dockerfile — TrashKara API
#  Build : docker build -t trashkara-api .
#  Run   : docker run -p 8000:8000 --env-file .env trashkara-api
# =============================================================

FROM python:3.11-slim

# Metadata
LABEL maintainer="TrashKara Team"
LABEL description="TrashKara Waste Classifier & Upcycling API"

# Hindari prompt interaktif saat install
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# ── Install system dependencies ───────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# ── Install Python dependencies ───────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy source code ──────────────────────────────────────────
COPY api/     ./api/
COPY model/   ./model/
COPY data/    ./data/

# ── Expose port ───────────────────────────────────────────────
EXPOSE 8000

# ── Jalankan server ───────────────────────────────────────────
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
