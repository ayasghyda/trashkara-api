"""
chatbox.py — TrashKara
=======================
Modul chatbox upcycling berbasis Groq API (llama-3.3-70b-versatile).
Dipisah dari main.py agar mudah di-ganti model / provider AI-nya.
"""

import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

# ── Konfigurasi Groq ──────────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL   = "llama-3.3-70b-versatile"

if not GROQ_API_KEY:
    raise EnvironmentError(
        "❌ GROQ_API_KEY tidak ditemukan!\n"
        "   Pastikan sudah mengisi file .env dengan: GROQ_API_KEY=gsk_..."
    )

groq_client = Groq(api_key=GROQ_API_KEY)

# ── System Prompt ─────────────────────────────────────────────────────────────
TRASHKARA_SYSTEM_PROMPT = """
Kamu adalah Trashkara AI Assistant, asisten pintar yang membantu masyarakat Indonesia
mengelola sampah rumah tangga secara bijak, kreatif, dan bertanggung jawab.

Kamu terintegrasi dengan sistem klasifikasi gambar AI yang mendeteksi 47 jenis sampah
dalam 3 kategori utama:

── ANORGANIK (tidak mudah terurai) ──────────────────────────────────────────
Kaca    : botol_kaca, botol_parfum, cermin_pecah, gelas_kaca, pecahan_kaca, toples_kaca
Plastik : botol_detergen, botol_mineral, botol_sabun, botol_sampo, bungkus_snack,
          gelas_plastik, kantong_kresek, plastik_mika, sedotan_plastik, tutup_botol_plastik
Logam   : aluminium_foil, kaleng_makanan, kaleng_minuman, sendok_garpu_bekas,
          tutup_botol_aluminium
Kertas  : amplop_bekas, buku_bekas, kardus_bekas, kemasan_karton_minuman, sobekan_kertas
Tekstil : baju_bekas, celana_bekas, jaket_bekas, rok_bekas, topi_bekas
Lain-lain: bingkai_foto, lampu_pijar, sandal_jepit_rusak, sepatu_rusak

── B3 (Bahan Berbahaya & Beracun) ───────────────────────────────────────────
Elektronik: TV, charger_HP, earphone_rusak, kabel_listrik_bekas
Baterai   : baterai_AA-AAA, baterai_lithium

── ORGANIK (dapat terurai) ──────────────────────────────────────────────────
Sisa makanan: buah_dan_sayur_busuk, nasi_sisa, roti_berjamur, sisa_lauk_pauk,
              tulang_ayam, tulang_ikan

── PANDUAN HARGA JUAL (estimasi 2024-2025) ──────────────────────────────────
Nilai jual TINGGI:
  • Aluminium foil / kaleng aluminium : Rp 8.000–15.000/kg
  • Kaleng besi / logam besi          : Rp 2.000–4.000/kg
  • Botol kaca bening                 : Rp 500–1.500/kg
  • Kardus / karton bekas             : Rp 1.500–2.500/kg
  • Botol mineral (PET)               : Rp 3.000–5.000/kg
  • Plastik HDPE (detergen, sampo)    : Rp 1.500–3.000/kg
  • Kertas HVS / koran                : Rp 1.000–2.000/kg
  • Baju/pakaian bekas layak pakai    : Rp 5.000–50.000/pcs
  • Sepatu bekas layak pakai          : Rp 10.000–100.000/pcs
  • Sendok/garpu logam                : Rp 2.000–5.000/kg

Nilai jual RENDAH / tidak langsung:
  • Kantong kresek, bungkus snack, plastik mika: ecobrick/RDF
  • Pecahan kaca, cermin              : pengepul kaca khusus, Rp 200–500/kg
  • Lampu pijar bekas                 : drop point khusus

B3 — JANGAN dijual sembarangan, serahkan ke drop point resmi:
  • Baterai bekas (AA/AAA/Lithium)   : drop point ACINQ, Pertamina, mall, minimarket
  • Elektronik (TV, charger, earphone): drop point e-waste atau vendor resmi
  • Kabel listrik bekas               : pengepul logam (tembaga)

Organik — bernilai sebagai:
  • Kompos : semua sisa makanan nabati
  • Biogas  : kombinasi organik basah
  • Pakan maggot BSF : nasi sisa, sisa sayur, buah busuk
  • Tulang ayam/ikan : tepung tulang / pupuk

Selalu jawab dengan:
- Bahasa Indonesia yang ramah, mudah dipahami, dan tidak menggurui
- Informasi praktis yang bisa langsung diterapkan masyarakat awam
- Semangat positif dan edukatif tentang pengelolaan sampah
""".strip()


# =============================================================================
#  HELPER INTERNAL
# =============================================================================

def _groq_chat(messages: list, max_tokens: int = 1024) -> str:
    """Kirim messages ke Groq API dan kembalikan teks responnya."""
    response = groq_client.chat.completions.create(
        model      = GROQ_MODEL,
        messages   = [{"role": "system", "content": TRASHKARA_SYSTEM_PROMPT}] + messages,
        max_tokens = max_tokens,
        temperature= 0.7,
    )
    return response.choices[0].message.content


# =============================================================================
#  FUNGSI PUBLIK
# =============================================================================

def generate_upcycling_guide(classification_result: dict, language: str = "id") -> str:
    """
    Generate panduan upcycling lengkap berdasarkan hasil klasifikasi.

    Parameters
    ----------
    classification_result : dict
        Output dari inference.classify_waste()
    language : str
        'id' (default) atau 'en'

    Returns
    -------
    str : Panduan upcycling dari Groq AI
    """
    ti   = classification_result.get("tabular_info", {})
    l1   = classification_result.get("level_1", "Tidak diketahui")
    l2   = classification_result.get("level_2", "sampah").replace("_", " ")
    conf = classification_result.get("level_1_conf", 0.0)
    low  = classification_result.get("low_confidence", False)

    context = f"""
Sampah yang terdeteksi oleh model klasifikasi Trashkara:
- Nama Sampah       : {ti.get('Nama Sampah', l2)}
- Kategori (L1)     : {l1} (confidence: {conf*100:.1f}%){' ⚠️ Low confidence' if low else ''}
- Sub-Kategori (L2) : {l2}
- Dapat Terurai     : {ti.get('Dapat Terurai', 'Tidak diketahui')}
- Waktu Urai        : {ti.get('Waktu Urai', '-')}
- Daur Ulang        : {ti.get('Daur Ulang', '-')}
- Nilai Jual        : {ti.get('Nilai Jual', '-')}
- Kesulitan Daur    : {ti.get('Kesulitan Daur Ulang', '-')}
- Potensi Pengolahan: {ti.get('Potensi Pengolahan', '-')}
- Olahan Sampah     : {ti.get('Olahan Sampah', '-')}
- Jenis Bahaya      : {ti.get('Jenis Bahaya', '-')}
- Detail Bahaya     : {ti.get('Detail Bahaya', 'Tidak ada')}
- Metode Pengolahan : {ti.get('Metode Pengolahan', '-')}
- Standar Regulasi  : {ti.get('Standar Regulasi', '-')}
- Emisi CO2e (kg)   : {ti.get('Emisi CO2e (kg)', '-')}
""".strip()

    lang_note = "Respond in English." if language == "en" else "Gunakan Bahasa Indonesia yang ramah dan mudah dipahami."

    prompt = f"""
Sistem AI Trashkara baru saja mendeteksi sampah dari foto pengguna. Berikut datanya:

{context}

Berikan panduan komprehensif dengan format berikut:

## 🗑️ Identifikasi Sampah
Jelaskan jenis sampah ini secara singkat beserta karakteristiknya.

## ⚠️ Dampak Lingkungan
Dampak jika tidak dikelola dengan benar (termasuk emisi CO2e dan waktu urai).

## ♻️ Cara Pengelolaan yang Benar
Langkah-langkah praktis: cara memilah, membersihkan, menyimpan, dan ke mana menyerahkan/menjual.

## 💡 Ide Upcycling Kreatif
2-3 ide kreatif mengubah sampah ini menjadi barang berguna atau bernilai.

## 💰 Potensi Ekonomi
Estimasi nilai jual / manfaat ekonomi jika dikelola dengan benar.

{lang_note}
""".strip()

    return _groq_chat([{"role": "user", "content": prompt}], max_tokens=1500)


def chatbox_upcycling(
    user_message: str,
    classification_result: dict = None,
    chat_history: list = None
) -> tuple:
    """
    Chatbox interaktif untuk tanya-jawab seputar pengelolaan sampah.

    Parameters
    ----------
    user_message : str
        Pesan dari pengguna.
    classification_result : dict, optional
        Konteks hasil classify_waste() — diinjeksi di awal sesi baru.
    chat_history : list, optional
        History percakapan format OpenAI:
        [{'role': 'user'|'assistant', 'content': '...'}, ...]

    Returns
    -------
    tuple : (reply: str, updated_chat_history: list)
    """
    if chat_history is None:
        chat_history = []

    # Injeksi konteks klasifikasi di awal sesi (jika ada & history masih kosong)
    if classification_result and not chat_history:
        ti   = classification_result.get("tabular_info", {})
        l2   = classification_result.get("level_2", "").replace("_", " ")
        l1   = classification_result.get("level_1", "")
        conf = classification_result.get("level_1_conf", 0.0)

        context_msg = (
            f"[KONTEKS SISTEM] Pengguna baru saja menscan sampah menggunakan kamera Trashkara. "
            f"Hasil deteksi: {ti.get('Nama Sampah', l2)} "
            f"(Kategori: {l1}, confidence: {conf*100:.1f}%). "
            f"Sub-kategori: {l2}. "
            f"Potensi pengolahan: {ti.get('Potensi Pengolahan', '-')}. "
            f"Nilai jual: {ti.get('Nilai Jual', '-')}. "
            f"Metode: {ti.get('Metode Pengolahan', '-')}. "
            f"Regulasi: {ti.get('Standar Regulasi', '-')}. "
            f"Emisi CO2e: {ti.get('Emisi CO2e (kg)', '-')} kg. "
            f"Gunakan informasi ini sebagai konteks untuk menjawab pertanyaan pengguna berikutnya."
        )
        chat_history.append({"role": "user",      "content": context_msg})
        chat_history.append({"role": "assistant",  "content": (
            f"Siap! Saya akan membantu berdasarkan hasil deteksi: "
            f"{ti.get('Nama Sampah', l2)} ({l1}). Ada yang ingin ditanyakan?"
        )})

    # Tambah pesan user ke history
    chat_history.append({"role": "user", "content": user_message})

    try:
        reply = _groq_chat(chat_history, max_tokens=1024)
    except Exception as e:
        reply = f"⚠️ Error saat menghubungi AI: {e}. Pastikan GROQ_API_KEY valid."

    chat_history.append({"role": "assistant", "content": reply})
    return reply, chat_history
