"""
Étape A — Prépare le dataset des enregistrements réels originaux.

- Nettoie les transcriptions (supprime les tirets en début)
- Convertit MP3 → WAV + supprime les silences
- Sauvegarde real_dataset.json / _train.json / _val.json
"""
import json
import re
import unicodedata
import random
import soundfile as sf
import numpy as np
import librosa
from pathlib import Path
from docx import Document
from striprtf.striprtf import rtf_to_text
from tqdm.auto import tqdm

DATA_DIR   = Path(r"C:\Users\msi\medical_asr\data")
DP_DIR     = DATA_DIR / "DATAprete"
CB_DIR     = next(DATA_DIR.glob("DATASET*"))
PROC_DIR   = DATA_DIR / "real_processed"   # WAVs nettoyés
PROC_DIR.mkdir(exist_ok=True)

VAL_RATIO  = 0.15
TOP_DB     = 30    # seuil de détection du silence (dB)

# ── Helpers ───────────────────────────────────────────────────────────────────

def fix_encoding(text: str) -> str:
    try:
        return text.encode("latin-1").decode("cp1252")
    except Exception:
        return text

def clean_transcription(text: str) -> str:
    text = fix_encoding(text)
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[\r\n]+", " ", text)
    # Supprime les tirets/puces en début de ligne
    text = re.sub(r"^\s*[-–—•]\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def extract_number(filename: str) -> int:
    m = re.search(r"\((\d+)\)", filename)
    return int(m.group(1)) if m else -1

def process_audio(src_path: Path, dst_path: Path) -> bool:
    """Charge le MP3, supprime les silences, sauvegarde en WAV 16 kHz mono."""
    try:
        audio, sr = librosa.load(str(src_path), sr=16000, mono=True)
        # Trim silence début/fin
        audio_trimmed, _ = librosa.effects.trim(audio, top_db=TOP_DB)
        # Garde au moins 0.5 s
        if len(audio_trimmed) < 8000:
            audio_trimmed = audio
        # Ajoute 200 ms de silence au début pour ne pas couper le premier mot
        pad = np.zeros(int(0.2 * 16000), dtype=np.float32)
        audio_trimmed = np.concatenate([pad, audio_trimmed])
        sf.write(str(dst_path), audio_trimmed, 16000)
        return True
    except Exception as e:
        print(f"  [WARN] {src_path.name}: {e}")
        return False


# ── DATAprete : RTF → lignes ──────────────────────────────────────────────────
print("=" * 55)
print("DATAprete")
rtf_path  = next(DP_DIR.glob("*.rtf"))
raw_rtf   = rtf_path.read_text(encoding="cp1252", errors="ignore")
rtf_lines = [clean_transcription(l) for l in rtf_to_text(raw_rtf).splitlines() if l.strip()]
print(f"  {len(rtf_lines)} lignes RTF après nettoyage")

dp_mp3s = sorted(DP_DIR.glob("*.mp3"), key=lambda f: extract_number(f.name))
print(f"  {len(dp_mp3s)} fichiers MP3 — traitement en cours...")

dp_pairs = []
for mp3 in tqdm(dp_mp3s, desc="DATAprete"):
    n = extract_number(mp3.name)
    if not (1 <= n <= len(rtf_lines)):
        continue
    transcription = rtf_lines[n - 1]
    if not transcription:
        continue
    dst = PROC_DIR / f"dp_{n:04d}.wav"
    if not dst.exists():
        ok = process_audio(mp3, dst)
        if not ok:
            continue
    dp_pairs.append({
        "audio_path": str(dst),
        "transcription": transcription,
        "source": "dataprete"
    })

print(f"  → {len(dp_pairs)} paires valides")


# ── DATASET cérébral : DOCX → lignes ─────────────────────────────────────────
print("\n" + "=" * 55)
print("DATASET cérébral")
docx_path  = next(CB_DIR.glob("*.docx"))
docx_lines = [clean_transcription(p.text) for p in Document(str(docx_path)).paragraphs if p.text.strip()]
print(f"  {len(docx_lines)} lignes DOCX après nettoyage")

cb_mp3s = sorted(CB_DIR.glob("*.mp3"), key=lambda f: extract_number(f.name))
print(f"  {len(cb_mp3s)} fichiers MP3 — traitement en cours...")

cb_pairs = []
for mp3 in tqdm(cb_mp3s, desc="Cérébral"):
    n = extract_number(mp3.name)
    if not (1 <= n <= len(docx_lines)):
        continue
    transcription = docx_lines[n - 1]
    if not transcription:
        continue
    dst = PROC_DIR / f"cb_{n:04d}.wav"
    if not dst.exists():
        ok = process_audio(mp3, dst)
        if not ok:
            continue
    cb_pairs.append({
        "audio_path": str(dst),
        "transcription": transcription,
        "source": "cerebral"
    })

print(f"  → {len(cb_pairs)} paires valides")


# ── Fusion + split ────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
all_pairs = dp_pairs + cb_pairs
print(f"TOTAL : {len(all_pairs)} paires audio/transcription")

# Aperçu des transcriptions nettoyées
print("\n[EXAM] 5 exemples :")
for item in random.sample(all_pairs, min(5, len(all_pairs))):
    name = Path(item["audio_path"]).name
    print(f"  {item['source']:12} | {name} | {item['transcription'][:80]}")

random.seed(42)
random.shuffle(all_pairs)
n_val  = int(len(all_pairs) * VAL_RATIO)
val    = all_pairs[:n_val]
train  = all_pairs[n_val:]

for path, data in [
    (DATA_DIR / "real_dataset.json",       all_pairs),
    (DATA_DIR / "real_dataset_train.json", train),
    (DATA_DIR / "real_dataset_val.json",   val),
]:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

print(f"\n[SAVE] real_dataset.json        — {len(all_pairs)} entrées")
print(f"[SAVE] real_dataset_train.json  — {len(train)} entrées")
print(f"[SAVE] real_dataset_val.json    — {len(val)} entrées")
print(f"[SAVE] WAVs nettoyés            → {PROC_DIR}")
