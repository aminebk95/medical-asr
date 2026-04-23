"""
Étape 3 — Génération TTS avec Edge-TTS (8 voix françaises).

Entrée  : selection.pkl, paths.json
Sortie  : tts_audio/*.wav  (16 kHz mono, format Whisper)
          tts_manifest.json (reprise automatique)

Points clés :
- Vitesse RAPIDE (asymétrique) pour simuler la dictée médicale
- Tier 1 → 8 voix, Tier 2 → 2 voix, Tier 3 → 8 voix
- Checkpoint toutes les TTS_CHECKPOINT fichiers
- MP3 → WAV 16 kHz mono automatique
"""
import asyncio
import json
import os
import pickle
import random
import time
from pathlib import Path

import edge_tts
import librosa
import nest_asyncio
import pandas as pd
import soundfile as sf
from tqdm.auto import tqdm

from config import (
    WORK_DIR, VOICES, TTS_BATCH_SIZE, TTS_CHECKPOINT, MAX_TEXT_LEN,
    SAMPLE_RATE,
)

nest_asyncio.apply()

TTS_DIR  = WORK_DIR / "tts_audio"
MANIFEST = WORK_DIR / "tts_manifest.json"


def random_rate(voice_tuple: tuple) -> str:
    """Rate aléatoire dans la plage [min, max] de la voix."""
    _, mn, mx, _ = voice_tuple
    return f"+{random.randint(mn, mx)}%"


def mp3_to_wav16k(mp3_path: str, wav_path: str) -> None:
    """Convertit MP3 → WAV 16 kHz mono (format Whisper)."""
    audio, _ = librosa.load(mp3_path, sr=SAMPLE_RATE, mono=True)
    sf.write(wav_path, audio, SAMPLE_RATE, subtype="PCM_16")


async def tts_one(key: str, text: str, voice_tuple: tuple):
    """Génère un fichier WAV pour une paire (texte, voix)."""
    voice   = voice_tuple[0]
    rate    = random_rate(voice_tuple)
    mp3_out = str(TTS_DIR / f"{key}.mp3")
    wav_out = str(TTS_DIR / f"{key}.wav")
    try:
        comm = edge_tts.Communicate(text, voice, rate=rate)
        await comm.save(mp3_out)
        mp3_to_wav16k(mp3_out, wav_out)
        os.remove(mp3_out)
        return (key, True)
    except Exception as e:
        print(f"\n   [WARN]  Erreur {key}: {e}")
        return (key, False)


async def run_batch(batch: list) -> list:
    return await asyncio.gather(*[tts_one(k, t, v) for k, t, v in batch])


def build_task_list(df: pd.DataFrame, tier1_idx, tier2_idx, tier3_texts, done_set):
    """Construit la liste des tâches TTS restantes."""
    tasks = []

    for idx in tier1_idx:
        text = str(df.iloc[idx]["texte"])[:MAX_TEXT_LEN]
        for vi, vt in enumerate(VOICES):
            key = f"t1_{idx}_v{vi}"
            if key not in done_set:
                tasks.append((key, text, vt))

    for idx in tier2_idx:
        text = str(df.iloc[idx]["texte"])[:MAX_TEXT_LEN]
        for vi, vt in enumerate(VOICES[:2]):
            key = f"t2_{idx}_v{vi}"
            if key not in done_set:
                tasks.append((key, text, vt))

    for ti, entry in enumerate(tier3_texts):
        text = entry["texte"][:MAX_TEXT_LEN]
        for vi, vt in enumerate(VOICES):
            key = f"t3_{ti}_v{vi}"
            if key not in done_set:
                tasks.append((key, text, vt))

    return tasks


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    TTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Chargement ────────────────────────────────────────────────────────────
    with open(WORK_DIR / "paths.json") as f:
        paths = json.load(f)
    df = pd.read_csv(paths["csv_file"])

    with open(WORK_DIR / "selection.pkl", "rb") as f:
        sel = pickle.load(f)
    tier1_idx   = sel["tier1_idx"]
    tier2_idx   = sel["tier2_idx"]
    tier3_texts = sel["tier3_texts"]

    # ── Manifeste (reprise) ───────────────────────────────────────────────────
    if MANIFEST.exists():
        with open(MANIFEST) as f:
            manifest = json.load(f)
        print(f"[RESUME]  Reprise : {len(manifest['done'])} fichiers déjà générés")
    else:
        manifest = {"done": [], "failed": []}
        print("[NEW] Nouveau manifeste créé")
    done_set = set(manifest["done"])

    # ── Construction des tâches ───────────────────────────────────────────────
    tasks = build_task_list(df, tier1_idx, tier2_idx, tier3_texts, done_set)
    total_expected = (
        len(tier1_idx) * 8 + len(tier2_idx) * 2 + len(tier3_texts) * 8
    )
    print(f"\n[LIST] Tâches restantes : {len(tasks):,} / {total_expected:,}")
    print(f"   8 voix : {VOICES[0][0]} ... {VOICES[-1][0]}")

    if not tasks:
        print("\n[OK] Tous les fichiers sont déjà générés.")
        return

    # ── Génération asynchrone ─────────────────────────────────────────────────
    loop       = asyncio.get_event_loop()
    generated  = 0
    START      = time.time()

    for bs in tqdm(range(0, len(tasks), TTS_BATCH_SIZE), desc="TTS"):
        batch   = tasks[bs : bs + TTS_BATCH_SIZE]
        results = loop.run_until_complete(run_batch(batch))

        for key, ok in results:
            if ok:
                manifest["done"].append(key)
                done_set.add(key)
                generated += 1
            else:
                manifest["failed"].append(key)

        if generated > 0 and generated % TTS_CHECKPOINT < TTS_BATCH_SIZE:
            with open(MANIFEST, "w") as f:
                json.dump(manifest, f)
            elapsed = time.time() - START
            rate_s  = generated / elapsed if elapsed > 0 else 1
            eta_min = (len(tasks) - generated) / rate_s / 60
            print(f"\n   [SAVE] {generated} générés | ETA: {eta_min:.1f} min")

    # Sauvegarde finale
    with open(MANIFEST, "w") as f:
        json.dump(manifest, f)

    wav_count = len(list(TTS_DIR.glob("*.wav")))
    elapsed   = (time.time() - START) / 60
    print(f"\n[OK] TTS terminé")
    print(f"   WAV créés  : {wav_count:,}")
    print(f"   Échecs     : {len(manifest['failed']):,}")
    print(f"   Durée      : {elapsed:.1f} min")


if __name__ == "__main__":
    main()
