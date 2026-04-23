"""
Étape 5 — Préparation du Dataset HuggingFace.

Entrée  : augmented_audio/*.wav (ou tts_audio/ si pas d'augmentation)
          181 audios réels du médecin
Sortie  : hf_dataset/  (train 95% / validation 5% / test 181 réels)

IMPORTANT : Les 181 audios réels ne sont JAMAIS utilisés en entraînement.
            Ils constituent le Gold Standard pour l'évaluation finale.
"""
import json
import pickle
import random
import re
from pathlib import Path

import pandas as pd
from datasets import Audio, Dataset, DatasetDict

from config import WORK_DIR

AUG_DIR  = WORK_DIR / "augmented_audio"
TTS_DIR  = WORK_DIR / "tts_audio"
DS_DIR   = WORK_DIR / "hf_dataset"


def normalize_text(text: str) -> str:
    """Normalise le texte français pour Whisper (minuscules, accents préservés)."""
    text = re.sub(
        r"[^\w\s\-'.,:;!?()\u00C0-\u024F]",
        "",
        str(text),
    )
    return re.sub(r"\s+", " ", text).lower().strip()


def make_dataset(records: list) -> Dataset:
    return Dataset.from_dict({
        "audio"   : [r["audio"]    for r in records],
        "sentence": [r["sentence"] for r in records],
        "language": [r["language"] for r in records],
    }).cast_column("audio", Audio(sampling_rate=16000))


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    # ── Chargement ────────────────────────────────────────────────────────────
    with open(WORK_DIR / "paths.json") as f:
        paths = json.load(f)
    df = pd.read_csv(paths["csv_file"])

    with open(WORK_DIR / "selection.pkl", "rb") as f:
        sel = pickle.load(f)
    tier1_idx   = sel["tier1_idx"]
    tier2_idx   = sel["tier2_idx"]
    tier3_texts = sel["tier3_texts"]

    with open(WORK_DIR / "tts_manifest.json") as f:
        done_set = set(json.load(f)["done"])

    # Source audio : augmenté si disponible, sinon brut
    audio_src = (
        AUG_DIR
        if AUG_DIR.exists() and any(AUG_DIR.iterdir())
        else TTS_DIR
    )
    print(f"Source audio : {audio_src}")

    # ── Enregistrements TTS ───────────────────────────────────────────────────
    tts_records = []

    for idx in tier1_idx:
        text = normalize_text(df.iloc[idx]["texte"])
        if not text:
            continue
        for vi in range(8):
            wav = audio_src / f"t1_{idx}_v{vi}.wav"
            if wav.exists():
                tts_records.append({"audio": str(wav), "sentence": text, "language": "fr"})

    for idx in tier2_idx:
        text = normalize_text(df.iloc[idx]["texte"])
        if not text:
            continue
        for vi in range(2):
            wav = audio_src / f"t2_{idx}_v{vi}.wav"
            if wav.exists():
                tts_records.append({"audio": str(wav), "sentence": text, "language": "fr"})

    for ti, entry in enumerate(tier3_texts):
        text = normalize_text(entry["texte"])
        if not text:
            continue
        for vi in range(8):
            wav = audio_src / f"t3_{ti}_v{vi}.wav"
            if wav.exists():
                tts_records.append({"audio": str(wav), "sentence": text, "language": "fr"})

    print(f"[OK] {len(tts_records):,} enregistrements TTS collectés")

    # ── Split Train / Validation / Test-TTS (90 / 5 / 5) ────────────────────
    random.shuffle(tts_records)
    n          = len(tts_records)
    train_end  = int(n * 0.90)
    val_end    = int(n * 0.95)
    train_recs = tts_records[:train_end]
    val_recs   = tts_records[train_end:val_end]
    test_tts   = tts_records[val_end:]
    print(f"   Train      : {len(train_recs):,}")
    print(f"   Validation : {len(val_recs):,}")
    print(f"   Test TTS   : {len(test_tts):,}")

    # ── Test Set : vrais enregistrements médecin ──────────────────────────────
    audio_path = paths["audio_path"]
    real_wavs  = (
        list(Path(audio_path).rglob("*.wav"))
        + list(Path(audio_path).rglob("*.mp3"))
    )
    print(f"\n[MIC]  Audios réels trouvés : {len(real_wavs)}")

    test_records = []
    for wav_file in real_wavs[:181]:
        stem     = wav_file.stem
        sentence = ""
        if "ids_source" in df.columns:
            matches = df[
                df["ids_source"].astype(str).str.contains(stem, na=False, regex=False)
            ]
            if not matches.empty:
                sentence = normalize_text(matches.iloc[0]["texte"])
        test_records.append({
            "audio"   : str(wav_file),
            "sentence": sentence,
            "language": "fr",
        })

    n_with_ref = sum(1 for r in test_records if r["sentence"].strip())
    print(f"   Test (GOLD): {len(test_records)} enregistrements")
    print(f"   Avec réf.  : {n_with_ref} (WER calculable)")

    # ── Création DatasetDict ──────────────────────────────────────────────────
    print("\n[...] Construction du DatasetDict HuggingFace...")
    dd = DatasetDict({
        "train"     : make_dataset(train_recs),
        "validation": make_dataset(val_recs),
        "test_tts"  : make_dataset(test_tts),
        "test_real" : make_dataset(test_records),
    })
    print(dd)

    dd.save_to_disk(str(DS_DIR))
    print(f"\n[SAVE] Dataset sauvegardé → {DS_DIR}")


if __name__ == "__main__":
    main()
