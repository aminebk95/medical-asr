"""
Étape 4 — Augmentation audio asymétrique.

Entrée  : tts_audio/*.wav
Sortie  : augmented_audio/*.wav
          aug_manifest.json (reprise automatique)

Pipelines :
- Léger  (Tier 1 & 3) : préserver la clarté des termes médicaux
- Moyen  (Tier 2)     : bruit hôpital, simulation salle, artefacts micro
TimeStretch asymétrique → bias vers l'accélération (min 0.92, max 1.20)
"""
import json
import time
from pathlib import Path

import librosa
import soundfile as sf
from audiomentations import (
    AddGaussianNoise,
    Compose,
    Gain,
    HighPassFilter,
    LowPassFilter,
    PitchShift,
    TimeStretch,
)
from tqdm.auto import tqdm

from config import WORK_DIR, SAMPLE_RATE

TTS_DIR      = WORK_DIR / "tts_audio"
AUG_DIR      = WORK_DIR / "augmented_audio"
AUG_MANIFEST = WORK_DIR / "aug_manifest.json"


# ── Pipeline léger : Tier 1 & 3 ──────────────────────────────────────────────
aug_light = Compose([
    AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.008, p=0.4),
    TimeStretch(min_rate=0.92, max_rate=1.20, p=0.5),   # asymétrique
    Gain(min_gain_db=-3, max_gain_db=3, p=0.4),
    PitchShift(min_semitones=-1.5, max_semitones=1.5, p=0.3),
])

# ── Pipeline moyen : Tier 2 ───────────────────────────────────────────────────
aug_medium = Compose([
    AddGaussianNoise(min_amplitude=0.003, max_amplitude=0.018, p=0.6),
    TimeStretch(min_rate=0.92, max_rate=1.20, p=0.6),
    Gain(min_gain_db=-5, max_gain_db=5, p=0.5),
    PitchShift(min_semitones=-2.5, max_semitones=2.5, p=0.4),
    LowPassFilter(min_cutoff_freq=4000, max_cutoff_freq=7500, p=0.3),
    HighPassFilter(min_cutoff_freq=80, max_cutoff_freq=250, p=0.25),
])


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    AUG_DIR.mkdir(parents=True, exist_ok=True)

    # ── Reprise ───────────────────────────────────────────────────────────────
    if AUG_MANIFEST.exists():
        with open(AUG_MANIFEST) as f:
            aug_done = set(json.load(f)["done"])
        print(f"[RESUME]  Reprise : {len(aug_done)} déjà augmentés")
    else:
        aug_done = set()
        print("[NEW] Début augmentation")

    wav_files = list(TTS_DIR.glob("*.wav"))
    print(f"\n[DIR] Fichiers source : {len(wav_files):,}")
    print(f"   Restants       : {len(wav_files) - len(aug_done):,}")

    processed = 0
    errors    = 0
    START     = time.time()

    for wav_path in tqdm(wav_files, desc="Augmentation"):
        key = wav_path.stem
        if key in aug_done:
            continue

        out_path = AUG_DIR / wav_path.name
        try:
            audio, _ = librosa.load(str(wav_path), sr=SAMPLE_RATE, mono=True)

            if key.startswith("t1_") or key.startswith("t3_"):
                aug_audio = aug_light(samples=audio, sample_rate=SAMPLE_RATE)
            else:
                aug_audio = aug_medium(samples=audio, sample_rate=SAMPLE_RATE)

            sf.write(str(out_path), aug_audio, SAMPLE_RATE, subtype="PCM_16")
            aug_done.add(key)
            processed += 1

            if processed % 1000 == 0:
                with open(AUG_MANIFEST, "w") as f:
                    json.dump({"done": list(aug_done)}, f)
                elapsed = time.time() - START
                rate_s  = processed / elapsed if elapsed > 0 else 1
                eta_min = (len(wav_files) - processed) / rate_s / 60
                print(f"\n   [SAVE] {processed} augmentés | ETA: {eta_min:.1f} min")

        except Exception as e:
            errors += 1
            print(f"\n   [WARN]  Erreur {key}: {e}")

    # Sauvegarde finale
    with open(AUG_MANIFEST, "w") as f:
        json.dump({"done": list(aug_done)}, f)

    elapsed = (time.time() - START) / 60
    print(f"\n[OK] Augmentation terminée")
    print(f"   Fichiers augmentés : {len(list(AUG_DIR.glob('*.wav'))):,}")
    print(f"   Erreurs            : {errors:,}")
    print(f"   Durée              : {elapsed:.1f} min")


if __name__ == "__main__":
    main()
