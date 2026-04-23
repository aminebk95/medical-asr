"""
Lance le pipeline complet en séquence.
Chaque étape peut aussi être lancée individuellement :
    python step1_extract_vocab.py
    python step2_select_subset.py
    ...
"""
import subprocess
import sys
import time
from pathlib import Path

STEPS = [
    ("step1_extract_vocab.py",  "Extraction vocabulaire médical"),
    ("step2_select_subset.py",  "Sélection intelligente (set-cover)"),
    ("step3_tts_generation.py", "Génération TTS Edge-TTS"),
    ("step4_augmentation.py",   "Augmentation audio"),
    ("step5_dataset_prep.py",   "Préparation dataset HuggingFace"),
    ("step6_finetune.py",       "Fine-tuning Whisper Medium"),
    ("step7_evaluate.py",       "Évaluation WER/CER"),
    ("step8_visualize.py",      "Visualisations & rapport HTML"),
]

HERE = Path(__file__).parent


def run_step(script: str, description: str) -> bool:
    print(f"\n{'='*60}")
    print(f"[RUN]  {description}")
    print(f"   {script}")
    print(f"{'='*60}")
    start = time.time()
    result = subprocess.run(
        [sys.executable, str(HERE / script)],
        check=False,
    )
    elapsed = (time.time() - start) / 60
    if result.returncode == 0:
        print(f"\n[OK] {description} — {elapsed:.1f} min")
        return True
    else:
        print(f"\n[ERR] {description} — ÉCHEC (code {result.returncode})")
        return False


def main():
    print("[MED] Pipeline ASR Médical Tunisien — Whisper Medium")
    print(f"   {len(STEPS)} étapes\n")

    for script, description in STEPS:
        ok = run_step(script, description)
        if not ok:
            print(f"\n[STOP] Arrêt du pipeline à l'étape : {description}")
            print("   Corrigez l'erreur et relancez cette étape individuellement.")
            sys.exit(1)

    print(f"\n{'='*60}")
    print("[DONE] Pipeline complet terminé avec succès !")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
