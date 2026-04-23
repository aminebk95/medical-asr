"""
Setup pour Windows — à lancer UNE SEULE FOIS avant le pipeline.
Utilise l'environnement conda tf_env (Python 3.9 + CUDA).

Usage :
    C:\\Users\\msi\\.conda\\envs\\tf_env\\python.exe setup_windows.py
"""
import subprocess
import sys
import os
from pathlib import Path

PYTHON = sys.executable

def pip(*args):
    subprocess.check_call([PYTHON, "-m", "pip", "install", "--quiet", *args])

print("=" * 60)
print("  Setup pipeline ASR Médical — Windows")
print(f"  Python : {sys.version.split()[0]}")
print("=" * 60)

# ── Dépendances ───────────────────────────────────────────────────────────────
print("\n[PKG] Installation des dépendances...")

# PyTorch CUDA 12.1 (déjà présent dans tf_env, on ne le réinstalle pas)
try:
    import torch
    print(f"  [OK] torch {torch.__version__}  CUDA={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"     GPU : {torch.cuda.get_device_name(0)}")
        print(f"     VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
except ImportError:
    print("  [WARN]  torch absent — installation CUDA 12.1...")
    pip("torch", "torchaudio", "--index-url", "https://download.pytorch.org/whl/cu121")

packages = [
    "edge-tts",
    "librosa",
    "soundfile",
    "audiomentations",
    "transformers>=4.37.0",
    "datasets",
    "evaluate",
    "jiwer",
    "accelerate",
    "kagglehub",
    "wordcloud",
    "matplotlib",
    "tqdm",
    "pandas",
    "nest_asyncio",
]

for pkg in packages:
    name = pkg.split(">=")[0].split("[")[0]
    try:
        __import__(name.replace("-", "_"))
        print(f"  [OK] {name}")
    except ImportError:
        print(f"  [DL] Installation : {pkg}")
        pip(pkg)

# ── Vérification ffmpeg (requis par librosa/audiomentations) ─────────────────
print("\n🔊 Vérification ffmpeg...")
result = subprocess.run(["ffmpeg", "-version"], capture_output=True)
if result.returncode == 0:
    print("  [OK] ffmpeg disponible")
else:
    print("  [WARN]  ffmpeg non trouvé dans PATH")
    print("     Téléchargez depuis https://ffmpeg.org/download.html")
    print("     Ajoutez le dossier bin/ à votre PATH Windows")

# ── Création des dossiers de données ─────────────────────────────────────────
print("\n[DIR] Création des dossiers...")
from config import WORK_DIR, DATA_CSV, AUDIO_DIR

data_dir = DATA_CSV.parent if DATA_CSV else Path(r"C:\Users\msi\medical_asr\data")
data_dir.mkdir(parents=True, exist_ok=True)
AUDIO_DIR.mkdir(parents=True, exist_ok=True) if AUDIO_DIR else None
WORK_DIR.mkdir(parents=True, exist_ok=True)

print(f"  [FOLDER] Données       : {data_dir}")
print(f"  [FOLDER] Audios réels  : {AUDIO_DIR}")
print(f"  [FOLDER] Sorties       : {WORK_DIR}")

# ── Vérification des fichiers de données ─────────────────────────────────────
print("\n[LIST] Vérification des données...")
if DATA_CSV and DATA_CSV.exists():
    import pandas as pd
    df = pd.read_csv(DATA_CSV)
    print(f"  [OK] CSV trouvé : {len(df):,} lignes")
else:
    print(f"  [ERR] CSV introuvable : {DATA_CSV}")
    print(f"     → Placez corpus_corrige_concat.csv dans : {data_dir}")

if AUDIO_DIR and AUDIO_DIR.exists():
    wavs = list(AUDIO_DIR.rglob("*.wav")) + list(AUDIO_DIR.rglob("*.mp3"))
    if wavs:
        print(f"  [OK] Audios réels : {len(wavs)} fichiers")
    else:
        print(f"  [WARN]  Aucun audio dans : {AUDIO_DIR}")
        print(f"     → Placez les 181 enregistrements WAV/MP3 dans ce dossier")
else:
    print(f"  [ERR] Dossier audio introuvable : {AUDIO_DIR}")

# ── Test GPU ──────────────────────────────────────────────────────────────────
print("\n[GPU] Test GPU...")
try:
    import torch
    if torch.cuda.is_available():
        t = torch.randn(1000, 1000, device="cuda")
        _ = t @ t
        torch.cuda.synchronize()
        print(f"  [OK] GPU opérationnel — {torch.cuda.get_device_name(0)}")
        print(f"     VRAM totale  : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
        print(f"     VRAM libre   : {torch.cuda.memory_reserved(0)/1e9:.2f} GB réservée")
    else:
        print("  [WARN]  Aucun GPU CUDA détecté — le fine-tuning sera TRÈS lent en CPU")
except Exception as e:
    print(f"  [ERR] Erreur GPU : {e}")

print(f"""
{'='*60}
[OK] Setup terminé !

Prochaines étapes :
  1. Placez votre CSV dans :
     {DATA_CSV}

  2. Placez vos 181 audios dans :
     {AUDIO_DIR}

  3. Lancez le pipeline :
     {PYTHON} run_all.py

  Ou étape par étape :
     {PYTHON} step1_extract_vocab.py
     {PYTHON} step2_select_subset.py
     ...
{'='*60}
""")
