"""
Configuration partagée pour le pipeline ASR médical tunisien.
Modifiez les chemins ici avant de lancer les scripts.
"""
import os
from pathlib import Path

# ── Mode d'exécution ──────────────────────────────────────────────────────────
# "kaggle"  → télécharge les datasets via kagglehub automatiquement
# "local"   → utilise DATA_CSV et AUDIO_DIR définis ci-dessous
RUN_MODE = "local"

# ── Chemins locaux (RUN_MODE = "local") ───────────────────────────────────────
# Pointez vers vos fichiers locaux. Laissez None pour utiliser kagglehub.
DATA_CSV  = Path(r"C:\Users\msi\medical_asr\data\corpus_corrige_concat.csv")
AUDIO_DIR = Path(r"C:\Users\msi\medical_asr\data\audios_reels")

# ── Dossier de travail (sorties du pipeline) ──────────────────────────────────
# Choisissez votre disque : D: (797 Go libres) ou E: (1.4 To libres)
WORK_DIR  = Path(r"E:\medical_asr_output")

# ── Paramètres vocabulaire ────────────────────────────────────────────────────
TARGET_COVERAGE = 0.97   # 97% des termes médicaux couverts
TIER1_SIZE      = 3000   # Lignes core → 8 voix TTS

# Mode local : Tier 2 réduit pour finir en ~2h sur desktop
# Mode kaggle : 45000 lignes × 2 voix = 90 000 fichiers
TIER2_MAX      = 4000 if RUN_MODE == "local" else 45000
TIER3_RARE_MAX = 200  if RUN_MODE == "local" else 500

# ── Paramètres TTS ────────────────────────────────────────────────────────────
# (voice_name, rate_min%, rate_max%, catégorie)
# Mode local : 4 voix (2F+2M) pour aller 2x plus vite
# Mode kaggle : 8 voix complètes
VOICES = (
    [
        ("fr-FR-DeniseNeural",      5,  15, "moderate"),
        ("fr-FR-EloiseNeural",     12,  22, "fast"),
        ("fr-FR-HenriNeural",      12,  25, "fast"),
        ("fr-BE-GerardNeural",     15,  28, "very_fast"),
    ] if RUN_MODE == "local" else [
        ("fr-FR-DeniseNeural",                    5,  15, "moderate"),
        ("fr-FR-EloiseNeural",                   12,  22, "fast"),
        ("fr-BE-CharlineNeural",                  8,  18, "fast"),
        ("fr-FR-VivienneMultilingualNeural",       5,  15, "moderate"),
        ("fr-FR-HenriNeural",                    12,  25, "fast"),
        ("fr-BE-GerardNeural",                   15,  28, "very_fast"),
        ("fr-FR-RemyMultilingualNeural",           8,  20, "fast"),
        ("fr-CH-GuillaumeNeural",                25,  38, "very_fast"),
    ]
)

TTS_BATCH_SIZE  = 32     # Requêtes async simultanées (32 = bon équilibre vitesse/stabilité)
TTS_CHECKPOINT  = 500    # Sauvegarde manifeste toutes les N fichiers
MAX_TEXT_LEN    = 500    # Caractères max par utterance Edge-TTS

# ── Paramètres audio ──────────────────────────────────────────────────────────
SAMPLE_RATE = 16000      # Hz — requis par Whisper

# ── Paramètres fine-tuning ────────────────────────────────────────────────────
MODEL_NAME              = "openai/whisper-medium"
TRAIN_BATCH_SIZE        = 4      # Par GPU T4
GRAD_ACCUMULATION       = 8      # Batch effectif = 32
LEARNING_RATE           = 5e-6   # Bas pour préserver les poids pré-entraînés
WARMUP_STEPS            = 500
MAX_STEPS               = 8000   # ~9h sur T4
EVAL_STEPS              = 1000
SAVE_STEPS              = 1000
LABEL_SMOOTHING         = 0.1
EARLY_STOPPING_PATIENCE = 3
GENERATION_MAX_LEN      = 225

# ── Templates médicaux pour Tier 3 ───────────────────────────────────────────
MEDICAL_TEMPLATES = [
    "Le patient présente une {term} nécessitant une prise en charge urgente.",
    "L'examen révèle une {term} au niveau de la région concernée.",
    "On note la présence d'une {term} avec retentissement fonctionnel.",
    "Le bilan montre une {term} modérée sans complication associée.",
    "L'imagerie objective une {term} de découverte fortuite.",
    "La clinique évoque une {term} confirmée par les analyses biologiques.",
    "Le scanner met en évidence une {term} bilatérale et symétrique.",
    "L'échographie montre des signes de {term} débutante sans complication.",
    "Le médecin note une {term} dans le compte rendu radiologique.",
    "L'IRM confirme le diagnostic de {term} chez ce patient.",
]

# ── Suffixes médicaux français ────────────────────────────────────────────────
MEDICAL_SUFFIXES = [
    "ectomie", "pathie", "ose", "ite", "émie", "scopie", "tomie",
    "algie", "trophie", "mégalie", "thérapie", "plasie", "stomie",
    "graphie", "logie", "métrie", "plasme", "cyte", "blast",
    "lyse", "plégie", "phasie", "uria", "philie", "phobie",
    "centèse", "dèse", "génèse", "kinésie", "ptose", "rragie",
    "rraphie", "rrhée", "spasme", "stase", "urie", "dyspnée",
]

# Mots courants à exclure de la détection d'abréviations
COMMON_WORDS = {
    "LA", "LE", "LES", "UN", "UNE", "DES", "ET", "EST", "EN", "AU", "AUX",
    "DE", "DU", "CE", "CET", "CETTE", "IL", "ELLE", "ILS", "ELLES",
    "ON", "ME", "SE", "SA", "SON", "SES", "MON", "TON", "PAS", "QUE",
    "QUI", "NE", "TU", "JE", "OU", "NI", "CAR", "MAIS", "DONC", "OR",
    "PAR", "SUR", "DANS", "AVEC", "POUR", "SANS", "SOUS", "VERS", "OUI",
}
