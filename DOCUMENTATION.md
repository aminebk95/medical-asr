# Whisper Medical ASR — Documentation Complète du Projet

## Vue d'ensemble

Projet de reconnaissance vocale automatique (ASR) spécialisé pour le domaine médical en français.  
Le modèle final est basé sur **OpenAI Whisper Medium** et a été entraîné en deux phases :

| Phase | Données | Méthode | WER final |
|-------|---------|---------|-----------|
| 1 — TTS | 18 321 phrases médicales synthétiques | Full fine-tuning | **3.81%** (val TTS) |
| 2 — Réel | 858 enregistrements réels de médecin | LoRA fine-tuning | **11.97%** (val réel) |

**Modèles publiés sur Hugging Face :**
- `amnbk/whisper-medium-medical-fr` — Phase 1 (TTS)
- `amnbk/whisper-medium-medical-fr-v2` — Phase 2 (TTS + Réel, LoRA fusionné)

---

## Architecture du projet

```
medical_asr/
├── config.py                    # Hyperparamètres globaux
├── step1_extract_vocab.py       # Extraction vocabulaire médical
├── step2_select_subset.py       # Sélection greedy set-cover
├── step3_tts_generation.py      # Génération TTS (Edge-TTS)
├── step4_augmentation.py        # Augmentation audio
├── step5_dataset_prep.py        # Préparation HuggingFace Dataset
├── step6_finetune.py            # Fine-tuning phase 1 (TTS)
├── step7_evaluate.py            # Évaluation test_tts + test_real
├── prepare_real_dataset.py      # Préparation données réelles
├── evaluate_real.py             # Évaluation sur enregistrements réels
├── finetune_real.py             # Fine-tuning phase 2 (LoRA, réel)
├── upload_to_hf.py              # Upload vers Hugging Face Hub
├── analyze_audio.py             # Analyse audio dataset réel (durée, pitch, genre)
├── analyze_silence.py           # Comparaison silence avant/après traitement
└── analyze_tts.py               # Statistiques voix TTS (sexe, accent, tier)

data/
├── corpus_corrige_concat.csv    # Corpus médical brut (47 995 lignes)
├── DATAprete/                   # 720 MP3 + RTF transcriptions (Mez N.mp3)
├── DATASET cérébral/            # 289 MP3 + DOCX transcriptions (terme_head N.mp3)
├── real_processed/              # WAVs 16kHz nettoyés (silence trimmé)
├── real_dataset.json            # 1 009 paires audio/transcription
├── real_dataset_train.json      # 858 exemples (85%)
└── real_dataset_val.json        # 151 exemples (15%)

docs_charts/
├── 01_durations.png             # Distribution durées audio réelles
├── 02_pitch_gender.png          # Pitch F0 et répartition genre réel
├── 03_transcription_stats.png   # Longueur transcriptions et débit parole
├── 04_rms_levels.png            # Niveaux sonores RMS
├── 05_duration_avant_apres.png  # Durée avant/après suppression silence
├── 06_silence_debut_avant_apres.png  # Silence début avant/après
├── 07_ratio_silence_avant_apres.png  # Ratio silence (%)
├── 08_gain_silence.png          # Gain silence par fichier
├── 09_waveforms_avant_apres.png # Formes d'onde avant/après (5 exemples)
├── 10_tts_voices.png            # Répartition fichiers TTS par voix
├── 11_tts_sexe_accent.png       # Pie sexe + bar accent (TTS)
├── 12_tts_tier_heatmap.png      # Heatmap voix × tier (TTS)
└── audio_stats.json             # Statistiques JSON complètes (dataset réel)
```

---

## Phase 1 — Fine-tuning sur données TTS

### Étape 1 — Extraction du vocabulaire médical (`step1_extract_vocab.py`)

**Entrée :** `corpus_corrige_concat.csv` — 47 995 lignes de comptes-rendus médicaux réels  
**Sortie :** `medical_vocabulary.json`, `row_terms.pkl`

Extraction de tous les termes médicaux du corpus par :
- Tokenisation et nettoyage du texte
- Identification des termes rares vs fréquents
- Construction d'un index terme → lignes du corpus

---

### Étape 2 — Sélection intelligente (`step2_select_subset.py`)

**Algorithme :** Greedy Set-Cover  
**Objectif :** Maximiser la couverture du vocabulaire médical avec le minimum de lignes

```
Tier 1 (core)  : lignes maximisant la couverture → synthétisées avec 8 voix TTS
Tier 2 (bulk)  : lignes complémentaires → 2 voix TTS
Tier 3 (rares) : phrases templates pour termes rares → 8 voix TTS
```

**Sortie :** `selection.pkl`, `tier1.csv`, `tier2.csv`, `tier3.csv`

---

### Étape 3 — Génération TTS (`step3_tts_generation.py`)

Synthèse vocale via **Microsoft Edge-TTS** avec voix françaises variées.

#### Voix utilisées

| Index | Voix Edge-TTS | Sexe | Accent | Tier |
|-------|--------------|------|--------|------|
| v0 | `fr-FR-DeniseNeural` | Femme | Français (France) | Tier 1, 2, 3 |
| v1 | `fr-FR-EloiseNeural` | Femme | Français (France) | Tier 1, 2, 3 |
| v2 | `fr-FR-HenriNeural` | Homme | Français (France) | Tier 1, 3 |
| v3 | `fr-BE-GerardNeural` | Homme | Français (Belgique) | Tier 1, 3 |

#### Statistiques de génération TTS

| Voix | Sexe | Accent | Fichiers | % |
|------|------|--------|---------|---|
| DeniseNeural | Femme | France | 7 034 | 34.6% |
| EloiseNeural | Femme | France | 7 035 | 34.6% |
| HenriNeural | Homme | France | 3 107 | 15.3% |
| GerardNeural | Homme | Belgique | 3 109 | 15.3% |
| RemyMultilingualNeural | Homme | France | 72 | 0.4% |
| **TOTAL** | | | **20 357** | **100%** |

#### Répartition par sexe et accent

| Catégorie | Valeur | Fichiers | % |
|-----------|--------|---------|---|
| **Sexe** | Femme | 14 069 | 69.1% |
| | Homme | 6 288 | 30.9% |
| **Accent** | Français (France) | 17 248 | 84.7% |
| | Français (Belgique) | 3 109 | 15.3% |

#### Répartition par tier

| Tier | Description | Fichiers | % |
|------|-------------|---------|---|
| Tier 1 | Core (×4 voix) | 11 562 | 56.8% |
| Tier 2 | Bulk (×2 voix) | 7 996 | 39.3% |
| Tier 3 | Rares (×4 voix) | 799 | 3.9% |

> Graphiques : `10_tts_voices.png`, `11_tts_sexe_accent.png`, `12_tts_tier_heatmap.png`

---

### Étape 4 — Augmentation audio (`step4_augmentation.py`)

Augmentations appliquées pour simuler des conditions réelles :
- Bruit de fond (blanc, rose, café, hôpital)
- Réverbération (room impulse response)
- Variation de vitesse (±10%)
- Variation de pitch (±2 semitones)

---

### Étape 5 — Préparation du dataset (`step5_dataset_prep.py`)

**Entrée :** Fichiers audio augmentés + textes  
**Sortie :** HuggingFace Dataset sauvegardé sur disque (`hf_dataset/`)

```python
DatasetDict({
    train:      18 321 exemples
    validation:  1 018 exemples
    test_tts:    1 018 exemples
    test_real:     181 exemples
})
```

Chaque exemple : `{audio, sentence, language}`

---

### Étape 6 — Fine-tuning Whisper Medium (`step6_finetune.py`)

**Modèle de base :** `openai/whisper-medium` (769M paramètres)  
**Méthode :** Full fine-tuning avec FP16

**Hyperparamètres clés :**
| Paramètre | Valeur |
|-----------|--------|
| Learning rate | 5e-6 |
| Batch effectif | 32 (batch 4 × grad_accum 8) |
| Max steps | 8 000 |
| Warmup steps | 500 |
| FP16 | Oui |
| Early stopping patience | 3 |
| Métrique de sélection | WER validation |

**Points techniques importants :**
- `forced_decoder_ids` fixés sur **français + transcribe** → évite le switch vers l'anglais sur les termes médicaux internationaux (stent, scanner, bypass…)
- `suppress_tokens = []` → aucun token médical supprimé
- `label_smoothing = 0.1` → meilleure généralisation
- Reprise automatique depuis le dernier checkpoint

**Progression de l'entraînement :**
| Step | WER val | CER val |
|------|---------|---------|
| 1 000 | 14.75% | 2.72% |
| 2 000 | 8.02% | 1.52% |
| 3 000 | 5.43% | 0.95% |
| 4 000 | 4.73% | 0.79% |
| 5 000 | 4.12% | 0.67% |
| 6 000 | 3.88% | 0.65% |
| **7 000** ✅ | **3.81%** | **0.64%** |
| 8 000 | 3.83% | 0.65% |

**Durée totale :** ~12 heures  
**Meilleur checkpoint :** `checkpoint-7000`  
**Sortie :** `E:\medical_asr_output\whisper_finetuned\final\`

---

### Étape 7 — Évaluation (`step7_evaluate.py`)

Évaluation sur `test_tts` et `test_real` vs baseline Whisper Medium.

**Résultats :**
- WER test_tts : **3.81%** (vs baseline ~40%)
- WER test_real : ~29% (modèle TTS non encore adapté au vrai docteur)

---

## Phase 2 — Adaptation aux enregistrements réels

### Préparation des données réelles (`prepare_real_dataset.py`)

**Sources originales :**

| Source | Fichiers | Transcriptions | Format audio |
|--------|----------|---------------|--------------|
| `DATAprete/` | `Mez (N).mp3` N=1..720 | `expression_médicale.rtf` | MP3 |
| `DATASET cérébral/` | `terme_head (N).mp3` N=1..289 | `textes_à_dicter_final head Mez.docx` | MP3 |

**Matching :** `Mez (N).mp3` → ligne N du RTF, `terme_head (N).mp3` → ligne N du DOCX

**Traitements appliqués :**
1. **Nettoyage transcriptions** — suppression des tirets en début de ligne (`- Examen...` → `Examen...`)
2. **Correction d'encodage** — texte stocké en CP1252 dans fichiers Latin-1 → fix `encode('latin-1').decode('cp1252')`
3. **Conversion MP3 → WAV 16 kHz mono** via librosa
4. **Suppression des silences** avec `librosa.effects.trim(top_db=30)` + padding 200ms au début pour ne pas couper le premier mot
5. **Split train/val** : 85% train (858 exemples) / 15% val (151 exemples)

**Sortie :** `data/real_processed/` (WAVs nettoyés) + 3 fichiers JSON

---

### Analyse du dataset réel (`analyze_audio.py`)

#### Statistiques globales

| Source | N | Durée moy | Durée totale | F0 moyen | Mots/fichier |
|--------|---|-----------|-------------|---------|-------------|
| DATAprete | 720 | 2.93 s | 35.1 min | 99.3 Hz | 5.2 |
| Cérébral | 289 | 3.24 s | 15.6 min | 106.7 Hz | 6.6 |
| **TOTAL** | **1 009** | **3.02 s** | **50.7 min** | **101.5 Hz** | **5.6** |

#### Estimation du genre par F0

Le genre est estimé à partir de la fréquence fondamentale médiane (F0) via `librosa.pyin` :
- F0 < 165 Hz → Homme
- F0 ≥ 165 Hz → Femme
- F0 = 0 Hz → Inconnu (silence trop long)

| Source | Homme | Femme | Inconnu |
|--------|-------|-------|---------|
| DATAprete | 446 (62%) | 40 (6%) | 234 (33%) |
| Cérébral | 274 (95%) | 8 (3%) | 7 (2%) |
| **TOTAL** | **720 (71%)** | **48 (5%)** | **241 (24%)** |

> La majorité des enregistrements proviennent d'un médecin de sexe masculin (F0 moyen ~100 Hz).  
> Le taux élevé "Inconnu" pour DATAprete s'explique par de nombreux fichiers très courts ou silencieux après trim.

> Graphiques : `01_durations.png`, `02_pitch_gender.png`, `03_transcription_stats.png`, `04_rms_levels.png`

---

### Analyse du silence avant/après traitement (`analyze_silence.py`)

Comparaison des caractéristiques audio entre les fichiers MP3 originaux et les WAVs traités.

#### Résultats globaux

| Source | Durée moy AVANT | Durée moy APRES | Silence début av | Silence début ap | Gain moyen |
|--------|----------------|----------------|-----------------|-----------------|-----------|
| DATAprete | 3.45 s | 2.93 s | 297 ms | 218 ms | 0.52 s |
| Cérébral | 3.95 s | 3.24 s | 493 ms | 202 ms | 0.71 s |
| **TOTAL** | **3.59 s** | **3.02 s** | **354 ms** | **214 ms** | **0.58 s** |

#### Impact du traitement

| Métrique | Valeur |
|---------|--------|
| Silence total supprimé | **581.7 s (9.7 min)** |
| Réduction moyenne par fichier | **16.6%** |
| Fichiers analysés | 1 009 |

> Le padding de 200ms après trim explique que le silence début APRES (~214ms) ≈ 200ms de padding ajouté.  
> Le silence de fin APRES est quasi nul (8ms) : le trim supprime efficacement les queues de silence.

> Graphiques : `05_duration_avant_apres.png`, `06_silence_debut_avant_apres.png`, `07_ratio_silence_avant_apres.png`, `08_gain_silence.png`, `09_waveforms_avant_apres.png`

---

### Évaluation avant fine-tuning

Évaluation du modèle phase 1 sur les 1 009 enregistrements réels :

```
WER : 29.63%
CER :  7.67%
```

**Analyse des erreurs principales :**
- Premier mot coupé : "apparition de deux" → "com de deux" (silence trimming trop agressif)
- Termes médicaux : "hill-sachs" → "il sacs", "hémosinus" → "hémos unus"
- Apostrophes : REF `présence dune` vs PRED `présence d'une` (le modèle est en réalité plus correct)

---

### Fine-tuning LoRA (`finetune_real.py`)

**Pourquoi LoRA ?**
- Dataset petit (858 exemples) → full fine-tuning = risque d'overfitting élevé
- LoRA entraîne seulement ~0.6% des paramètres → beaucoup moins d'overfitting
- 10× plus rapide que full fine-tuning
- Même qualité ou meilleure sur petits datasets

**Configuration LoRA :**
| Paramètre | Valeur |
|-----------|--------|
| Modèle de base | `checkpoint-7000` (meilleur WER TTS) |
| Modules cibles | `q_proj`, `v_proj` |
| Rang r | 16 |
| Alpha | 32 |
| Dropout | 0.05 |
| Paramètres entraînables | 4.7M / 769M (0.6%) |

**Hyperparamètres d'entraînement :**
| Paramètre | Valeur |
|-----------|--------|
| Learning rate | 1e-4 |
| Batch effectif | 32 (batch 4 × grad_accum 8) |
| Max steps | 300 |
| Eval steps | 100 |
| FP16 | Oui |
| Early stopping patience | 3 |

**Progression :**
| Step | WER val réel | CER val réel |
|------|-------------|-------------|
| 100 | 14.51% | 4.47% |
| 200 | 13.42% | 3.89% |
| **300** ✅ | **11.97%** | **3.68%** |

**Durée totale :** ~65 minutes  
**Amélioration WER :** 29.63% → **11.97%** (-60%)

**Post-traitement :** Les poids LoRA ont été fusionnés dans le modèle de base avec `merge_and_unload()` pour obtenir un modèle standalone.

**Sortie :** `E:\medical_asr_output\whisper_finetuned_real\final\`

---

## Résumé des performances

| Modèle | WER TTS val | WER Réel |
|--------|------------|---------|
| Baseline `whisper-medium` | ~40% | ~70% |
| Phase 1 — Full FT (TTS) | **3.81%** | 29.63% |
| Phase 2 — LoRA (réel) | — | **11.97%** |

---

## Environnement technique

| Composant | Version/Détail |
|-----------|---------------|
| GPU | NVIDIA 24 GB VRAM |
| Python | 3.9 (conda env `tf_env`) |
| PyTorch | + CUDA, FP16 |
| Transformers | HuggingFace |
| PEFT | 0.17.1 (LoRA) |
| Modèle de base | `openai/whisper-medium` (769M params) |
| TTS Engine | Microsoft Edge-TTS |
| Dataset TTS | 20 357 fichiers générés → 18 321 en train |
| Dataset réel | 1 009 enregistrements réels (50.7 min) |

---

## Utilisation du modèle final

```python
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import librosa
import torch

model_id = "amnbk/whisper-medium-medical-fr-v2"
processor = WhisperProcessor.from_pretrained(model_id)
model = WhisperForConditionalGeneration.from_pretrained(model_id).to("cuda")
model.eval()

model.generation_config.forced_decoder_ids = processor.tokenizer.get_decoder_prompt_ids(
    language="fr", task="transcribe"
)

# Transcrire un fichier audio
audio, _ = librosa.load("enregistrement.wav", sr=16000)
inputs = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to("cuda")

with torch.no_grad():
    predicted_ids = model.generate(inputs)

transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
print(transcription)
```

---

## Leçons apprises et points techniques

### Problèmes rencontrés et solutions

| Problème | Cause | Solution |
|----------|-------|---------|
| Switch vers l'anglais sur termes médicaux | Whisper utilise la détection de langue | Forcer `forced_decoder_ids = [fr, transcribe]` |
| `torchcodec` incompatible avec datasets | Version trop récente | `cast_column("audio", Audio(decode=False))` + chargement manuel |
| Dataloader lent sur Windows | `num_workers > 0` + multiprocessing Windows | `num_workers=0` |
| Dataset HF in-memory lent | `Dataset.from_dict()` + accès numpy Arrow | Sauvegarder avec `save_to_disk()`, charger avec `load_from_disk()` |
| GPU OOM avec batch 16 + LoRA | Mémoire fragmentée du processus précédent | Fermer le terminal + batch 4 + `PYTORCH_CUDA_ALLOC_CONF` |
| Encodage CP1252 dans RTF/DOCX | Fichiers créés sous Windows | `encode('latin-1').decode('cp1252')` |
| Premier mot coupé | Silence trimming trop agressif | Padding 200ms au début après trim |
| Upload HF interrompu | Instabilité réseau sur gros fichier (3GB) | `upload_folder()` avec reprise automatique |

### Choix architecturaux clés

1. **LoRA vs Full fine-tuning** pour la phase 2 : LoRA choisi car dataset réel petit (858 exemples), risque d'overfitting avec full FT. Résultat : meilleure généralisation.

2. **Partir de checkpoint-7000** et non du modèle final : le checkpoint-7000 avait le meilleur WER validation (3.81%) avant légère remontée à step 8000.

3. **Fusion des poids LoRA** (`merge_and_unload()`) : le modèle final est un modèle Whisper standard, utilisable sans la librairie PEFT.

4. **Deux modèles HF séparés** : `v1` (TTS) et `v2` (TTS+réel) pour traçabilité et comparaison.

5. **4 voix TTS diversifiées** : 2 voix féminines (France) + 1 voix masculine (France) + 1 voix masculine (Belgique) pour couvrir plusieurs accents et débits de parole.
