"""
Étape 1 — Extraction du vocabulaire médical.

Entrée  : corpus_corrige_concat.csv (47 995 lignes)
Sortie  : medical_vocabulary.json
          row_terms.pkl  (liste des sets de termes par ligne)
          paths.json     (chemins réutilisés par les étapes suivantes)
"""
import json
import pickle
import re
from collections import Counter
from pathlib import Path

import kagglehub
import pandas as pd
from tqdm.auto import tqdm

from config import (
    WORK_DIR, DATA_CSV, AUDIO_DIR,
    MEDICAL_SUFFIXES, COMMON_WORDS,
)

ABBREV_RE = re.compile(r"\b[A-ZÀÂÉÈÊËÏÎÔÙÛÜ]{2,6}\b")


def extract_medical_terms(text: str) -> set:
    """Extrait les termes médicaux (suffixes + abréviations) d'un texte."""
    terms = set()
    words = re.findall(r"[a-zàâäéèêëïîôùûüçA-ZÀÂÄÉÈÊËÏÎÔÙÛÜÇ\-']+", text)
    for word in words:
        w = word.lower()
        if len(w) >= 6:
            for suf in MEDICAL_SUFFIXES:
                if w.endswith(suf) and len(w) > len(suf) + 2:
                    terms.add(w)
                    break
    for ab in ABBREV_RE.findall(text):
        if ab not in COMMON_WORDS and len(ab) >= 2:
            terms.add(ab)
    return terms


def normalize_text(text: str) -> str:
    text = re.sub(r"[^\w\s\-'.,:;!?()\u00C0-\u024F]", "", str(text))
    return re.sub(r"\s+", " ", text).lower().strip()


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    # ── Chargement datasets Kaggle ────────────────────────────────────────────
    if DATA_CSV is None:
        data_path = kagglehub.dataset_download("nadandan/data-reel")
        csv_file  = next(Path(data_path).rglob("*.csv"))
    else:
        data_path = str(Path(DATA_CSV).parent)
        csv_file  = Path(DATA_CSV)

    if AUDIO_DIR is None:
        audio_path = kagglehub.dataset_download("nadandan/whisper")
    else:
        audio_path = str(AUDIO_DIR)

    print(f"CSV corpus  : {csv_file}")
    print(f"Audios réels: {audio_path}")

    df = pd.read_csv(csv_file)
    print(f"\nCorpus : {len(df):,} lignes")
    print(f"Colonnes  : {list(df.columns)}")
    print(f"Modalités : {df['modalite'].value_counts().to_dict()}")

    # ── Extraction ────────────────────────────────────────────────────────────
    print("\n[...] Extraction des termes médicaux...")
    term_counter   = Counter()
    row_terms_list = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Analyse"):
        terms = extract_medical_terms(str(row.get("texte", "")))
        row_terms_list.append(terms)
        term_counter.update(terms)

    print(f"\n[OK] {len(term_counter):,} termes uniques")
    print(f"   Occurrences totales : {sum(term_counter.values()):,}")

    # ── Catégorisation ────────────────────────────────────────────────────────
    rare   = {t: c for t, c in term_counter.items() if c <= 2}
    mid    = {t: c for t, c in term_counter.items() if 3 <= c <= 10}
    common = {t: c for t, c in term_counter.items() if c > 10}

    print(f"   Rares  (≤2)   : {len(rare):,}")
    print(f"   Moyen  (3-10) : {len(mid):,}")
    print(f"   Commun (>10)  : {len(common):,}")

    print("\n[TOP] Top-30 termes :")
    for term, cnt in term_counter.most_common(30):
        print(f"   {term:<30} {cnt:>6}")

    # ── Sauvegarde ────────────────────────────────────────────────────────────
    vocab_data = {
        "total_terms"   : len(term_counter),
        "rare_terms"    : rare,
        "mid_terms"     : mid,
        "common_terms"  : common,
        "all_terms_freq": dict(term_counter.most_common()),
    }

    with open(WORK_DIR / "medical_vocabulary.json", "w", encoding="utf-8") as f:
        json.dump(vocab_data, f, ensure_ascii=False, indent=2)

    with open(WORK_DIR / "row_terms.pkl", "wb") as f:
        pickle.dump(row_terms_list, f)

    with open(WORK_DIR / "paths.json", "w") as f:
        json.dump({
            "data_path" : str(data_path),
            "audio_path": str(audio_path),
            "csv_file"  : str(csv_file),
        }, f)

    print(f"\n[SAVE] Vocabulaire → {WORK_DIR / 'medical_vocabulary.json'}")


if __name__ == "__main__":
    main()
