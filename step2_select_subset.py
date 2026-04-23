"""
Étape 2 — Sélection intelligente par Greedy Set-Cover.

Entrée  : medical_vocabulary.json, row_terms.pkl, paths.json
Sortie  : selection.pkl  (tier1_idx, tier2_idx, tier3_texts)
          tier1.csv / tier2.csv / tier3.csv
"""
import json
import math
import pickle
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

from config import (
    WORK_DIR, TARGET_COVERAGE, TIER1_SIZE, TIER2_MAX,
    TIER3_RARE_MAX, MEDICAL_TEMPLATES,
)


def greedy_set_cover(row_terms_list: list, all_terms: set, target_n: int):
    """
    Algorithme greedy : sélectionne les lignes qui couvrent
    le plus de termes encore non couverts à chaque itération.
    """
    covered       = set()
    selected_rows = []
    remaining_idx = list(range(len(row_terms_list)))

    with tqdm(total=target_n, desc="Set-cover") as pbar:
        while len(covered) < target_n and remaining_idx:
            best_idx, best_gain = -1, -1
            for i in remaining_idx:
                gain = len(row_terms_list[i] - covered)
                if gain > best_gain:
                    best_gain, best_idx = gain, i
            if best_idx == -1 or best_gain == 0:
                break
            new_terms = row_terms_list[best_idx] - covered
            covered  |= new_terms
            selected_rows.append(best_idx)
            remaining_idx.remove(best_idx)
            pbar.update(len(new_terms))

    return selected_rows, covered


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    # ── Chargement ────────────────────────────────────────────────────────────
    with open(WORK_DIR / "paths.json") as f:
        paths = json.load(f)
    df = pd.read_csv(paths["csv_file"])

    with open(WORK_DIR / "medical_vocabulary.json", encoding="utf-8") as f:
        vocab_data = json.load(f)
    with open(WORK_DIR / "row_terms.pkl", "rb") as f:
        row_terms_list = pickle.load(f)

    all_terms = set(vocab_data["all_terms_freq"].keys())
    target_n  = math.ceil(len(all_terms) * TARGET_COVERAGE)
    print(f"Objectif : {TARGET_COVERAGE*100:.0f}% → {target_n:,} / {len(all_terms):,} termes")

    # ── Greedy Set-Cover ──────────────────────────────────────────────────────
    print("\n[...] Greedy set-cover en cours...")
    selected_rows, covered = greedy_set_cover(row_terms_list, all_terms, target_n)

    coverage_pct = len(covered) / len(all_terms) * 100
    print(f"\n[OK] Set-cover terminé")
    print(f"   Lignes core sélectionnées : {len(selected_rows):,}")
    print(f"   Couverture                : {coverage_pct:.2f}%")

    # ── Construction des tiers ────────────────────────────────────────────────
    selected_set = set(selected_rows)

    tier1_idx = selected_rows[:TIER1_SIZE]
    tier2_idx = [
        i for i in range(len(df)) if i not in selected_set
    ][:TIER2_MAX]

    # Tier 3 : phrases template pour les termes rares
    rare_terms  = list(vocab_data["rare_terms"].keys())[:TIER3_RARE_MAX]
    tier3_texts = []
    for term in rare_terms:
        sentence = random.choice(MEDICAL_TEMPLATES).format(term=term)
        tier3_texts.append({"texte": sentence, "tier": 3, "term": term})

    print(f"\n   Tier 1 (core, 8 voix) : {len(tier1_idx):,} lignes")
    print(f"   Tier 2 (bulk, 2 voix) : {len(tier2_idx):,} lignes")
    print(f"   Tier 3 (rares, 8 vx)  : {len(tier3_texts):,} phrases")

    total_tts = len(tier1_idx) * 8 + len(tier2_idx) * 2 + len(tier3_texts) * 8
    print(f"\n   Total fichiers TTS attendus : ~{total_tts:,}")

    # ── Sauvegarde ────────────────────────────────────────────────────────────
    selection = {
        "tier1_idx"   : tier1_idx,
        "tier2_idx"   : tier2_idx,
        "tier3_texts" : tier3_texts,
        "coverage_pct": coverage_pct,
    }
    with open(WORK_DIR / "selection.pkl", "wb") as f:
        pickle.dump(selection, f)

    df.iloc[tier1_idx].to_csv(WORK_DIR / "tier1.csv", index=False)
    df.iloc[tier2_idx].to_csv(WORK_DIR / "tier2.csv", index=False)
    pd.DataFrame(tier3_texts).to_csv(WORK_DIR / "tier3.csv", index=False)

    print(f"\n[SAVE] Sélection sauvegardée → {WORK_DIR}")


if __name__ == "__main__":
    main()
