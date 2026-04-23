"""
Analyse statistique des voix TTS : sexe et accent.
Génère graphiques et tableau récapitulatif.
"""
import json
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter

MANIFEST  = Path(r"E:\medical_asr_output\tts_manifest.json")
AUG_DIR   = Path(r"E:\medical_asr_output\augmented_audio")
TTS_DIR   = Path(r"E:\medical_asr_output\tts_audio")
OUT_DIR   = Path(r"C:\Users\msi\medical_asr\docs_charts")
OUT_DIR.mkdir(exist_ok=True)

# ── Métadonnées des voix Edge-TTS utilisées ───────────────────────────────────
# Mapping : index voix → (nom, sexe, accent, pays, tier_mode)
# Le pipeline a été exécuté en mode local (4 voix v0-v3).
# Quelques fichiers v4-v6 ont été générés lors d'un test mode kaggle.
VOICE_META = {
    # --- Mode local (bulk du dataset) ---
    0: {"name": "fr-FR-DeniseNeural",   "sexe": "Femme", "accent": "Français (France)",  "code": "FR"},
    1: {"name": "fr-FR-EloiseNeural",   "sexe": "Femme", "accent": "Français (France)",  "code": "FR"},
    2: {"name": "fr-FR-HenriNeural",    "sexe": "Homme", "accent": "Français (France)",  "code": "FR"},
    3: {"name": "fr-BE-GerardNeural",   "sexe": "Homme", "accent": "Français (Belgique)","code": "BE"},
    # --- Mode kaggle (72 fichiers chacun, test partiel) ---
    4: {"name": "fr-FR-HenriNeural",            "sexe": "Homme", "accent": "Français (France)",   "code": "FR"},
    5: {"name": "fr-BE-GerardNeural",           "sexe": "Homme", "accent": "Français (Belgique)", "code": "BE"},
    6: {"name": "fr-FR-RemyMultilingualNeural", "sexe": "Homme", "accent": "Français (France)",   "code": "FR"},
}

# ── Chargement du manifeste ───────────────────────────────────────────────────
with open(MANIFEST, encoding="utf-8") as f:
    manifest = json.load(f)

done   = manifest["done"]
failed = manifest.get("failed", [])
print(f"[INFO] Fichiers générés : {len(done)}  |  Échecs : {len(failed)}")

# ── Comptages par voix et tier ────────────────────────────────────────────────
voice_cnt = Counter()
tier_cnt  = Counter()
vc_tier   = {}  # (vi, tier) -> count

for key in done:
    m  = re.match(r"(t\d+)_\d+_v(\d+)", key)
    if not m:
        continue
    tier = m.group(1)
    vi   = int(m.group(2))
    voice_cnt[vi] += 1
    tier_cnt[tier] += 1
    vc_tier[(vi, tier)] = vc_tier.get((vi, tier), 0) + 1

# ── Agrégation par sexe et accent ────────────────────────────────────────────
sexe_cnt   = Counter()
accent_cnt = Counter()
voice_rows = []

for vi in sorted(voice_cnt.keys()):
    meta  = VOICE_META.get(vi, {"name": f"v{vi}", "sexe": "Inconnu", "accent": "Inconnu", "code": "??"})
    count = voice_cnt[vi]
    sexe_cnt[meta["sexe"]]   += count
    accent_cnt[meta["accent"]] += count
    voice_rows.append({
        "vi"    : vi,
        "name"  : meta["name"],
        "sexe"  : meta["sexe"],
        "accent": meta["accent"],
        "count" : count,
        "pct"   : count / len(done) * 100,
    })

# ── Affichage texte ───────────────────────────────────────────────────────────
total = len(done)
print(f"\n{'='*70}")
print(f"{'STATISTIQUES TTS — VOIX / SEXE / ACCENT':^70}")
print(f"{'='*70}")
print(f"\n{'Voix':<38} {'Sexe':<8} {'Accent':<22} {'N':>6} {'%':>6}")
print("-"*70)
for r in voice_rows:
    print(f"  {r['name']:<36} {r['sexe']:<8} {r['accent']:<22} {r['count']:>6,} {r['pct']:>5.1f}%")

print(f"\n{'-'*70}")
print(f"  TOTAL                                               {total:>6,}  100.0%")

print(f"\n  Repartition par SEXE")
print(f"  {'-'*30}")
for s, c in sexe_cnt.items():
    print(f"  {s:<10} : {c:>6,}  ({100*c/total:.1f}%)")

print(f"\n  Repartition par ACCENT")
print(f"  {'-'*30}")
for a, c in accent_cnt.items():
    print(f"  {a:<25} : {c:>6,}  ({100*c/total:.1f}%)")

print(f"\n  Repartition par TIER")
print(f"  {'-'*30}")
for t in sorted(tier_cnt):
    c = tier_cnt[t]
    label = {"t1": "Tier 1 (core, multi-voix)", "t2": "Tier 2 (bulk, 2 voix)", "t3": "Tier 3 (rares, multi-voix)"}
    print(f"  {label.get(t,t):<30} : {c:>6,}  ({100*c/total:.1f}%)")


# ── FIGURE 1 : Répartition par voix (barres horizontales) ────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
colors_map = {"Femme": "#C62828", "Homme": "#1565C0"}
names  = [r["name"].replace("fr-FR-", "").replace("fr-BE-", "BE/").replace("fr-CH-", "CH/").replace("Neural","") for r in voice_rows]
counts = [r["count"] for r in voice_rows]
colors = [colors_map.get(r["sexe"], "#888") for r in voice_rows]

bars = ax.barh(names, counts, color=colors, edgecolor="white", alpha=0.85)
for bar, cnt in zip(bars, counts):
    ax.text(bar.get_width() + 80, bar.get_y() + bar.get_height()/2,
            f"{cnt:,} ({cnt/total*100:.1f}%)", va="center", fontsize=9)

ax.set_xlabel("Nombre de fichiers audio")
ax.set_title("Répartition des fichiers TTS par voix Edge-TTS\n(Rouge = Femme, Bleu = Homme)",
             fontsize=11, fontweight="bold")
ax.set_xlim(0, max(counts) * 1.22)
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor="#C62828", alpha=0.85, label="Femme"),
                   Patch(facecolor="#1565C0", alpha=0.85, label="Homme")]
ax.legend(handles=legend_elements, loc="lower right")
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(OUT_DIR / "10_tts_voices.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n[SAVE] 10_tts_voices.png")


# ── FIGURE 2 : Pie sexe + bar accent ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Statistiques TTS — Sexe et Accent des voix", fontsize=12, fontweight="bold")

# Pie sexe
sexe_labels = list(sexe_cnt.keys())
sexe_vals   = [sexe_cnt[l] for l in sexe_labels]
pie_colors  = [colors_map.get(l, "#888") for l in sexe_labels]
wedges, texts, autotexts = axes[0].pie(
    sexe_vals, labels=sexe_labels, colors=pie_colors,
    autopct="%1.1f%%", startangle=90,
    textprops={"fontsize": 11}, pctdistance=0.75,
    wedgeprops={"edgecolor": "white", "linewidth": 2, "alpha": 0.87}
)
for at in autotexts:
    at.set_fontsize(10)
    at.set_fontweight("bold")
axes[0].set_title(f"Répartition par sexe\n({total:,} fichiers au total)", fontsize=10)

# Bar accent
accent_labels = list(accent_cnt.keys())
accent_vals   = [accent_cnt[l] for l in accent_labels]
bar_colors = ["#1565C0", "#E53935", "#2E7D32", "#7B1FA2"][:len(accent_labels)]
bars = axes[1].bar(accent_labels, accent_vals, color=bar_colors, edgecolor="white", alpha=0.85)
for bar, val in zip(bars, accent_vals):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
                 f"{val:,}\n({val/total*100:.1f}%)", ha="center", va="bottom", fontsize=9)
axes[1].set_title("Répartition par accent", fontsize=10)
axes[1].set_ylabel("Nombre de fichiers")
axes[1].set_ylim(0, max(accent_vals) * 1.18)
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.savefig(OUT_DIR / "11_tts_sexe_accent.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVE] 11_tts_sexe_accent.png")


# ── FIGURE 3 : Répartition par tier et voix (heatmap) ────────────────────────
tiers = sorted(set(t for _, t in vc_tier))
vis   = sorted(voice_cnt.keys())
matrix = np.array([[vc_tier.get((vi, t), 0) for t in tiers] for vi in vis])

fig, ax = plt.subplots(figsize=(8, 5))
im = ax.imshow(matrix, aspect="auto", cmap="Blues")
plt.colorbar(im, ax=ax, label="Nombre de fichiers")

ax.set_xticks(range(len(tiers)))
ax.set_xticklabels([{"t1": "Tier 1\n(core, ×8 voix)", "t2": "Tier 2\n(bulk, ×2 voix)", "t3": "Tier 3\n(rares, ×8 voix)"}.get(t, t) for t in tiers])
voice_ylabels = [VOICE_META[vi]["name"].replace("fr-FR-","").replace("fr-BE-","BE/").replace("Neural","") + f" ({VOICE_META[vi]['sexe'][0]})" for vi in vis]
ax.set_yticks(range(len(vis)))
ax.set_yticklabels(voice_ylabels)

for i, vi in enumerate(vis):
    for j, t in enumerate(tiers):
        val = matrix[i, j]
        ax.text(j, i, f"{val:,}" if val > 0 else "–",
                ha="center", va="center", fontsize=8,
                color="white" if val > 3000 else "black")

ax.set_title("Distribution des fichiers TTS par voix et tier", fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig(OUT_DIR / "12_tts_tier_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVE] 12_tts_tier_heatmap.png")


print(f"\n[DONE] Graphiques enregistres -> {OUT_DIR}")
