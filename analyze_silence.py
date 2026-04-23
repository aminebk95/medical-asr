"""
Analyse comparative silence AVANT vs APRÈS traitement.
Génère 4 graphiques de comparaison.
"""
import re
import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm.auto import tqdm

DATA_DIR  = Path(r"C:\Users\msi\medical_asr\data")
DP_DIR    = DATA_DIR / "DATAprete"
CB_DIR    = next(DATA_DIR.glob("DATASET*"))
PROC_DIR  = DATA_DIR / "real_processed"
OUT_DIR   = Path(r"C:\Users\msi\medical_asr\docs_charts")
OUT_DIR.mkdir(exist_ok=True)

TOP_DB    = 30    # seuil utilisé lors du traitement
SR        = 16000
PAD_MS    = 200   # padding ajouté après trim (ms)

def extract_number(name):
    m = re.search(r"\((\d+)\)", name)
    return int(m.group(1)) if m else -1

def measure_silence(audio, sr, top_db=TOP_DB):
    """Retourne silence_debut_s, silence_fin_s, duree_totale_s, duree_utile_s."""
    total_s = len(audio) / sr
    _, intervals = librosa.effects.trim(audio, top_db=top_db)
    debut_s = intervals[0] / sr
    fin_s   = total_s - intervals[1] / sr
    utile_s = (intervals[1] - intervals[0]) / sr
    return debut_s, fin_s, total_s, utile_s

# ── Collecte des paires avant/après ──────────────────────────────────────────
print("[...] Chargement et analyse des fichiers...")

pairs = []
sources = [
    (sorted(DP_DIR.glob("*.mp3"), key=lambda f: extract_number(f.name)), "dp", "DATAprete"),
    (sorted(CB_DIR.glob("*.mp3"), key=lambda f: extract_number(f.name)), "cb", "Cérébral"),
]

errors = []
for mp3_list, prefix, src_name in sources:
    for mp3 in tqdm(mp3_list[:], desc=src_name):
        n = extract_number(mp3.name)
        if n < 0:
            continue
        proc = PROC_DIR / f"{prefix}_{n:04d}.wav"
        if not proc.exists():
            errors.append(f"MISSING proc: {proc}")
            continue
        try:
            raw,    _ = librosa.load(str(mp3),  sr=SR, mono=True)
            proc_a, _ = librosa.load(str(proc), sr=SR, mono=True)

            sil_deb_av, sil_fin_av, dur_av, utile_av = measure_silence(raw,    SR)
            sil_deb_ap, sil_fin_ap, dur_ap, utile_ap = measure_silence(proc_a, SR)

            pairs.append({
                "source"       : src_name,
                "n"            : n,
                "dur_avant"    : dur_av,
                "sil_deb_avant": sil_deb_av,
                "sil_fin_avant": sil_fin_av,
                "utile_avant"  : utile_av,
                "ratio_sil_av" : (sil_deb_av + sil_fin_av) / dur_av * 100 if dur_av > 0 else 0,
                "dur_apres"    : dur_ap,
                "sil_deb_apres": sil_deb_ap,
                "sil_fin_apres": sil_fin_ap,
                "utile_apres"  : utile_ap,
                "ratio_sil_ap" : (sil_deb_ap + sil_fin_ap) / dur_ap * 100 if dur_ap > 0 else 0,
                "gain_s"       : dur_av - dur_ap,
                "gain_pct"     : (dur_av - dur_ap) / dur_av * 100 if dur_av > 0 else 0,
            })
        except Exception as e:
            errors.append(f"{mp3.name}: {e}")

if errors:
    print(f"[WARN] {len(errors)} erreurs — exemples:")
    for e in errors[:5]:
        print(f"  {e}")

print(f"[INFO] {len(pairs)} paires analysées")
dp_p = [p for p in pairs if p["source"] == "DATAprete"]
cb_p = [p for p in pairs if p["source"] == "Cérébral"]

# ── Stats texte ───────────────────────────────────────────────────────────────
print(f"\n{'='*65}")
print(f"{'COMPARAISON SILENCE AVANT / APRÈS':^65}")
print(f"{'='*65}")
print(f"\n{'Source':<14} {'Durée moy av':>12} {'Durée moy ap':>12} {'Sil deb av':>10} {'Sil deb ap':>10} {'Gain moy':>9}")
print("-"*65)
for name, lst in [("DATAprete", dp_p), ("Cérébral", cb_p), ("TOTAL", pairs)]:
    dav = np.mean([p["dur_avant"]    for p in lst])
    dap = np.mean([p["dur_apres"]    for p in lst])
    sav = np.mean([p["sil_deb_avant"]for p in lst])
    sap = np.mean([p["sil_deb_apres"]for p in lst])
    g   = np.mean([p["gain_s"]       for p in lst])
    print(f"{name:<14} {dav:>11.2f}s {dap:>11.2f}s {sav:>9.3f}s {sap:>9.3f}s {g:>8.2f}s")

total_saved = sum(p["gain_s"] for p in pairs)
print(f"\n  Silence total supprimé : {total_saved:.1f}s ({total_saved/60:.1f} min)")
print(f"  Réduction moyenne      : {np.mean([p['gain_pct'] for p in pairs]):.1f}%")


# ── FIGURE 1 : Durée totale avant/après ──────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Durée totale des fichiers audio — Avant vs Après suppression du silence",
             fontsize=12, fontweight="bold")

for ax, (name, lst) in zip(axes, [("DATAprete", dp_p), ("Cérébral", cb_p)]):
    av = [p["dur_avant"] for p in lst]
    ap = [p["dur_apres"] for p in lst]
    x  = np.arange(len(av))
    ax.plot(x, av, color="#1565C0", linewidth=0.8, alpha=0.6, label=f"Avant (moy={np.mean(av):.2f}s)")
    ax.plot(x, ap, color="#E53935", linewidth=0.8, alpha=0.6, label=f"Après (moy={np.mean(ap):.2f}s)")
    ax.fill_between(x, ap, av, alpha=0.15, color="#FF8F00", label="Silence supprimé")
    ax.set_title(name)
    ax.set_xlabel("Index fichier")
    ax.set_ylabel("Durée (s)")
    ax.legend(fontsize=9)
    ax.set_xlim(0, len(x))

plt.tight_layout()
plt.savefig(OUT_DIR / "05_duration_avant_apres.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n[SAVE] 05_duration_avant_apres.png")


# ── FIGURE 2 : Histogramme silence début ─────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Silence en DÉBUT de fichier — Avant vs Après traitement",
             fontsize=12, fontweight="bold")

for ax, (name, lst) in zip(axes, [("DATAprete", dp_p), ("Cérébral", cb_p)]):
    sav = [p["sil_deb_avant"] for p in lst]
    sap = [p["sil_deb_apres"] for p in lst]
    bins = np.linspace(0, max(max(sav), max(sap)) + 0.1, 30)
    ax.hist(sav, bins=bins, color="#1565C0", alpha=0.7, label=f"Avant  (moy={np.mean(sav)*1000:.0f}ms)")
    ax.hist(sap, bins=bins, color="#E53935", alpha=0.7, label=f"Après  (moy={np.mean(sap)*1000:.0f}ms)")
    ax.axvline(0.2, color="green", linestyle="--", linewidth=1.5, label="Padding 200ms ajouté")
    ax.set_title(name)
    ax.set_xlabel("Silence initial (s)")
    ax.set_ylabel("Nombre de fichiers")
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(OUT_DIR / "06_silence_debut_avant_apres.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVE] 06_silence_debut_avant_apres.png")


# ── FIGURE 3 : Ratio silence (%) avant/après ─────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Ratio de silence (%) — Avant vs Après traitement",
             fontsize=12, fontweight="bold")

for ax, (name, lst) in zip(axes, [("DATAprete", dp_p), ("Cérébral", cb_p)]):
    rav = [p["ratio_sil_av"] for p in lst]
    rap = [p["ratio_sil_ap"] for p in lst]
    bins = np.linspace(0, max(max(rav), max(rap)) + 1, 30)
    ax.hist(rav, bins=bins, color="#1565C0", alpha=0.7,
            label=f"Avant  (moy={np.mean(rav):.1f}%)")
    ax.hist(rap, bins=bins, color="#E53935", alpha=0.7,
            label=f"Après  (moy={np.mean(rap):.1f}%)")
    ax.set_title(name)
    ax.set_xlabel("% de silence dans le fichier")
    ax.set_ylabel("Nombre de fichiers")
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(OUT_DIR / "07_ratio_silence_avant_apres.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVE] 07_ratio_silence_avant_apres.png")


# ── FIGURE 4 : Gain par fichier (boxplot + scatter) ──────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Silence supprimé par fichier (gain en secondes)",
             fontsize=12, fontweight="bold")

# Boxplot
data_box  = [[p["gain_s"] for p in dp_p], [p["gain_s"] for p in cb_p]]
bp = axes[0].boxplot(data_box, patch_artist=True, widths=0.4,
                     medianprops=dict(color="black", linewidth=2))
bp["boxes"][0].set_facecolor("#2196F3")
bp["boxes"][1].set_facecolor("#FF5722")
axes[0].set_xticklabels(["DATAprete", "Cérébral"])
axes[0].set_ylabel("Silence supprimé (s)")
axes[0].set_title("Distribution du gain")
axes[0].axhline(0, color="gray", linestyle="--", linewidth=1)

# Scatter : durée avant vs gain
for lst, color, label in [(dp_p, "#2196F3", "DATAprete"), (cb_p, "#FF5722", "Cérébral")]:
    axes[1].scatter(
        [p["dur_avant"] for p in lst],
        [p["gain_s"]    for p in lst],
        c=color, alpha=0.5, s=20, label=label
    )
axes[1].set_xlabel("Durée originale (s)")
axes[1].set_ylabel("Silence supprimé (s)")
axes[1].set_title("Durée originale vs Gain")
axes[1].legend()
axes[1].axhline(0, color="gray", linestyle="--", linewidth=1)

plt.tight_layout()
plt.savefig(OUT_DIR / "08_gain_silence.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVE] 08_gain_silence.png")


# ── FIGURE 5 : Waveform exemple avant/après (5 fichiers) ─────────────────────
fig, axes = plt.subplots(5, 2, figsize=(14, 12))
fig.suptitle("Exemples de formes d'onde — Avant vs Après suppression du silence",
             fontsize=12, fontweight="bold")

sample_pairs = pairs[:5]
for i, p in enumerate(sample_pairs):
    src_dir = DP_DIR if p["source"] == "DATAprete" else CB_DIR
    prefix  = "dp" if p["source"] == "DATAprete" else "cb"
    n       = p["n"]

    if p["source"] == "DATAprete":
        mp3 = DP_DIR / f"Mez ({n}).mp3"
    else:
        mp3 = CB_DIR / f"terme_head ({n}).mp3"

    proc = PROC_DIR / f"{prefix}_{n:04d}.wav"
    if not mp3.exists() or not proc.exists():
        continue

    raw_a,  _ = librosa.load(str(mp3),  sr=SR, mono=True)
    proc_a, _ = librosa.load(str(proc), sr=SR, mono=True)

    t_raw  = np.linspace(0, len(raw_a)  / SR, len(raw_a))
    t_proc = np.linspace(0, len(proc_a) / SR, len(proc_a))

    axes[i, 0].plot(t_raw,  raw_a,  color="#1565C0", linewidth=0.5, alpha=0.8)
    axes[i, 0].set_title(f"[{p['source']}] {mp3.name} — AVANT ({len(raw_a)/SR:.2f}s)", fontsize=9)
    axes[i, 0].set_xlim(0, max(t_raw[-1], t_proc[-1]))
    axes[i, 0].set_ylabel("Amplitude")
    axes[i, 0].axhline(0, color="gray", linewidth=0.3)

    axes[i, 1].plot(t_proc, proc_a, color="#E53935", linewidth=0.5, alpha=0.8)
    axes[i, 1].set_title(f"APRÈS ({len(proc_a)/SR:.2f}s) — gain: {p['gain_s']:.2f}s ({p['gain_pct']:.0f}%)", fontsize=9)
    axes[i, 1].set_xlim(0, max(t_raw[-1], t_proc[-1]))
    axes[i, 1].set_ylabel("Amplitude")
    axes[i, 1].axhline(0, color="gray", linewidth=0.3)

for ax in axes.flat:
    ax.set_xlabel("Temps (s)")

plt.tight_layout()
plt.savefig(OUT_DIR / "09_waveforms_avant_apres.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVE] 09_waveforms_avant_apres.png")

print(f"\n[DONE] Tous les graphiques -> {OUT_DIR}")
