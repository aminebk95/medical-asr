"""
Analyse des caractéristiques audio du dataset réel.
Génère des statistiques et graphiques pour la documentation.
"""
import json
import re
import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from tqdm.auto import tqdm

DATA_DIR  = Path(r"C:\Users\msi\medical_asr\data")
OUT_DIR   = Path(r"C:\Users\msi\medical_asr\docs_charts")
OUT_DIR.mkdir(exist_ok=True)

DATASET_JSON = DATA_DIR / "real_dataset.json"

with open(DATASET_JSON, encoding="utf-8") as f:
    data = json.load(f)

data = [d for d in data if Path(d["audio_path"]).exists()]
print(f"[INFO] {len(data)} fichiers analysés")

# ── Extraction des features audio ─────────────────────────────────────────────
records = []
for item in tqdm(data, desc="Analyse audio"):
    try:
        audio, sr = librosa.load(item["audio_path"], sr=16000, mono=True)
        duration  = len(audio) / sr
        rms       = float(np.sqrt(np.mean(audio**2)))
        db        = float(20 * np.log10(rms + 1e-9))

        # Estimation F0 (pitch fondamental) via pyin
        f0, voiced_flag, _ = librosa.pyin(
            audio, fmin=60, fmax=400,
            sr=sr, frame_length=2048
        )
        f0_voiced = f0[voiced_flag] if voiced_flag is not None else np.array([])
        mean_f0   = float(np.nanmedian(f0_voiced)) if len(f0_voiced) > 0 else 0.0

        # Estimation du genre par F0 médian
        # Male: F0 < 165 Hz  |  Female: F0 >= 165 Hz
        if mean_f0 == 0:
            gender = "inconnu"
        elif mean_f0 < 165:
            gender = "homme"
        else:
            gender = "femme"

        n_words = len(item["transcription"].split())

        records.append({
            "source"    : item["source"],
            "file"      : Path(item["audio_path"]).name,
            "duration"  : duration,
            "rms_db"    : db,
            "mean_f0"   : mean_f0,
            "gender"    : gender,
            "n_words"   : n_words,
            "transcription": item["transcription"],
        })
    except Exception as e:
        pass

print(f"\n[INFO] {len(records)} fichiers analysés avec succès")

# ── Statistiques globales ─────────────────────────────────────────────────────
dp  = [r for r in records if r["source"] == "dataprete"]
cb  = [r for r in records if r["source"] == "cerebral"]
all_r = records

def stats(lst, key):
    vals = [r[key] for r in lst if r[key] > 0]
    if not vals:
        return {"mean": 0, "min": 0, "max": 0, "total": 0, "std": 0}
    return {
        "mean" : round(np.mean(vals), 2),
        "min"  : round(np.min(vals), 2),
        "max"  : round(np.max(vals), 2),
        "total": round(np.sum(vals), 1),
        "std"  : round(np.std(vals), 2),
    }

print("\n" + "="*65)
print(f"{'STATISTIQUES AUDIO':^65}")
print("="*65)
print(f"\n{'Source':<15} {'N':>5} {'Durée moy':>10} {'Durée tot':>10} {'F0 moy':>8} {'N mots moy':>12}")
print("-"*65)
for name, lst in [("DATAprete", dp), ("Cérébral", cb), ("TOTAL", all_r)]:
    d = stats(lst, "duration")
    f = stats(lst, "mean_f0")
    w = stats(lst, "n_words")
    print(f"{name:<15} {len(lst):>5} {d['mean']:>9.2f}s {d['total']:>9.1f}s {f['mean']:>7.1f}Hz {w['mean']:>11.1f}")

# Genre
print(f"\n{'RÉPARTITION GENRE':^65}")
print("-"*65)
for name, lst in [("DATAprete", dp), ("Cérébral", cb), ("TOTAL", all_r)]:
    h = sum(1 for r in lst if r["gender"] == "homme")
    f = sum(1 for r in lst if r["gender"] == "femme")
    u = sum(1 for r in lst if r["gender"] == "inconnu")
    t = len(lst)
    print(f"{name:<15} Homme: {h:3d} ({100*h/t:.0f}%)  Femme: {f:3d} ({100*f/t:.0f}%)  Inconnu: {u:3d}")

# ── Figure 1 : Distribution des durées ───────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("Distribution des durées audio par source", fontsize=13, fontweight="bold")

colors = {"dataprete": "#2196F3", "cerebral": "#FF5722"}
for ax, (name, lst, color) in zip(axes[:2], [
    ("DATAprete (Mez)", dp, "#2196F3"),
    ("Cérébral (terme_head)", cb, "#FF5722"),
]):
    durations = [r["duration"] for r in lst]
    ax.hist(durations, bins=25, color=color, edgecolor="white", alpha=0.85)
    ax.axvline(np.mean(durations), color="black", linestyle="--", linewidth=1.5, label=f"Moy: {np.mean(durations):.2f}s")
    ax.set_title(name)
    ax.set_xlabel("Durée (s)")
    ax.set_ylabel("Nombre de fichiers")
    ax.legend()

# Combined
all_dur_dp = [r["duration"] for r in dp]
all_dur_cb = [r["duration"] for r in cb]
axes[2].hist(all_dur_dp, bins=20, color="#2196F3", edgecolor="white", alpha=0.7, label="DATAprete")
axes[2].hist(all_dur_cb, bins=20, color="#FF5722", edgecolor="white", alpha=0.7, label="Cérébral")
axes[2].axvline(np.mean([r["duration"] for r in all_r]), color="black", linestyle="--", linewidth=1.5, label=f"Moy globale: {np.mean([r['duration'] for r in all_r]):.2f}s")
axes[2].set_title("Combiné")
axes[2].set_xlabel("Durée (s)")
axes[2].legend()
plt.tight_layout()
plt.savefig(OUT_DIR / "01_durations.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n[SAVE] 01_durations.png")

# ── Figure 2 : Distribution F0 (pitch) et genre ──────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
fig.suptitle("Analyse du pitch fondamental (F0) — Estimation du genre", fontsize=13, fontweight="bold")

# F0 distributions
f0_dp = [r["mean_f0"] for r in dp if r["mean_f0"] > 0]
f0_cb = [r["mean_f0"] for r in cb if r["mean_f0"] > 0]
axes[0].hist(f0_dp, bins=25, color="#2196F3", edgecolor="white", alpha=0.7, label="DATAprete")
axes[0].hist(f0_cb, bins=25, color="#FF5722", edgecolor="white", alpha=0.7, label="Cérébral")
axes[0].axvline(165, color="green", linestyle="--", linewidth=2, label="Seuil M/F: 165 Hz")
axes[0].set_xlabel("F0 médian (Hz)")
axes[0].set_ylabel("Nombre de fichiers")
axes[0].set_title("Distribution du pitch (F0)")
axes[0].legend()

# Genre pie charts
gender_data = {}
for src, lst in [("DATAprete", dp), ("Cérébral", cb)]:
    h = sum(1 for r in lst if r["gender"] == "homme")
    f_c = sum(1 for r in lst if r["gender"] == "femme")
    u = sum(1 for r in lst if r["gender"] == "inconnu")
    gender_data[src] = (h, f_c, u)

x = np.arange(2)
w = 0.25
labels = ["DATAprete", "Cérébral"]
hommes  = [gender_data[l][0] for l in labels]
femmes  = [gender_data[l][1] for l in labels]
inconnu = [gender_data[l][2] for l in labels]

axes[1].bar(x - w, hommes,  w, label="Homme",   color="#1565C0", alpha=0.85)
axes[1].bar(x,     femmes,  w, label="Femme",   color="#C62828", alpha=0.85)
axes[1].bar(x + w, inconnu, w, label="Inconnu", color="#9E9E9E", alpha=0.85)
axes[1].set_xticks(x)
axes[1].set_xticklabels(labels)
axes[1].set_ylabel("Nombre de fichiers")
axes[1].set_title("Répartition estimée du genre par source")
axes[1].legend()
plt.tight_layout()
plt.savefig(OUT_DIR / "02_pitch_gender.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVE] 02_pitch_gender.png")

# ── Figure 3 : Longueur des transcriptions ────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
fig.suptitle("Longueur des transcriptions", fontsize=13, fontweight="bold")

words_dp = [r["n_words"] for r in dp]
words_cb = [r["n_words"] for r in cb]
axes[0].hist(words_dp, bins=20, color="#2196F3", edgecolor="white", alpha=0.7, label=f"DATAprete (moy={np.mean(words_dp):.1f})")
axes[0].hist(words_cb, bins=20, color="#FF5722", edgecolor="white", alpha=0.7, label=f"Cérébral (moy={np.mean(words_cb):.1f})")
axes[0].set_xlabel("Nombre de mots")
axes[0].set_ylabel("Nombre de fichiers")
axes[0].set_title("Distribution du nombre de mots")
axes[0].legend()

# Rapport mots/durée (débit de parole)
debit_dp = [r["n_words"] / r["duration"] * 60 for r in dp if r["duration"] > 0]
debit_cb = [r["n_words"] / r["duration"] * 60 for r in cb if r["duration"] > 0]
axes[1].hist(debit_dp, bins=20, color="#2196F3", edgecolor="white", alpha=0.7, label=f"DATAprete (moy={np.mean(debit_dp):.0f})")
axes[1].hist(debit_cb, bins=20, color="#FF5722", edgecolor="white", alpha=0.7, label=f"Cérébral (moy={np.mean(debit_cb):.0f})")
axes[1].set_xlabel("Mots par minute")
axes[1].set_ylabel("Nombre de fichiers")
axes[1].set_title("Débit de parole (mots/min)")
axes[1].legend()
plt.tight_layout()
plt.savefig(OUT_DIR / "03_transcription_stats.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVE] 03_transcription_stats.png")

# ── Figure 4 : Niveau sonore (RMS dB) ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 4))
fig.suptitle("Niveau sonore RMS par source", fontsize=13, fontweight="bold")
rms_dp = [r["rms_db"] for r in dp]
rms_cb = [r["rms_db"] for r in cb]
ax.hist(rms_dp, bins=25, color="#2196F3", edgecolor="white", alpha=0.7, label=f"DATAprete (moy={np.mean(rms_dp):.1f} dB)")
ax.hist(rms_cb, bins=25, color="#FF5722", edgecolor="white", alpha=0.7, label=f"Cérébral (moy={np.mean(rms_cb):.1f} dB)")
ax.set_xlabel("Niveau RMS (dB)")
ax.set_ylabel("Nombre de fichiers")
ax.legend()
plt.tight_layout()
plt.savefig(OUT_DIR / "04_rms_levels.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVE] 04_rms_levels.png")

# ── Résumé final ──────────────────────────────────────────────────────────────
total_dur = sum(r["duration"] for r in records)
h_total   = sum(1 for r in records if r["gender"] == "homme")
f_total   = sum(1 for r in records if r["gender"] == "femme")
u_total   = sum(1 for r in records if r["gender"] == "inconnu")

print(f"\n{'='*65}")
print(f"{'RÉSUMÉ FINAL':^65}")
print(f"{'='*65}")
print(f"  Fichiers analysés     : {len(records)}")
print(f"  Durée totale          : {total_dur/60:.1f} minutes ({total_dur:.0f}s)")
print(f"  Durée moyenne         : {total_dur/len(records):.2f}s")
print(f"  Genre estimé Homme    : {h_total} ({100*h_total/len(records):.0f}%)")
print(f"  Genre estimé Femme    : {f_total} ({100*f_total/len(records):.0f}%)")
print(f"  Genre inconnu (F0=0)  : {u_total} ({100*u_total/len(records):.0f}%)")
print(f"  Graphiques → {OUT_DIR}")

# Sauvegarde JSON des stats
import json as js
summary = {
    "total_files": len(records),
    "total_duration_s": round(total_dur, 1),
    "total_duration_min": round(total_dur/60, 1),
    "sources": {
        "dataprete": {
            "n": len(dp),
            "duration_mean_s": stats(dp, "duration")["mean"],
            "duration_total_s": stats(dp, "duration")["total"],
            "f0_mean_hz": stats(dp, "mean_f0")["mean"],
            "words_mean": stats(dp, "n_words")["mean"],
            "gender": {"homme": sum(1 for r in dp if r["gender"]=="homme"),
                       "femme": sum(1 for r in dp if r["gender"]=="femme"),
                       "inconnu": sum(1 for r in dp if r["gender"]=="inconnu")},
        },
        "cerebral": {
            "n": len(cb),
            "duration_mean_s": stats(cb, "duration")["mean"],
            "duration_total_s": stats(cb, "duration")["total"],
            "f0_mean_hz": stats(cb, "mean_f0")["mean"],
            "words_mean": stats(cb, "n_words")["mean"],
            "gender": {"homme": sum(1 for r in cb if r["gender"]=="homme"),
                       "femme": sum(1 for r in cb if r["gender"]=="femme"),
                       "inconnu": sum(1 for r in cb if r["gender"]=="inconnu")},
        },
    },
    "per_file": records,
}
with open(OUT_DIR / "audio_stats.json", "w", encoding="utf-8") as f:
    js.dump(summary, f, ensure_ascii=False, indent=2)
print(f"[SAVE] audio_stats.json")
