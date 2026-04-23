"""
Étape 8 — Visualisation des résultats du pipeline ASR médical.

Génère un rapport HTML + figures PNG dans : visualizations/

Sections :
  1. Vocabulaire médical   — distribution fréquences, top termes, nuage de mots
  2. Dataset               — répartition tiers, durée audio, modalités
  3. Courbes d'entraînement— WER / CER / loss par step
  4. Évaluation finale     — comparaison fine-tuné vs baseline, termes difficiles
  5. Exemples              — transcriptions côte-à-côte avec mise en évidence des erreurs
"""

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Sans affichage (Kaggle / headless)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from collections import Counter

from config import WORK_DIR

VIZ_DIR = WORK_DIR / "visualizations"
VIZ_DIR.mkdir(parents=True, exist_ok=True)

# ── Style global ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor" : "#0f1117",
    "axes.facecolor"   : "#1a1d27",
    "axes.edgecolor"   : "#3d4060",
    "axes.labelcolor"  : "#c8cce8",
    "axes.titlecolor"  : "#ffffff",
    "xtick.color"      : "#c8cce8",
    "ytick.color"      : "#c8cce8",
    "text.color"       : "#c8cce8",
    "grid.color"       : "#2d3050",
    "grid.linestyle"   : "--",
    "grid.alpha"       : 0.5,
    "font.family"      : "DejaVu Sans",
    "font.size"        : 10,
    "axes.titlesize"   : 13,
    "axes.labelsize"   : 11,
})

PALETTE = {
    "blue"   : "#4c9be8",
    "green"  : "#4ecb8d",
    "orange" : "#f5a623",
    "red"    : "#e85c5c",
    "purple" : "#9b7fe8",
    "cyan"   : "#4ecbcb",
    "yellow" : "#f5d623",
    "pink"   : "#e87fb3",
}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def save_fig(fig, name: str) -> Path:
    path = VIZ_DIR / f"{name}.png"
    fig.savefig(str(path), dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"   [SAVE] {path.name}")
    return path


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def highlight_diff(ref: str, pred: str) -> tuple:
    """Retourne (ref_html, pred_html) avec les différences surlignées."""
    ref_words  = ref.split()
    pred_words = pred.split()
    ref_out, pred_out = [], []
    max_len = max(len(ref_words), len(pred_words))
    for i in range(max_len):
        rw = ref_words[i]  if i < len(ref_words)  else "—"
        pw = pred_words[i] if i < len(pred_words) else "—"
        if rw == pw:
            ref_out.append(rw)
            pred_out.append(pw)
        else:
            ref_out.append(f'<span style="background:#5a2020;border-radius:3px;padding:1px 3px">{rw}</span>')
            pred_out.append(f'<span style="background:#1e4a2e;border-radius:3px;padding:1px 3px">{pw}</span>')
    return " ".join(ref_out), " ".join(pred_out)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Vocabulaire médical
# ─────────────────────────────────────────────────────────────────────────────

def viz_vocabulary(vocab_data: dict) -> list:
    figs = []
    all_terms = vocab_data.get("all_terms_freq", {})
    if not all_terms:
        print("   [WARN]  Vocabulaire vide — section ignorée")
        return figs

    freqs = list(all_terms.values())
    terms = list(all_terms.keys())

    # ── 1a : Distribution des fréquences (log) ───────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Distribution du vocabulaire médical", fontweight="bold", y=1.01)

    bins = np.logspace(0, np.log10(max(freqs) + 1), 50)
    axes[0].hist(freqs, bins=bins, color=PALETTE["blue"], edgecolor="#0f1117", linewidth=0.4)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Fréquence (occurrences)")
    axes[0].set_ylabel("Nombre de termes")
    axes[0].set_title("Distribution (échelle log)")
    axes[0].grid(True)

    rare_n   = len(vocab_data.get("rare_terms", {}))
    mid_n    = len(vocab_data.get("mid_terms", {}))
    common_n = len(vocab_data.get("common_terms", {}))
    labels   = [f"Rares\n(≤2)\n{rare_n:,}", f"Moyens\n(3-10)\n{mid_n:,}", f"Communs\n(>10)\n{common_n:,}"]
    colors   = [PALETTE["red"], PALETTE["orange"], PALETTE["green"]]
    wedges, texts, autotexts = axes[1].pie(
        [rare_n, mid_n, common_n], labels=labels,
        colors=colors, autopct="%1.1f%%",
        textprops={"color": "#c8cce8", "fontsize": 9},
        wedgeprops={"edgecolor": "#0f1117", "linewidth": 1.5},
    )
    for at in autotexts:
        at.set_color("white")
        at.set_fontsize(9)
    axes[1].set_title(f"Répartition par catégorie\n({len(all_terms):,} termes)")

    figs.append(save_fig(fig, "1a_vocab_distribution"))

    # ── 1b : Top-40 termes (horizontal bar) ──────────────────────────────────
    top40_terms = terms[:40]
    top40_freqs = freqs[:40]

    fig, ax = plt.subplots(figsize=(10, 12))
    colors_bar = [
        PALETTE["green"] if f > 10 else PALETTE["orange"] if f >= 3 else PALETTE["red"]
        for f in top40_freqs
    ]
    bars = ax.barh(range(len(top40_terms)), top40_freqs, color=colors_bar, edgecolor="#0f1117", linewidth=0.4)
    ax.set_yticks(range(len(top40_terms)))
    ax.set_yticklabels(top40_terms, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Occurrences")
    ax.set_title("Top-40 termes médicaux les plus fréquents")
    ax.grid(True, axis="x")

    for bar, freq in zip(bars, top40_freqs):
        ax.text(bar.get_width() + max(top40_freqs) * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{freq:,}", va="center", fontsize=7, color="#c8cce8")

    patches = [
        mpatches.Patch(color=PALETTE["green"],  label="Commun (>10)"),
        mpatches.Patch(color=PALETTE["orange"], label="Moyen (3-10)"),
        mpatches.Patch(color=PALETTE["red"],    label="Rare (≤2)"),
    ]
    ax.legend(handles=patches, loc="lower right", framealpha=0.3)
    figs.append(save_fig(fig, "1b_top40_terms"))

    # ── 1c : Nuage de mots (matplotlib simple, sans wordcloud) ───────────────
    try:
        from wordcloud import WordCloud
        wc = WordCloud(
            width=1200, height=600, background_color="#0f1117",
            colormap="Blues", max_words=150, prefer_horizontal=0.85,
        ).generate_from_frequencies({t: f for t, f in zip(terms[:200], freqs[:200])})
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title("Nuage de mots — termes médicaux (Top-200)", pad=15)
        figs.append(save_fig(fig, "1c_wordcloud"))
    except ImportError:
        print("   ℹ️  wordcloud non installé — nuage de mots ignoré (pip install wordcloud)")

    return figs


# ─────────────────────────────────────────────────────────────────────────────
# 2. Dataset
# ─────────────────────────────────────────────────────────────────────────────

def viz_dataset() -> list:
    figs = []

    paths_file = WORK_DIR / "paths.json"
    sel_file   = WORK_DIR / "selection.pkl"
    if not paths_file.exists() or not sel_file.exists():
        print("   [WARN]  Données de sélection absentes — section ignorée")
        return figs

    import pickle
    with open(sel_file, "rb") as f:
        sel = pickle.load(f)
    with open(paths_file) as f:
        paths = json.load(f)

    df = pd.read_csv(paths["csv_file"])

    # ── 2a : Répartition des modalités ───────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Statistiques du corpus", fontweight="bold")

    modalities = df["modalite"].value_counts()
    colors_mod = [PALETTE["blue"], PALETTE["green"], PALETTE["orange"], PALETTE["purple"]][:len(modalities)]
    axes[0].bar(modalities.index, modalities.values, color=colors_mod, edgecolor="#0f1117", linewidth=0.8)
    axes[0].set_title(f"Répartition modalités ({len(df):,} rapports)")
    axes[0].set_ylabel("Nombre de rapports")
    axes[0].grid(True, axis="y")
    for i, (mod, cnt) in enumerate(modalities.items()):
        axes[0].text(i, cnt + len(df) * 0.005, f"{cnt:,}", ha="center", fontsize=9)

    # ── Durées ────────────────────────────────────────────────────────────────
    if "duree_s" in df.columns:
        durees = df["duree_s"].dropna()
        axes[1].hist(durees, bins=60, color=PALETTE["cyan"], edgecolor="#0f1117", linewidth=0.3)
        axes[1].axvline(durees.median(), color=PALETTE["orange"], linestyle="--", linewidth=1.5,
                        label=f"Médiane: {durees.median():.1f}s")
        axes[1].axvline(durees.mean(), color=PALETTE["red"], linestyle="--", linewidth=1.5,
                        label=f"Moyenne: {durees.mean():.1f}s")
        axes[1].set_xlabel("Durée (secondes)")
        axes[1].set_ylabel("Nombre de rapports")
        axes[1].set_title("Distribution des durées audio")
        axes[1].legend(framealpha=0.3)
        axes[1].grid(True)
    else:
        axes[1].text(0.5, 0.5, "Colonne 'duree_s'\nnon disponible",
                     ha="center", va="center", transform=axes[1].transAxes, fontsize=12)
        axes[1].axis("off")

    figs.append(save_fig(fig, "2a_corpus_stats"))

    # ── 2b : Répartition des tiers TTS ───────────────────────────────────────
    t1 = len(sel["tier1_idx"])
    t2 = len(sel["tier2_idx"])
    t3 = len(sel["tier3_texts"])
    tts_t1 = t1 * 8
    tts_t2 = t2 * 2
    tts_t3 = t3 * 8

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Répartition de la génération TTS", fontweight="bold")

    tier_labels  = [f"Tier 1\n(core)\n{t1:,} lignes", f"Tier 2\n(bulk)\n{t2:,} lignes",
                    f"Tier 3\n(rares)\n{t3:,} phrases"]
    tier_colors  = [PALETTE["green"], PALETTE["blue"], PALETTE["purple"]]

    axes[0].pie([t1, t2, t3], labels=tier_labels, colors=tier_colors,
                autopct="%1.1f%%",
                textprops={"color": "#c8cce8", "fontsize": 9},
                wedgeprops={"edgecolor": "#0f1117", "linewidth": 1.5})
    axes[0].set_title("Lignes corpus par tier")

    audio_labels = [f"Tier 1\n{tts_t1:,} WAV", f"Tier 2\n{tts_t2:,} WAV", f"Tier 3\n{tts_t3:,} WAV"]
    axes[1].bar(audio_labels, [tts_t1, tts_t2, tts_t3], color=tier_colors,
                edgecolor="#0f1117", linewidth=0.8)
    axes[1].set_ylabel("Fichiers audio générés")
    axes[1].set_title(f"Fichiers TTS par tier\n(Total: {tts_t1+tts_t2+tts_t3:,})")
    axes[1].grid(True, axis="y")
    for i, v in enumerate([tts_t1, tts_t2, tts_t3]):
        axes[1].text(i, v + max(tts_t1, tts_t2, tts_t3) * 0.01, f"{v:,}",
                     ha="center", fontsize=9)

    figs.append(save_fig(fig, "2b_tts_distribution"))
    return figs


# ─────────────────────────────────────────────────────────────────────────────
# 3. Courbes d'entraînement
# ─────────────────────────────────────────────────────────────────────────────

def viz_training() -> list:
    figs = []

    log_files = list((WORK_DIR / "logs").rglob("events.out.tfevents.*"))
    trainer_state = WORK_DIR / "whisper_finetuned" / "trainer_state.json"
    # Cherche dans les checkpoints aussi
    if not trainer_state.exists():
        ckpts = sorted((WORK_DIR / "whisper_finetuned").glob("checkpoint-*"))
        for ck in reversed(ckpts):
            ts = ck / "trainer_state.json"
            if ts.exists():
                trainer_state = ts
                break

    if not trainer_state.exists():
        print("   [WARN]  trainer_state.json introuvable — section ignorée")
        return figs

    with open(trainer_state) as f:
        state = json.load(f)

    log_history = state.get("log_history", [])
    if not log_history:
        print("   [WARN]  log_history vide")
        return figs

    df_log = pd.DataFrame(log_history)

    # Sépare train / eval
    df_train = df_log[df_log.get("loss", pd.Series()).notna() if "loss" in df_log.columns
                      else df_log.index.isin([])].copy() if "loss" in df_log.columns else pd.DataFrame()
    df_eval  = df_log[df_log.get("eval_wer", pd.Series()).notna() if "eval_wer" in df_log.columns
                      else df_log.index.isin([])].copy() if "eval_wer" in df_log.columns else pd.DataFrame()

    # ── 3a : Loss entraînement ────────────────────────────────────────────────
    if "loss" in df_log.columns and "step" in df_log.columns:
        df_tr = df_log.dropna(subset=["loss"])
        if not df_tr.empty:
            fig, ax = plt.subplots(figsize=(12, 4))
            ax.plot(df_tr["step"], df_tr["loss"], color=PALETTE["blue"], linewidth=1.2, alpha=0.7)
            # Moyenne mobile
            window = max(5, len(df_tr) // 20)
            ax.plot(df_tr["step"], df_tr["loss"].rolling(window, min_periods=1).mean(),
                    color=PALETTE["orange"], linewidth=2, label=f"Moyenne mobile (n={window})")
            ax.set_xlabel("Step")
            ax.set_ylabel("Loss")
            ax.set_title("Courbe de perte (entraînement)")
            ax.legend(framealpha=0.3)
            ax.grid(True)
            figs.append(save_fig(fig, "3a_train_loss"))

    # ── 3b : WER + CER validation ─────────────────────────────────────────────
    has_wer = "eval_wer" in df_log.columns
    has_cer = "eval_cer" in df_log.columns

    if has_wer or has_cer:
        df_ev = df_log.dropna(subset=["eval_wer"] if has_wer else ["eval_cer"])
        if not df_ev.empty:
            n_plots = int(has_wer) + int(has_cer)
            fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots + 2, 5))
            if n_plots == 1:
                axes = [axes]

            plot_i = 0
            if has_wer and "step" in df_ev.columns:
                ev = df_ev.dropna(subset=["eval_wer"])
                axes[plot_i].plot(ev["step"], ev["eval_wer"] * 100,
                                  color=PALETTE["green"], linewidth=2, marker="o", markersize=5)
                best_wer  = ev["eval_wer"].min() * 100
                best_step = ev.loc[ev["eval_wer"].idxmin(), "step"]
                axes[plot_i].axhline(best_wer, color=PALETTE["orange"], linestyle="--", linewidth=1,
                                     label=f"Meilleur WER: {best_wer:.2f}% (step {best_step})")
                axes[plot_i].set_xlabel("Step")
                axes[plot_i].set_ylabel("WER (%)")
                axes[plot_i].set_title("Word Error Rate (validation)")
                axes[plot_i].legend(framealpha=0.3)
                axes[plot_i].grid(True)
                plot_i += 1

            if has_cer and "step" in df_ev.columns:
                ev = df_ev.dropna(subset=["eval_cer"])
                axes[plot_i].plot(ev["step"], ev["eval_cer"] * 100,
                                  color=PALETTE["purple"], linewidth=2, marker="s", markersize=5)
                best_cer  = ev["eval_cer"].min() * 100
                best_step = ev.loc[ev["eval_cer"].idxmin(), "step"]
                axes[plot_i].axhline(best_cer, color=PALETTE["orange"], linestyle="--", linewidth=1,
                                     label=f"Meilleur CER: {best_cer:.2f}% (step {best_step})")
                axes[plot_i].set_xlabel("Step")
                axes[plot_i].set_ylabel("CER (%)")
                axes[plot_i].set_title("Character Error Rate (validation)")
                axes[plot_i].legend(framealpha=0.3)
                axes[plot_i].grid(True)

            fig.suptitle("Métriques de validation pendant l'entraînement", fontweight="bold")
            figs.append(save_fig(fig, "3b_val_metrics"))

    return figs


# ─────────────────────────────────────────────────────────────────────────────
# 4. Évaluation finale
# ─────────────────────────────────────────────────────────────────────────────

def viz_evaluation(eval_data: dict) -> list:
    figs = []
    if not eval_data:
        print("   [WARN]  evaluation_results.json vide — section ignorée")
        return figs

    # ── 4a : Comparaison WER / CER ────────────────────────────────────────────
    wer_ft   = eval_data.get("wer_finetuned")
    wer_base = eval_data.get("wer_baseline")
    cer_ft   = eval_data.get("cer_finetuned")
    cer_base = eval_data.get("cer_baseline")

    if wer_ft is not None and wer_base is not None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle("Comparaison Fine-tuné vs Baseline Whisper Medium", fontweight="bold")

        def metric_bar(ax, ft_val, base_val, title, unit="%"):
            categories = ["Whisper Medium\n(baseline)", "Whisper Medium\n(fine-tuné)"]
            values     = [base_val * 100, ft_val * 100]
            colors_bar = [PALETTE["red"], PALETTE["green"]]
            bars = ax.bar(categories, values, color=colors_bar, edgecolor="#0f1117",
                          linewidth=0.8, width=0.5)
            ax.set_ylabel(f"{title} ({unit})")
            ax.set_title(title)
            ax.grid(True, axis="y")
            ax.set_ylim(0, max(values) * 1.2)
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(values) * 0.02,
                        f"{val:.2f}{unit}", ha="center", fontsize=11, fontweight="bold")
            improv = (base_val - ft_val) / base_val * 100 if base_val > 0 else 0
            ax.text(0.5, 0.95, f"Amélioration : {improv:+.1f}%",
                    transform=ax.transAxes, ha="center", va="top",
                    fontsize=10, color=PALETTE["green"] if improv > 0 else PALETTE["red"],
                    bbox=dict(boxstyle="round", facecolor="#1a1d27", alpha=0.8))

        metric_bar(axes[0], wer_ft, wer_base, "WER (Word Error Rate)")
        if cer_ft is not None and cer_base is not None:
            metric_bar(axes[1], cer_ft, cer_base, "CER (Character Error Rate)")

        figs.append(save_fig(fig, "4a_wer_cer_comparison"))

    # ── 4b : Précision par terme médical ─────────────────────────────────────
    term_acc = eval_data.get("term_accuracy", {})
    if term_acc:
        terms  = list(term_acc.keys())[:40]
        accs   = [term_acc[t]["accuracy"] * 100 for t in terms]
        occ    = [term_acc[t]["occurrences"] for t in terms]
        sorted_idx = sorted(range(len(accs)), key=lambda i: accs[i])
        terms  = [terms[i]  for i in sorted_idx]
        accs   = [accs[i]   for i in sorted_idx]
        occ    = [occ[i]    for i in sorted_idx]

        fig, ax = plt.subplots(figsize=(11, 12))
        bar_colors = [
            PALETTE["green"] if a >= 80
            else PALETTE["orange"] if a >= 50
            else PALETTE["red"]
            for a in accs
        ]
        bars = ax.barh(range(len(terms)), accs, color=bar_colors, edgecolor="#0f1117", linewidth=0.4)
        ax.set_yticks(range(len(terms)))
        ax.set_yticklabels(terms, fontsize=8)
        ax.set_xlabel("Précision (%)")
        ax.set_title(f"Précision par terme médical (Top-{len(terms)} testés)")
        ax.axvline(80, color=PALETTE["green"], linestyle="--", linewidth=1, alpha=0.6, label="80%")
        ax.axvline(50, color=PALETTE["orange"], linestyle="--", linewidth=1, alpha=0.6, label="50%")
        ax.set_xlim(0, 110)
        ax.grid(True, axis="x")
        ax.legend(framealpha=0.3, loc="lower right")

        for i, (bar, acc, n) in enumerate(zip(bars, accs, occ)):
            ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                    f"{acc:.0f}%  (n={n})", va="center", fontsize=7.5, color="#c8cce8")

        patches = [
            mpatches.Patch(color=PALETTE["green"],  label="Bon (≥80%)"),
            mpatches.Patch(color=PALETTE["orange"], label="Moyen (50-79%)"),
            mpatches.Patch(color=PALETTE["red"],    label="Difficile (<50%)"),
        ]
        ax.legend(handles=patches, loc="lower right", framealpha=0.3)
        figs.append(save_fig(fig, "4b_term_accuracy"))

    return figs


# ─────────────────────────────────────────────────────────────────────────────
# 5. Rapport HTML
# ─────────────────────────────────────────────────────────────────────────────

def generate_html_report(
    vocab_data: dict,
    eval_data: dict,
    fig_paths: list[Path],
) -> Path:
    pngs = {p.stem: p.name for p in fig_paths}

    def img_tag(key: str, caption: str = "") -> str:
        if key not in pngs:
            return f'<p style="color:#888">Figure {key} non disponible</p>'
        return (
            f'<figure style="margin:0 0 20px 0">'
            f'<img src="{pngs[key]}" style="width:100%;border-radius:8px">'
            f'<figcaption style="text-align:center;color:#888;font-size:0.85em;margin-top:6px">{caption}</figcaption>'
            f'</figure>'
        )

    # Métriques résumées
    wer_ft   = eval_data.get("wer_finetuned",  "—")
    wer_base = eval_data.get("wer_baseline",   "—")
    cer_ft   = eval_data.get("cer_finetuned",  "—")
    improv   = eval_data.get("wer_improvement_pct", "—")
    n_test   = eval_data.get("n_test", "—")

    wer_ft_s   = f"{wer_ft*100:.2f}%"   if isinstance(wer_ft, float)   else str(wer_ft)
    wer_base_s = f"{wer_base*100:.2f}%" if isinstance(wer_base, float) else str(wer_base)
    cer_ft_s   = f"{cer_ft*100:.2f}%"   if isinstance(cer_ft, float)   else str(cer_ft)
    improv_s   = f"{improv:+.1f}%"      if isinstance(improv, float)   else str(improv)

    # Exemples de transcriptions (15 premiers)
    preds      = eval_data.get("all_predictions", [])[:15]
    examples_html = ""
    for i, p in enumerate(preds, 1):
        ref  = p.get("reference", "")
        ft   = p.get("pred_finetuned", "")
        base = p.get("pred_baseline",  "")
        ref_h, ft_h = highlight_diff(ref, ft)
        row_bg = "#1e2133" if i % 2 == 0 else "#171a2b"
        examples_html += f"""
        <div style="background:{row_bg};border-radius:6px;padding:12px;margin-bottom:10px;font-size:0.88em">
          <div style="color:#888;margin-bottom:4px">#{i}</div>
          <div><span style="color:#4c9be8;font-weight:bold">REF  </span> {ref_h or '<em style="color:#666">pas de référence</em>'}</div>
          <div style="margin-top:4px"><span style="color:#4ecb8d;font-weight:bold">FT   </span> {ft_h or '<em style="color:#666">silence</em>'}</div>
          <div style="margin-top:4px"><span style="color:#f5a623;font-weight:bold">BASE </span> {base[:200] or '<em style="color:#666">silence</em>'}</div>
        </div>"""

    html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Rapport ASR Médical Tunisien</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body  {{ background: #0f1117; color: #c8cce8; font-family: 'Segoe UI', sans-serif; line-height: 1.6; }}
    .wrap {{ max-width: 1100px; margin: 0 auto; padding: 30px 20px; }}
    h1    {{ font-size: 1.8em; color: #fff; margin-bottom: 6px; }}
    h2    {{ font-size: 1.2em; color: #4c9be8; border-left: 4px solid #4c9be8;
             padding-left: 10px; margin: 30px 0 16px; }}
    h3    {{ font-size: 1em; color: #c8cce8; margin: 20px 0 10px; }}
    .sub  {{ color: #888; margin-bottom: 24px; font-size: 0.9em; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
                 gap: 14px; margin: 20px 0 30px; }}
    .kpi  {{ background: #1a1d27; border: 1px solid #3d4060; border-radius: 10px;
             padding: 18px; text-align: center; }}
    .kpi .val {{ font-size: 2em; font-weight: bold; color: #fff; }}
    .kpi .lbl {{ font-size: 0.8em; color: #888; margin-top: 4px; }}
    .kpi.good  .val {{ color: #4ecb8d; }}
    .kpi.warn  .val {{ color: #f5a623; }}
    .kpi.bad   .val {{ color: #e85c5c; }}
    .two-col  {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
    @media (max-width: 700px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
<div class="wrap">
  <h1>[MED] Rapport ASR Médical Tunisien</h1>
  <p class="sub">Fine-tuning <strong>Whisper Medium</strong> · Français médical · Test sur enregistrements réels</p>

  <!-- KPI -->
  <div class="kpi-grid">
    <div class="kpi {'good' if isinstance(wer_ft, float) and wer_ft < 0.15 else 'warn'}">
      <div class="val">{wer_ft_s}</div>
      <div class="lbl">WER fine-tuné</div>
    </div>
    <div class="kpi bad">
      <div class="val">{wer_base_s}</div>
      <div class="lbl">WER baseline</div>
    </div>
    <div class="kpi good">
      <div class="val">{cer_ft_s}</div>
      <div class="lbl">CER fine-tuné</div>
    </div>
    <div class="kpi {'good' if isinstance(improv, float) and improv > 0 else 'bad'}">
      <div class="val">{improv_s}</div>
      <div class="lbl">Amélioration WER</div>
    </div>
    <div class="kpi">
      <div class="val">{n_test}</div>
      <div class="lbl">Audios réels testés</div>
    </div>
    <div class="kpi">
      <div class="val">{len(vocab_data.get('all_terms_freq', {})):,}</div>
      <div class="lbl">Termes médicaux</div>
    </div>
  </div>

  <!-- 1. Vocabulaire -->
  <h2>1. Vocabulaire médical</h2>
  <div class="two-col">
    {img_tag("1a_vocab_distribution", "Distribution des fréquences et répartition par catégorie")}
    {img_tag("1b_top40_terms", "Top-40 termes médicaux les plus fréquents")}
  </div>
  {img_tag("1c_wordcloud", "Nuage de mots — Top-200 termes (taille proportionnelle à la fréquence)")}

  <!-- 2. Dataset -->
  <h2>2. Dataset</h2>
  {img_tag("2a_corpus_stats", "Statistiques du corpus : modalités et durées")}
  {img_tag("2b_tts_distribution", "Répartition des fichiers TTS générés par tier")}

  <!-- 3. Entraînement -->
  <h2>3. Courbes d'entraînement</h2>
  {img_tag("3a_train_loss", "Perte d'entraînement avec moyenne mobile")}
  {img_tag("3b_val_metrics", "WER et CER sur l'ensemble de validation")}

  <!-- 4. Évaluation -->
  <h2>4. Évaluation finale (audios réels)</h2>
  {img_tag("4a_wer_cer_comparison", "Comparaison fine-tuné vs baseline Whisper Medium")}
  {img_tag("4b_term_accuracy", "Précision par terme médical sur le test set réel")}

  <!-- 5. Exemples -->
  <h2>5. Exemples de transcriptions</h2>
  <p style="color:#888;margin-bottom:12px;font-size:0.85em">
    <span style="background:#5a2020;padding:2px 5px;border-radius:3px">Rouge</span> = erreur dans la référence ·
    <span style="background:#1e4a2e;padding:2px 5px;border-radius:3px">Vert</span> = substitution du modèle
  </p>
  {examples_html or '<p style="color:#888">Aucun exemple disponible.</p>'}

  <p style="text-align:center;color:#555;font-size:0.8em;margin-top:40px">
    Généré par step8_visualize.py · Pipeline ASR Médical Tunisien
  </p>
</div>
</body>
</html>"""

    report_path = VIZ_DIR / "report.html"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"   [SAVE] {report_path.name}")
    return report_path


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print(f"[STAT] Génération des visualisations → {VIZ_DIR}\n")

    vocab_data = load_json(WORK_DIR / "medical_vocabulary.json")
    eval_data  = load_json(WORK_DIR / "evaluation_results.json")

    all_figs: list[Path] = []

    print("1. Vocabulaire médical...")
    all_figs += viz_vocabulary(vocab_data)

    print("\n2. Dataset...")
    all_figs += viz_dataset()

    print("\n3. Courbes d'entraînement...")
    all_figs += viz_training()

    print("\n4. Évaluation finale...")
    all_figs += viz_evaluation(eval_data)

    print("\n5. Rapport HTML...")
    report = generate_html_report(vocab_data, eval_data, all_figs)

    print(f"\n[OK] {len(all_figs)} figures générées")
    print(f"   Rapport HTML → {report}")
    print(f"\n   Ouvrez dans un navigateur pour consulter le rapport complet.")


if __name__ == "__main__":
    main()
