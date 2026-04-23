"""
Étape 7 — Évaluation WER/CER + analyse par terme médical.

Entrée  : hf_dataset/test_tts  (1 018 TTS hold-out)
          hf_dataset/test_real (181 vrais enregistrements)
          whisper_finetuned/final/
Sortie  : evaluation_results.json
"""
import io
import json
import re
from pathlib import Path

import librosa
import soundfile as sf
import torch
from datasets import Audio, load_from_disk
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from tqdm.auto import tqdm
import evaluate

from config import WORK_DIR, MODEL_NAME, GENERATION_MAX_LEN

DS_DIR    = WORK_DIR / "hf_dataset"
MODEL_DIR = WORK_DIR / "whisper_finetuned" / "final"
RESULTS   = WORK_DIR / "evaluation_results.json"
AUG_DIR   = WORK_DIR / "augmented_audio"

wer_metric = evaluate.load("wer")
cer_metric = evaluate.load("cer")


def normalize_eval(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).lower().strip())


def load_audio(audio: dict) -> list:
    """Load audio array from datasets Audio(decode=False) dict."""
    if audio.get("bytes"):
        arr, sr = sf.read(io.BytesIO(audio["bytes"]))
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if sr != 16000:
            arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
    else:
        path = audio["path"]
        if not str(path).startswith(("E:", "D:", "C:", "/")):
            path = str(AUG_DIR / path)
        arr, _ = librosa.load(path, sr=16000, mono=True)
    return arr


def load_model(model_path_or_name: str, processor, device: str):
    m = WhisperForConditionalGeneration.from_pretrained(model_path_or_name).to(device)
    forced_ids = processor.get_decoder_prompt_ids(language="french", task="transcribe")
    m.config.forced_decoder_ids            = forced_ids
    m.generation_config.forced_decoder_ids = forced_ids
    m.config.suppress_tokens               = []
    m.eval()
    return m


def transcribe_batch(model, processor, audio_arrays: list, device: str) -> list:
    inputs = processor(
        audio_arrays,
        sampling_rate=16000,
        return_tensors="pt",
        padding=True,
    ).input_features.to(device)
    with torch.no_grad():
        ids = model.generate(
            inputs,
            forced_decoder_ids=model.config.forced_decoder_ids,
            max_new_tokens=GENERATION_MAX_LEN,
        )
    return processor.batch_decode(ids, skip_special_tokens=True)


def compute_term_accuracy(refs: list, preds: list, terms: list) -> dict:
    accuracy = {}
    for term in terms:
        total = sum(1 for r in refs if term in r)
        if total == 0:
            continue
        correct = sum(1 for r, p in zip(refs, preds) if term in r and term in p)
        accuracy[term] = {"accuracy": round(correct / total, 3), "occurrences": total}
    return accuracy


def evaluate_split(split_ds, model_ft, model_base, processor, device, split_name):
    """Run transcription + metrics on one split."""
    print(f"\n{'='*58}")
    print(f"  Évaluation : {split_name}  ({len(split_ds)} exemples)")
    print(f"{'='*58}")

    BATCH     = 8
    pred_ft   = []
    pred_base = []
    references = []

    for bs in tqdm(range(0, len(split_ds), BATCH), desc=split_name):
        batch      = split_ds.select(range(bs, min(bs + BATCH, len(split_ds))))
        audio_arrs = [load_audio(ex["audio"]) for ex in batch]
        refs       = [normalize_eval(ex["sentence"]) for ex in batch]

        pft   = [normalize_eval(s) for s in transcribe_batch(model_ft,   processor, audio_arrs, device)]
        pbase = [normalize_eval(s) for s in transcribe_batch(model_base, processor, audio_arrs, device)]

        pred_ft.extend(pft)
        pred_base.extend(pbase)
        references.extend(refs)

    valid = [(pf, pb, r) for pf, pb, r in zip(pred_ft, pred_base, references) if r.strip()]
    result = {"split": split_name, "n_total": len(split_ds), "n_with_reference": len(valid)}

    if valid:
        v_pf  = [x[0] for x in valid]
        v_pb  = [x[1] for x in valid]
        v_ref = [x[2] for x in valid]

        wer_ft   = wer_metric.compute(predictions=v_pf,  references=v_ref)
        wer_base = wer_metric.compute(predictions=v_pb,  references=v_ref)
        cer_ft   = cer_metric.compute(predictions=v_pf,  references=v_ref)
        cer_base = cer_metric.compute(predictions=v_pb,  references=v_ref)
        improv   = (wer_base - wer_ft) / wer_base * 100 if wer_base > 0 else 0.0

        print(f"\n{'Métrique':<20} {'Fine-tuné':>18} {'Baseline':>15}")
        print(f"{'-'*58}")
        print(f"{'WER':<20} {wer_ft*100:>17.2f}% {wer_base*100:>14.2f}%")
        print(f"{'CER':<20} {cer_ft*100:>17.2f}% {cer_base*100:>14.2f}%")
        print(f"Amélioration WER : {improv:+.1f}%")

        result.update({
            "wer_finetuned"      : round(wer_ft, 4),
            "wer_baseline"       : round(wer_base, 4),
            "cer_finetuned"      : round(cer_ft, 4),
            "cer_baseline"       : round(cer_base, 4),
            "wer_improvement_pct": round(improv, 2),
        })
    else:
        print("[WARN] Aucune référence disponible — WER/CER non calculables.")
        v_pf  = pred_ft
        v_ref = references
        v_pb  = pred_base

    # Exemples
    print(f"\n[EXAM] Exemples :")
    for i, (ref, pf, pb) in enumerate(zip(references[:5], pred_ft[:5], pred_base[:5])):
        print(f"\n  [{i+1}] REF  : {ref[:100] or '(pas de référence)'}")
        print(f"       FT   : {pf[:100]}")
        print(f"       BASE : {pb[:100]}")

    result["all_predictions"] = [
        {"reference": r, "pred_finetuned": pf, "pred_baseline": pb}
        for r, pf, pb in zip(references, pred_ft, pred_base)
    ]
    return result, v_ref, v_pf


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[CFG] Device : {device}")

    # ── Chargement modèles ────────────────────────────────────────────────────
    print(f"\n[...] Chargement fine-tuné depuis {MODEL_DIR}...")
    processor  = WhisperProcessor.from_pretrained(str(MODEL_DIR))
    model_ft   = load_model(str(MODEL_DIR), processor, device)
    print("[OK] Fine-tuné chargé")

    print(f"\n[...] Chargement baseline {MODEL_NAME}...")
    model_base = load_model(MODEL_NAME, processor, device)
    print("[OK] Baseline chargé")

    # ── Dataset ───────────────────────────────────────────────────────────────
    dataset = load_from_disk(str(DS_DIR))
    for split in dataset:
        dataset[split] = dataset[split].cast_column("audio", Audio(decode=False))

    # ── Évaluation sur les deux splits ───────────────────────────────────────
    res_tts,  ref_tts,  pf_tts  = evaluate_split(
        dataset["test_tts"],  model_ft, model_base, processor, device, "test_tts"
    )
    res_real, ref_real, pf_real = evaluate_split(
        dataset["test_real"], model_ft, model_base, processor, device, "test_real"
    )

    # ── Analyse termes médicaux (sur test_tts où on a les références) ─────────
    vocab_path = WORK_DIR / "medical_vocabulary.json"
    if vocab_path.exists():
        with open(vocab_path, encoding="utf-8") as f:
            vocab = json.load(f)
        top_terms = list(vocab["all_terms_freq"].keys())[:100]
        term_acc  = compute_term_accuracy(ref_tts, pf_tts, top_terms)

        if term_acc:
            worst = sorted(term_acc.items(), key=lambda x: x[1]["accuracy"])[:15]
            print(f"\n[BAD] 15 termes les plus difficiles (test_tts) :")
            print(f"{'Terme':<32} {'Précision':>10} {'N':>6}")
            print("-" * 52)
            for term, s in worst:
                print(f"{term:<32} {s['accuracy']*100:>9.1f}% {s['occurrences']:>6}")
        res_tts["term_accuracy"] = term_acc

    # ── Sauvegarde ────────────────────────────────────────────────────────────
    final = {"test_tts": res_tts, "test_real": res_real}
    with open(RESULTS, "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)

    print(f"\n[SAVE] Résultats → {RESULTS}")
    print(f"\n[DONE] Évaluation terminée.")


if __name__ == "__main__":
    main()
