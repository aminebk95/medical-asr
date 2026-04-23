"""
Étape B — Évaluation WER/CER sur les enregistrements réels.
Nécessite real_dataset.json (généré par prepare_real_dataset.py)
"""
import json
import re
import torch
import librosa
import evaluate
from pathlib import Path
from transformers import WhisperProcessor, WhisperForConditionalGeneration

MODEL_PATH = r"E:\medical_asr_output\whisper_finetuned_real\final"
DATA_PATH  = Path(r"C:\Users\msi\medical_asr\data\real_dataset.json")
OUTPUT     = Path(r"C:\Users\msi\medical_asr\data\eval_real_results.json")

processor = WhisperProcessor.from_pretrained(MODEL_PATH)
model = WhisperForConditionalGeneration.from_pretrained(MODEL_PATH).to("cuda")
model.eval()
model.generation_config.forced_decoder_ids = processor.tokenizer.get_decoder_prompt_ids(
    language="fr", task="transcribe"
)

with open(DATA_PATH, encoding="utf-8") as f:
    data = json.load(f)

# Filter missing files
data = [d for d in data if Path(d["audio_path"]).exists()]
print(f"[INFO] {len(data)} paires audio/transcription")

def norm(t):
    t = str(t).lower().strip()
    t = re.sub(r'[^\w\s\'\-àâéèêëïîôùûüç]', '', t)
    return re.sub(r'\s+', ' ', t)

preds, refs = [], []
for i, item in enumerate(data):
    audio, _ = librosa.load(item["audio_path"], sr=16000)
    inp = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to("cuda")
    with torch.no_grad():
        ids = model.generate(inp)
    pred = processor.batch_decode(ids, skip_special_tokens=True)[0]
    preds.append(norm(pred))
    refs.append(norm(item["transcription"]))
    if (i + 1) % 50 == 0:
        print(f"  {i+1}/{len(data)} transcrits...")

wer_m = evaluate.load("wer")
cer_m = evaluate.load("cer")
wer = wer_m.compute(predictions=preds, references=refs) * 100
cer = cer_m.compute(predictions=preds, references=refs) * 100

# Per-source breakdown
for src in ["dataprete", "cerebral"]:
    idx = [i for i, d in enumerate(data) if d["source"] == src]
    if idx:
        w = wer_m.compute(predictions=[preds[i] for i in idx], references=[refs[i] for i in idx]) * 100
        c = cer_m.compute(predictions=[preds[i] for i in idx], references=[refs[i] for i in idx]) * 100
        print(f"  [{src}] WER={w:.1f}%  CER={c:.1f}%  ({len(idx)} fichiers)")

print(f"\n{'='*55}")
print(f"  TOTAL ({len(data)} enregistrements réels)")
print(f"{'='*55}")
print(f"  WER : {wer:.2f}%")
print(f"  CER : {cer:.2f}%")
print(f"{'='*55}")

print("\n[EXAM] 10 exemples :")
for i in range(min(10, len(data))):
    name = Path(data[i]["audio_path"]).name
    print(f"\n  [{i+1}] {name} ({data[i]['source']})")
    print(f"  REF:  {refs[i][:110]}")
    print(f"  PRED: {preds[i][:110]}")

results = {
    "n_files": len(data), "wer": round(wer, 2), "cer": round(cer, 2),
    "predictions": [
        {"audio": Path(d["audio_path"]).name, "source": d["source"],
         "ref": r, "pred": p}
        for d, r, p in zip(data, refs, preds)
    ]
}
with open(OUTPUT, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(f"\n[SAVE] → {OUTPUT}")
