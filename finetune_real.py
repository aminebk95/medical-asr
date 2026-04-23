"""
Fine-tuning phase 2 — LoRA sur enregistrements réels.

LoRA = entraîne seulement ~2% des paramètres :
  - 10× plus rapide que full fine-tuning
  - Moins d'overfitting sur petit dataset
  - Meilleure généralisation

Reprend depuis checkpoint-7000 (WER=3.81% sur TTS)
Sortie : whisper_finetuned_real/final/  (modèle complet fusionné)
"""
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Union

import librosa
import torch
import evaluate
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from tqdm.auto import tqdm
from transformers.models.whisper.modeling_whisper import shift_tokens_right
from transformers import (
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

# ── Chemins ───────────────────────────────────────────────────────────────────
BASE_MODEL    = r"E:\medical_asr_output\whisper_finetuned\checkpoint-7000"
PROCESSOR_DIR = r"E:\medical_asr_output\whisper_finetuned\final"
DATA_DIR      = Path(r"C:\Users\msi\medical_asr\data")
OUTPUT_DIR    = Path(r"E:\medical_asr_output\whisper_finetuned_real")
LOG_DIR       = Path(r"E:\medical_asr_output\logs_real")
CACHE_DIR     = Path(r"E:\medical_asr_output\real_dataset_cache")

TRAIN_JSON    = DATA_DIR / "real_dataset_train.json"
VAL_JSON      = DATA_DIR / "real_dataset_val.json"

# ── Hyperparamètres ───────────────────────────────────────────────────────────
LEARNING_RATE  = 1e-4
WARMUP_STEPS   = 25
MAX_STEPS      = 300
EVAL_STEPS     = 100
SAVE_STEPS     = 100
TRAIN_BATCH    = 4        # réduit pour éviter OOM
GRAD_ACCUM     = 8        # batch effectif = 32
GENERATION_MAX = 225
PATIENCE       = 3

# ── LoRA config ───────────────────────────────────────────────────────────────
LORA_R        = 16        # réduit pour moins de mémoire
LORA_ALPHA    = 32
LORA_DROPOUT  = 0.05
LORA_TARGETS  = ["q_proj", "v_proj"]   # seulement attention → moins de mémoire

for d in [OUTPUT_DIR, LOG_DIR, CACHE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

wer_metric = evaluate.load("wer")
cer_metric = evaluate.load("cer")


# ── Collator ──────────────────────────────────────────────────────────────────
@dataclass
class DataCollatorSpeechSeq2Seq:
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_feat   = [{"input_features": f["input_features"]} for f in features]
        batch        = self.processor.feature_extractor.pad(input_feat, return_tensors="pt")
        label_feat   = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_feat, return_tensors="pt")
        labels       = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        dec_start = self.processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
        safe_labels = labels.masked_fill(labels == -100, self.processor.tokenizer.pad_token_id)
        batch["decoder_input_ids"] = shift_tokens_right(
            safe_labels, self.processor.tokenizer.pad_token_id, dec_start
        )
        return batch


def normalize_eval(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).lower().strip())


def make_compute_metrics(processor):
    def compute_metrics(pred):
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_str  = [normalize_eval(s) for s in processor.tokenizer.batch_decode(pred.predictions, skip_special_tokens=True)]
        label_str = [normalize_eval(s) for s in processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)]
        wer = wer_metric.compute(predictions=pred_str, references=label_str)
        cer = cer_metric.compute(predictions=pred_str, references=label_str)
        return {"wer": round(wer, 4), "cer": round(cer, 4)}
    return compute_metrics


def load_and_process(json_path: Path, processor, desc: str) -> Dataset:
    cache_path = CACHE_DIR / desc
    if cache_path.exists():
        print(f"  [{desc}] chargement depuis cache Arrow...")
        return Dataset.load_from_disk(str(cache_path))

    with open(json_path, encoding="utf-8") as f:
        items = json.load(f)

    records = {"input_features": [], "labels": []}
    skipped = 0
    for item in tqdm(items, desc=desc):
        if not Path(item["audio_path"]).exists():
            skipped += 1
            continue
        try:
            audio, _ = librosa.load(item["audio_path"], sr=16000, mono=True)
            feats = processor.feature_extractor(audio, sampling_rate=16000, return_tensors="np").input_features[0]
            ids   = processor.tokenizer(item["transcription"]).input_ids
            records["input_features"].append(feats)
            records["labels"].append(ids)
        except Exception:
            skipped += 1

    print(f"  [{desc}] {len(records['input_features'])} exemples ({skipped} ignorés)")
    ds = Dataset.from_dict(records)
    ds.save_to_disk(str(cache_path))
    return ds


def main():
    print(f"[...] Chargement modèle depuis {BASE_MODEL}...")
    processor = WhisperProcessor.from_pretrained(PROCESSOR_DIR, language="French", task="transcribe")
    model     = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL)

    forced_ids = processor.get_decoder_prompt_ids(language="french", task="transcribe")
    model.config.forced_decoder_ids            = None
    model.config.suppress_tokens               = []
    model.generation_config.forced_decoder_ids = forced_ids

    # ── LoRA ──────────────────────────────────────────────────────────────────
    lora_config = LoraConfig(
        r              = LORA_R,
        lora_alpha     = LORA_ALPHA,
        target_modules = LORA_TARGETS,
        lora_dropout   = LORA_DROPOUT,
        bias           = "none",
    )
    model = get_peft_model(model, lora_config)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"[OK] LoRA appliqué : {trainable/1e6:.1f}M / {total/1e6:.0f}M paramètres entraînables ({100*trainable/total:.1f}%)")

    # ── Données ───────────────────────────────────────────────────────────────
    print("\n[...] Chargement données réelles...")
    train_ds = load_and_process(TRAIN_JSON, processor, "train")
    val_ds   = load_and_process(VAL_JSON,   processor, "val")

    training_args = Seq2SeqTrainingArguments(
        output_dir                  = str(OUTPUT_DIR),
        per_device_train_batch_size = TRAIN_BATCH,
        per_device_eval_batch_size  = TRAIN_BATCH,
        gradient_accumulation_steps = GRAD_ACCUM,
        learning_rate               = LEARNING_RATE,
        warmup_steps                = WARMUP_STEPS,
        max_steps                   = MAX_STEPS,
        gradient_checkpointing      = False,
        fp16                        = torch.cuda.is_available(),
        eval_strategy               = "steps",
        eval_steps                  = EVAL_STEPS,
        save_strategy               = "steps",
        save_steps                  = SAVE_STEPS,
        save_total_limit            = 2,
        load_best_model_at_end      = True,
        metric_for_best_model       = "wer",
        greater_is_better           = False,
        logging_steps               = 10,
        logging_dir                 = str(LOG_DIR),
        report_to                   = ["tensorboard"],
        predict_with_generate       = True,
        generation_max_length       = GENERATION_MAX,
        dataloader_num_workers      = 0,
        push_to_hub                 = False,
        remove_unused_columns       = False,
    )

    trainer = Seq2SeqTrainer(
        args            = training_args,
        model           = model,
        train_dataset   = train_ds,
        eval_dataset    = val_ds,
        data_collator   = DataCollatorSpeechSeq2Seq(processor=processor),
        compute_metrics = make_compute_metrics(processor),
        tokenizer       = processor.feature_extractor,
        callbacks       = [EarlyStoppingCallback(early_stopping_patience=PATIENCE)],
    )

    print(f"\n[START] Fine-tuning LoRA")
    print(f"   Base model     : {BASE_MODEL}")
    print(f"   Train samples  : {len(train_ds)}")
    print(f"   Val samples    : {len(val_ds)}")
    print(f"   Batch effectif : {TRAIN_BATCH * GRAD_ACCUM}")
    print(f"   LR             : {LEARNING_RATE}")
    print(f"   Max steps      : {MAX_STEPS}")

    trainer.train()

    # ── Fusion LoRA + sauvegarde modèle complet ───────────────────────────────
    print("\n[...] Fusion des poids LoRA dans le modèle de base...")
    merged = model.merge_and_unload()
    final_dir = OUTPUT_DIR / "final"
    merged.save_pretrained(str(final_dir))
    processor.save_pretrained(str(final_dir))
    print(f"[OK] Modèle final fusionné → {final_dir}")


if __name__ == "__main__":
    main()
