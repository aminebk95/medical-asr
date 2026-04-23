"""
Étape 6 — Fine-tuning Whisper Medium (français forcé).

Entrée  : hf_dataset/
Sortie  : whisper_finetuned/final/

Points clés :
- forced_decoder_ids = français + transcribe  → évite le switch anglais
  sur les termes médicaux internationaux (stent, bypass, scanner…)
- LR bas (5e-6) pour préserver les poids pré-entraînés
- batch 4 + grad_accum 8 = batch effectif 32  (T4 16 GB)
- Reprise automatique depuis le dernier checkpoint
- EarlyStoppingCallback(patience=3) sur le WER de validation
"""
import glob as glob_mod
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Union

import io
import librosa
import soundfile as sf
import torch
import evaluate
from datasets import load_from_disk
from transformers.models.whisper.modeling_whisper import shift_tokens_right
from transformers import (
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from config import (
    WORK_DIR,
    MODEL_NAME,
    TRAIN_BATCH_SIZE,
    GRAD_ACCUMULATION,
    LEARNING_RATE,
    WARMUP_STEPS,
    MAX_STEPS,
    EVAL_STEPS,
    SAVE_STEPS,
    LABEL_SMOOTHING,
    EARLY_STOPPING_PATIENCE,
    GENERATION_MAX_LEN,
)

DS_DIR     = WORK_DIR / "hf_dataset"
OUTPUT_DIR = WORK_DIR / "whisper_finetuned"
LOG_DIR    = WORK_DIR / "logs"

wer_metric = evaluate.load("wer")
cer_metric = evaluate.load("cer")


@dataclass
class DataCollatorSpeechSeq2Seq:
    processor: Any

    def __call__(
        self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        input_feat   = [{"input_features": f["input_features"]} for f in features]
        batch        = self.processor.feature_extractor.pad(input_feat, return_tensors="pt")
        label_feat   = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_feat, return_tensors="pt")
        labels       = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        # Retire le token BOS si présent (ajouté par certaines versions du tokenizer)
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels

        # Créer decoder_input_ids explicitement (requis par les nouvelles versions de transformers)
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
        pred_str  = [normalize_eval(s) for s in
                     processor.tokenizer.batch_decode(pred.predictions, skip_special_tokens=True)]
        label_str = [normalize_eval(s) for s in
                     processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)]
        wer = wer_metric.compute(predictions=pred_str, references=label_str)
        cer = cer_metric.compute(predictions=pred_str, references=label_str)
        return {"wer": round(wer, 4), "cer": round(cer, 4)}
    return compute_metrics


def prepare_dataset(batch, processor):
    audio = batch["audio"]
    if isinstance(audio, dict) and audio.get("bytes"):
        array, sr = sf.read(io.BytesIO(audio["bytes"]))
        if array.ndim > 1:
            array = array.mean(axis=1)
        if sr != 16000:
            array = librosa.resample(array, orig_sr=sr, target_sr=16000)
            sr = 16000
    else:
        path = audio["path"] if isinstance(audio, dict) else audio
        if not str(path).startswith(("E:", "D:", "C:", "/")):
            path = str(AUG_DIR / path)
        array, sr = librosa.load(path, sr=16000, mono=True)
    batch["input_features"] = processor.feature_extractor(
        array, sampling_rate=16000, return_tensors="np",
    ).input_features[0]
    batch["labels"] = processor.tokenizer(batch["sentence"]).input_ids
    return batch


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # ── Modèle & processeur ───────────────────────────────────────────────────
    print(f"[...] Chargement {MODEL_NAME}...")
    processor = WhisperProcessor.from_pretrained(
        MODEL_NAME, language="French", task="transcribe"
    )
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)

    # forced_decoder_ids sur generation_config uniquement (pas sur model.config)
    # → évite le conflit avec le forward pass durant l'entraînement
    forced_ids = processor.get_decoder_prompt_ids(language="french", task="transcribe")
    model.config.forced_decoder_ids            = None
    model.config.suppress_tokens               = []
    model.generation_config.forced_decoder_ids = forced_ids

    params_M = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[OK] Modèle : {params_M:.0f}M paramètres")
    print(f"   forced_decoder_ids : {forced_ids}")

    # ── Dataset ───────────────────────────────────────────────────────────────
    print("\n[...] Chargement dataset...")
    from datasets import Audio
    dataset = load_from_disk(str(DS_DIR))
    for split in dataset:
        dataset[split] = dataset[split].cast_column("audio", Audio(decode=False))
    print(dataset)

    def _prep(batch):
        return prepare_dataset(batch, processor)

    print("\n[...] Preprocessing train...")
    dataset["train"] = dataset["train"].map(
        _prep, remove_columns=["audio", "language"], num_proc=2
    )
    print("[...] Preprocessing validation...")
    dataset["validation"] = dataset["validation"].map(
        _prep, remove_columns=["audio", "language"], num_proc=2
    )
    print("[OK] Preprocessing terminé")

    # ── Trainer ───────────────────────────────────────────────────────────────
    training_args = Seq2SeqTrainingArguments(
        output_dir                  = str(OUTPUT_DIR),
        per_device_train_batch_size = TRAIN_BATCH_SIZE,
        per_device_eval_batch_size  = TRAIN_BATCH_SIZE,
        gradient_accumulation_steps = GRAD_ACCUMULATION,
        learning_rate               = LEARNING_RATE,
        warmup_steps                = WARMUP_STEPS,
        max_steps                   = MAX_STEPS,
        gradient_checkpointing      = False,
        fp16                        = torch.cuda.is_available(),
        eval_strategy               = "steps",
        eval_steps                  = EVAL_STEPS,
        save_strategy               = "steps",
        save_steps                  = SAVE_STEPS,
        save_total_limit            = 3,
        load_best_model_at_end      = True,
        metric_for_best_model       = "wer",
        greater_is_better           = False,
        logging_steps               = 50,
        logging_dir                 = str(LOG_DIR),
        report_to                   = ["tensorboard"],
        predict_with_generate       = True,
        generation_max_length       = GENERATION_MAX_LEN,
        dataloader_num_workers      = 2,
        push_to_hub                 = False,
        label_smoothing_factor      = LABEL_SMOOTHING,
    )

    trainer = Seq2SeqTrainer(
        args            = training_args,
        model           = model,
        train_dataset   = dataset["train"],
        eval_dataset    = dataset["validation"],
        data_collator   = DataCollatorSpeechSeq2Seq(processor=processor),
        compute_metrics = make_compute_metrics(processor),
        tokenizer       = processor.feature_extractor,
        callbacks       = [EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE)],
    )

    # Reprise automatique
    checkpoints = sorted(glob_mod.glob(str(OUTPUT_DIR / "checkpoint-*")))
    last_ckpt   = checkpoints[-1] if checkpoints else None
    if last_ckpt:
        print(f"\n[RESUME]  Reprise depuis : {last_ckpt}")

    print(f"\n[START] Fine-tuning")
    print(f"   Batch effectif : {TRAIN_BATCH_SIZE * GRAD_ACCUMULATION}")
    print(f"   LR             : {LEARNING_RATE}")
    print(f"   Max steps      : {MAX_STEPS}")
    print(f"   FP16           : {torch.cuda.is_available()}")

    trainer.train(resume_from_checkpoint=last_ckpt)

    # Sauvegarde finale
    final_dir = OUTPUT_DIR / "final"
    model.save_pretrained(str(final_dir))
    processor.save_pretrained(str(final_dir))
    print(f"\n[OK] Modèle final → {final_dir}")


if __name__ == "__main__":
    main()
