"""
Upload du modèle fine-tuné vers Hugging Face Hub.
"""
import os
os.environ["TMPDIR"]   = "D:\\tmp"
os.environ["TEMP"]     = "D:\\tmp"
os.environ["TMP"]      = "D:\\tmp"
os.makedirs("D:\\tmp", exist_ok=True)

from huggingface_hub import HfApi, create_repo

MODEL_PATH = r"E:\medical_asr_output\whisper_finetuned_real\final"
HF_TOKEN   = os.environ.get("HF_TOKEN", "")  # set via: export HF_TOKEN=hf_...
REPO_ID    = "amnbk/whisper-medium-medical-fr-v2"

api = HfApi(token=HF_TOKEN)

# Crée le dépôt s'il n'existe pas
create_repo(REPO_ID, token=HF_TOKEN, repo_type="model", exist_ok=True)
print(f"[OK] Dépôt prêt : {REPO_ID}")

# Upload avec 1 thread — plus stable sur connexion instable
print(f"\n[...] Upload depuis {MODEL_PATH}...")
api.upload_folder(
    folder_path = MODEL_PATH,
    repo_id     = REPO_ID,
    repo_type   = "model",
)

print(f"\n[DONE] Modèle disponible sur : https://huggingface.co/{REPO_ID}")
