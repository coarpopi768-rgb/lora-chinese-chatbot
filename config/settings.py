from dotenv import load_dotenv
import os
load_dotenv()

MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct")
LORA_R = int(os.getenv("LORA_R", "8"))
LORA_ALPHA = int(os.getenv("LORA_ALPHA", "16"))
LORA_DROPOUT = float(os.getenv("LORA_DROPOUT", "0.05"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "2"))
GRAD_ACCUM = int(os.getenv("GRAD_ACCUM", "4"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "2e-4"))
EPOCHS = int(os.getenv("EPOCHS", "3"))
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "512"))
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./outputs")
