import os
import torch
from datasets import load_dataset, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer
from config.settings import *


def load_model_and_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    model.enable_input_require_grads()
    return model, tokenizer


def apply_lora(model):
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    return get_peft_model(model, lora_config)


def load_data():
    """加载训练数据：优先 lccc_5k.json → train.json"""
    import json as _json
    path = "data/lccc_5k.json" if os.path.exists("data/lccc_5k.json") else "data/train.json"
    print(f"加载: {path}")
    with open(path, encoding="utf-8") as f:
        data = _json.load(f)
    print(f"共 {len(data)} 条对话")
    return Dataset.from_list(data)


def formatting_func(example):
    """ShareGPT → ChatML，返回列表"""
    messages = example["messages"]
    results = []
    if messages and isinstance(messages[0], list):
        for msgs in messages:
            text = ""
            for msg in msgs:
                text += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"
            text += "<|im_start|>assistant\n"
            results.append(text)
        return results
    text = ""
    for msg in messages:
        text += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"
    text += "<|im_start|>assistant\n"
    return [text]


def train():
    print(f"加载模型: {MODEL_NAME}")
    model, tokenizer = load_model_and_tokenizer()

    print("注入 LoRA...")
    model = apply_lora(model)
    model.print_trainable_parameters()

    dataset = load_data()

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        num_train_epochs=EPOCHS,
        logging_steps=10,
        save_strategy="epoch",
        fp16=False,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        formatting_func=formatting_func,
        max_seq_length=MAX_LENGTH,
    )

    print(f"数据集: {len(dataset)} 条, 开始训练...")
    trainer.train()

    print(f"保存 LoRA 权重到 {OUTPUT_DIR}")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("训练完成！")


if __name__ == "__main__":
    train()
