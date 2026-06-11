import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from config.settings import *


def load_chat_model():
    """加载基座模型 + LoRA 权重"""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )

    try:
        model = PeftModel.from_pretrained(model, OUTPUT_DIR)
        print("LoRA 权重加载成功")
    except Exception as e:
        print(f"未找到 LoRA 权重 ({e})，使用原始模型")

    model.eval()
    return model, tokenizer


def chat(model, tokenizer, messages: list, max_tokens: int = 512) -> str:
    """多轮对话推理"""
    prompt = ""
    for msg in messages:
        prompt += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"
    prompt += "<|im_start|>assistant\n"

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return response.replace("<|im_end|>", "").strip()


# === Gradio UI ===
model, tokenizer = load_chat_model()


def respond(history, msg):
    if history is None:
        history = []

    history.append({"role": "user", "content": msg})

    # 取最近6轮作为上下文
    ctx = []
    for h in history[-12:]:
        ctx.append(h)

    reply = chat(model, tokenizer, ctx)

    history.append({"role": "assistant", "content": reply})
    return history, ""


def clear_fn():
    return [], ""


def create_ui():
    with gr.Blocks(title="中文对话模型") as demo:
        gr.Markdown("# 🤖 中文多轮对话")
        gr.Markdown(f"基座: {MODEL_NAME} | LoRA微调")

        chatbot = gr.Chatbot(height=500)
        txt = gr.Textbox(placeholder="输入你的问题...")
        clear = gr.Button("清空对话")

        txt.submit(fn=respond, inputs=[chatbot, txt], outputs=[chatbot, txt])
        clear.click(fn=clear_fn, outputs=[chatbot, txt])

    return demo
