import json

def clean_text(text: str) -> str:
    """简单清洗：去多余空白、统一标点"""
    import re
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return text

def to_sharegpt(conversations: list) -> list:
    """转为 ShareGPT 格式 [{role, content}, ...]"""
    result = []
    for turn in conversations:
        result.append({
            "role": "user" if turn["speaker"] == "human" else "assistant",
            "content": clean_text(turn["text"])
        })
    return result

def to_chatml(conversations: list) -> str:
    """转为 ChatML 格式文本"""
    parts = []
    for turn in conversations:
        role = "user" if turn["speaker"] == "human" else "assistant"
        parts.append(f"<|im_start|>{role}\n{clean_text(turn['text'])}<|im_end|>")
    return "\n".join(parts)


if __name__ == "__main__":
    # 示例：加载原始数据 → 清洗 → 保存
    sample = [
        {"speaker": "human", "text": "你好，请介绍一下你自己"},
        {"speaker": "assistant", "text": "你好！我是小明，一个乐于助人的AI助手。"},
    ]
    print("ShareGPT:", json.dumps(to_sharegpt(sample), ensure_ascii=False, indent=2))
    print("\nChatML:", to_chatml(sample))
