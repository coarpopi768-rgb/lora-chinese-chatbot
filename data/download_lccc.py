"""一次性下载LCCC并转存为本地JSON"""
import json
from datasets import load_dataset

print("加载 LCCC...")
raw = load_dataset("lccc", "base", split="train", trust_remote_code=True)

# 只处理前15000条
raw = raw.select(range(15000))

samples = []
for item in raw:
    dialog = item.get("dialog")
    if not isinstance(dialog, list):
        continue
    turns = [t.replace(" ", "") for t in dialog if isinstance(t, str) and t.strip()]
    if len(turns) < 2:
        continue
    messages = []
    for j, turn in enumerate(turns):
        messages.append({"role": "user" if j % 2 == 0 else "assistant", "content": turn})
    if len(messages) >= 2:
        samples.append({"messages": messages})
    if len(samples) >= 5000:
        break

with open("data/lccc_5k.json", "w", encoding="utf-8") as f:
    json.dump(samples, f, ensure_ascii=False, indent=2)

print(f"完成！保存 {len(samples)} 条到 data/lccc_5k.json")
