"""
LoRA 中文对话模型
    python app.py            # 启动对话
    python app.py --train    # 微调训练
"""
import sys


def main():
    args = sys.argv[1:]

    if "--train" in args:
        from train.train import train
        train()
    else:
        from chat.chat_ui import create_ui
        demo = create_ui()
        demo.launch()


if __name__ == "__main__":
    main()
