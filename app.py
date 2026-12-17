"""电商客服 FAQ 演示。检索在本进程里做，回答请求四卡上的 Qwen3-14B。"""

import json
import sys
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from config import DATASET_NAME, DATASET_URL, EMB_PATH, LLM_PATH, SAMPLE_DIR
from embedder import Embedder
from engine import FAQIndex, rag_messages
from llm_client import LLMUnavailable, QwenClient


INDEX = FAQIndex()
EMBEDDER = Embedder("cpu")
try:
    CLIENT = QwenClient()
    MODEL_STATE = f"Qwen3-14B 已连接（服务名 {CLIENT.model_name}，4 卡张量并行）"
except LLMUnavailable as exc:
    CLIENT = None
    MODEL_STATE = f"生成服务还没连上：{exc}"


def answer(question: str):
    question = (question or "").strip()
    if not question:
        return "请先写一个顾客问题。", []
    vector = EMBEDDER.encode([question], as_query=True).numpy()[0]
    hits = INDEX.search(vector, question, top_k=4)
    table = [
        [hit["rank"], f"{hit['score']:.3f}", hit["category"], hit["question"], hit["answer"]]
        for hit in hits
    ]
    if CLIENT is None:
        text = "检索已经完成。生成模型还没连上，下面先给出最接近的一条历史回答：\n" + hits[0]["answer"]
        return text, table
    text = CLIENT.generate(rag_messages(question, hits))
    return text, table


examples = []
example_path = SAMPLE_DIR / "demo_examples.json"
if example_path.exists():
    examples = [[item["question"]] for item in json.loads(example_path.read_text(encoding="utf-8"))]

with gr.Blocks(title="电商客服 FAQ") as demo:
    gr.Markdown(
        f"""# 简易购物自动问答
店铺客服式 FAQ：先从历史问答里检索，再由 **Qwen3-14B** 组织成回答。

- 数据集：[{DATASET_NAME}]({DATASET_URL})（魔搭公开的电商客服单轮对话，**不是**淘宝官方 ECD）
- 生成模型：`{LLM_PATH}`，四张 RTX 5090 张量并行
- 检索模型：`{EMB_PATH}`，查询编码在 CPU 上，避免和四卡推理抢显存
- {MODEL_STATE}
"""
    )
    question = gr.Textbox(label="顾客问题", lines=2, placeholder="例如：这款发什么快递？能便宜一点吗？")
    button = gr.Button("问客服")
    reply = gr.Textbox(label="客服回答", lines=5)
    references = gr.Dataframe(
        headers=["排名", "相关度", "类别", "历史问题", "历史回答"],
        label="检索到的历史问答",
        wrap=True,
    )
    button.click(answer, inputs=question, outputs=[reply, references])
    question.submit(answer, inputs=question, outputs=[reply, references])
    if examples:
        gr.Examples(examples=examples, inputs=question)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
