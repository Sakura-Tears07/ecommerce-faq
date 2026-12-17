"""电商客服演示。回答逻辑与离线评测共用 answer_turn。"""

import json
import sys
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from answer import apply_dropdown, answer_turn, remember_shown
from config import ANSWER_VERSION, DATASET_NAME, DATASET_URL, EMB_PATH, LLM_PATH
from curated_index import CuratedIndex, ManifestError
from embedder import Embedder
from llm_client import LLMUnavailable, QwenClient

try:
    INDEX = CuratedIndex()
    LOAD_ERROR = ""
except (ManifestError, FileNotFoundError) as exc:
    INDEX = None
    LOAD_ERROR = str(exc)

EMBEDDER = Embedder("cpu")
CLIENT: QwenClient | None = None


def connect() -> tuple[QwenClient | None, str]:
    global CLIENT
    try:
        if CLIENT is None:
            CLIENT = QwenClient()
        else:
            CLIENT.ping()
        return CLIENT, f"Qwen3-14B 已连接（{CLIENT.model_name}，4 卡张量并行）"
    except LLMUnavailable:
        CLIENT = None
        try:
            CLIENT = QwenClient()
            return CLIENT, f"Qwen3-14B 已重新连上（{CLIENT.model_name}）"
        except LLMUnavailable as exc:
            CLIENT = None
            return None, f"生成服务不可用：{exc}"


def respond(question: str, product: str, session_json: str):
    try:
        session = json.loads(session_json) if session_json else {}
    except json.JSONDecodeError:
        session = {}
    session = apply_dropdown(session, product)
    if not (question or "").strip():
        return "请先写一个顾客问题。", [], json.dumps(session, ensure_ascii=False), "空问题", product or "未选择"
    if INDEX is None:
        return f"知识库索引不可用：{LOAD_ERROR}", [], json.dumps(session, ensure_ascii=False), "索引错误", product or "未选择"
    result = answer_turn(question, session, INDEX, EMBEDDER, None)
    state = "本轮未调用生成模型。Qwen3-14B 只用于离线对照。"
    shown = result["product_scope"] if result["product_scope"] not in {"", "未选择"} else (product or "未选择")
    session_out = remember_shown(result["session"], shown)
    rows = []
    for hit in result.get("evidence") or []:
        rows.append(
            [
                hit.get("faq_id", ""),
                f"{hit.get('rank_score', 0):.3f}",
                f"{hit.get('cosine', 0):.3f}",
                hit.get("product_scope", ""),
                "；".join(hit.get("conditions") or []),
                hit.get("answer", ""),
            ]
        )
    trace = (
        f"决定：{result['decision']}｜版本：{result['version']}｜"
        f"依据：{', '.join(result.get('evidence_ids') or []) or '无'}｜"
        f"生成：{result.get('render')}｜finish={result.get('finish_reason')}｜{state}"
    )
    return result["text"], rows, json.dumps(session_out, ensure_ascii=False), trace, shown


def clear_session():
    return "会话已清空。之后不会沿用刚才的商品。", [], "{}", "已清空", "未选择"


examples = [
    ["帮我介绍一下茶叶怎么保存"],
    ["天气热，茶叶怎么保存？"],
    ["龙井怎么泡"],
    ["保质期多久"],
    ["我的订单已经退款了吗"],
    ["请解释一下量子纠缠"],
]
products = ["未选择", "茶叶", "干货", "家居", "明前龙井", "武夷肉桂", "纸皮核桃", "新疆灰枣", "纯棉面巾"]

with gr.Blocks(title="电商客服 FAQ") as demo:
    gr.Markdown(
        f"""# 简易购物自动问答
模拟小店「山里杂货」：商品问题直接给出资料原句；查订单、改地址转人工。这一页不连接、也不调用 Qwen3-14B。

- 原始语料：[{DATASET_NAME}]({DATASET_URL})（不是淘宝官方 ECD）。商品数字来自模拟商品卡。
- 检索：`{EMB_PATH}` 与字面 BM25。对照实验里的生成模型：`{LLM_PATH}`，四卡张量并行。
- 版本：`{ANSWER_VERSION}`
"""
    )
    product = gr.Dropdown(products, value="未选择", label="商品（未选择不会清掉已经记住的商品）")
    question = gr.Textbox(label="顾客问题", lines=2, placeholder="例如：茶叶怎么保存？龙井怎么泡？")
    with gr.Row():
        button = gr.Button("问客服")
        clear = gr.Button("清空会话")
    reply = gr.Textbox(label="客服回答", lines=6)
    trace = gr.Textbox(label="依据与版本（给核对用，不是给顾客看的承诺）", lines=2)
    references = gr.Dataframe(
        headers=["faq_id", "排序分（不是可信度）", "向量相似度", "适用范围", "前提", "资料原文"],
        label="进入判断的资料",
        wrap=True,
    )
    state = gr.Textbox(value="{}", visible=False)
    outputs = [reply, references, state, trace, product]
    button.click(respond, inputs=[question, product, state], outputs=outputs)
    question.submit(respond, inputs=[question, product, state], outputs=outputs)
    clear.click(clear_session, outputs=outputs)
    gr.Examples(examples=examples, inputs=question)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
