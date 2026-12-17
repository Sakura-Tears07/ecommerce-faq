"""电商客服演示。回答逻辑与离线评测共用 answer_turn。"""

import json
import sys
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from answer import apply_dropdown, answer_turn, remember_shown
from config import ANSWER_VERSION, DATASET_NAME, DATASET_URL, EMB_PATH
from curated_index import CuratedIndex, ManifestError
from embedder import Embedder

try:
    INDEX = CuratedIndex()
    LOAD_ERROR = ""
except (ManifestError, FileNotFoundError, KeyError) as exc:
    INDEX = None
    LOAD_ERROR = str(exc)

EMBEDDER = Embedder("cpu")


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
        f"版本：{result['version']}｜"
        f"依据：{', '.join(result.get('evidence_ids') or []) or '无'}"
    )
    return result["text"], rows, json.dumps(session_out, ensure_ascii=False), trace, shown


def clear_session():
    return "会话已清空。", [], "{}", "已清空", "未选择"


examples = [
    ["帮我介绍一下茶叶怎么保存"],
    ["天气热，茶叶怎么保存？"],
    ["龙井怎么泡"],
    ["保质期多久"],
    ["我的订单已经退款了吗"],
    ["请解释一下量子纠缠"],
]
products = ["未选择", "茶叶", "干货", "家居", "明前龙井", "武夷肉桂", "纸皮核桃", "新疆灰枣", "纯棉面巾"]

with gr.Blocks(
    title="电商客服 FAQ",
    theme=gr.themes.Soft(),
    css="textarea, input, label, .prose, .markdown { color: #1a1a1a !important; } textarea { background: #ffffff !important; }",
) as demo:
    gr.Markdown(
        f"""# 简易购物自动问答
模拟小店「山里杂货」：商品问题根据资料原句回答，订单和改地址转到人工。

- 商品资料为课程演示编写。公开语料 [{DATASET_NAME}]({DATASET_URL}) 用于早期检索实验。
- 检索模型：`{EMB_PATH}`，并与字符 BM25 混合。
- 版本：`{ANSWER_VERSION}`
"""
    )
    product = gr.Dropdown(products, value="未选择", label="商品")
    question = gr.Textbox(label="顾客问题", lines=2, placeholder="例如：茶叶怎么保存？龙井怎么泡？")
    with gr.Row():
        button = gr.Button("问客服")
        clear = gr.Button("清空会话")
    reply = gr.Textbox(label="客服回答", lines=6)
    trace = gr.Textbox(label="检索依据", lines=2)
    references = gr.Dataframe(
        headers=["faq_id", "排序分", "向量相似度", "适用范围", "前提", "资料原文"],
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
