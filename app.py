"""电商客服演示。回答逻辑与离线评测共用 answer_turn。"""

import json
import sys
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from answer import apply_dropdown, answer_turn, remember_shown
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
    sources = list(dict.fromkeys(hit.get("product_scope", "店铺") for hit in result.get("evidence") or []))
    trace = "资料范围：" + "、".join(sources) if sources else "本次没有引用商品资料。"
    return result["text"], rows, json.dumps(session_out, ensure_ascii=False), trace, shown


def clear_session():
    return "会话已清空。", [], "{}", "已清空", "未选择"


examples = [
    ["龙井怎么泡"],
    ["茶叶怎么保存"],
    ["龙井和肉桂分别多少钱"],
    ["满多少钱包邮"],
    ["龙井有现货吗"],
    ["我的订单已经退款了吗"],
]
products = ["未选择", "茶叶", "干货", "家居", "明前龙井", "武夷肉桂", "纸皮核桃", "新疆灰枣", "纯棉面巾"]

with gr.Blocks(
    title="山里杂货 · 商品咨询",
) as demo:
    gr.Markdown(
        """# 山里杂货 · 商品咨询
询问商品价格、规格、保存和使用方法，也可以了解配送与退货规则。

课程演示店铺，商品和规则均为模拟资料。订单查询或修改请联系人工客服。
"""
    )
    product = gr.Dropdown(products, value="未选择", label="商品")
    question = gr.Textbox(label="顾客问题", lines=2, placeholder="例如：茶叶怎么保存？龙井怎么泡？")
    with gr.Row():
        button = gr.Button("问客服")
        clear = gr.Button("清空会话")
    reply = gr.Textbox(label="客服回答", lines=5, interactive=False)
    with gr.Accordion("查看回答依据", open=False):
        trace = gr.Textbox(label="资料来源", lines=1, interactive=False)
        references = gr.Dataframe(
            headers=["资料编号", "排序分", "向量相似度", "适用商品", "适用条件", "资料原文"],
            label="参考资料",
            wrap=True,
            interactive=False,
        )
        gr.Markdown("排序分用于比较候选资料，不表示回答正确的概率。")
    state = gr.Textbox(value="{}", visible=False)
    outputs = [reply, references, state, trace, product]
    button.click(respond, inputs=[question, product, state], outputs=outputs)
    question.submit(respond, inputs=[question, product, state], outputs=outputs)
    clear.click(clear_session, outputs=outputs)
    gr.Examples(examples=examples, inputs=question, label="试试这些问题")

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, theme=gr.themes.Soft(), footer_links=[])
