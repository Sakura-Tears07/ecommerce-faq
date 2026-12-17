import json
from pathlib import Path

import numpy as np

from bm25 import CharBM25
from config import INDEX_DIR, PROCESSED_DIR
from textutil import char_ngrams, normalize


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def minmax_columns(scores: np.ndarray) -> np.ndarray:
    low = scores.min(axis=0)
    high = scores.max(axis=0)
    return (scores - low) / np.clip(high - low, 1e-6, None)


def combine(dense: np.ndarray, sparse: np.ndarray, alpha: float) -> np.ndarray:
    if alpha <= 0:
        return sparse
    if alpha >= 1:
        return dense
    return alpha * minmax_columns(dense) + (1.0 - alpha) * minmax_columns(sparse)


def topk_indices(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, scores.shape[0])
    chosen = np.argpartition(-scores, k - 1)[:k]
    return chosen[np.argsort(-scores[chosen])]


class FAQIndex:
    def __init__(self):
        self.rows = load_jsonl(PROCESSED_DIR / "train.jsonl")
        self.questions = [row["question"] for row in self.rows]
        self.answers = [row["answer"] for row in self.rows]
        self.categories = [row["category"] for row in self.rows]
        self.doc_emb = np.load(INDEX_DIR / "train_faq.npy").astype(np.float32)
        self.bm25 = CharBM25.load(INDEX_DIR, "train_faq")
        alpha_path = INDEX_DIR / "alpha.json"
        self.alpha = 0.6
        if alpha_path.exists():
            self.alpha = float(json.loads(alpha_path.read_text(encoding="utf-8"))["alpha"])

    def search_matrix(self, query_emb: np.ndarray, query_tokens: list[list[str]], alpha: float | None = None) -> np.ndarray:
        alpha = self.alpha if alpha is None else alpha
        dense = self.doc_emb @ query_emb.T
        sparse = self.bm25.score_many(query_tokens)
        return combine(dense, sparse, alpha)

    def search(self, query_emb: np.ndarray, question: str, top_k: int = 4, alpha: float | None = None) -> list[dict]:
        scores = self.search_matrix(query_emb.reshape(1, -1), [char_ngrams(question)], alpha)[:, 0]
        hits = []
        for rank, index in enumerate(topk_indices(scores, top_k), start=1):
            hits.append(
                {
                    "rank": rank,
                    "score": float(scores[index]),
                    "id": self.rows[index]["id"],
                    "category": self.categories[index],
                    "question": self.questions[index],
                    "answer": self.answers[index],
                }
            )
        return hits


SYSTEM_RAG = (
    "你是店铺里的电商客服。请只根据给出的历史问答回答顾客，语气自然、简短、有礼貌。\n"
    "规则：\n"
    "1. 只使用历史问答里出现过的信息，不要编造价格、库存、发货时间和售后承诺。\n"
    "2. 历史问答如果不够回答，就说明目前确认不了，请顾客补充商品或订单信息。\n"
    "3. 用 1 到 3 句话，只输出给顾客看的回答。"
)

SYSTEM_FREE = (
    "你是店铺里的电商客服。请用 1 到 3 句口语回答顾客。\n"
    "不要编造具体价格、库存和发货时效。不确定就说明需要顾客补充商品或订单信息。\n"
    "只输出给顾客看的回答。"
)


def rag_messages(question: str, hits: list[dict]) -> list[dict]:
    lines = [f"[{hit['rank']}] 问：{hit['question']}\n答：{hit['answer']}" for hit in hits]
    user = "顾客问题：" + normalize(question) + "\n\n可参考的历史问答：\n" + "\n".join(lines)
    return [
        {"role": "system", "content": SYSTEM_RAG},
        {"role": "user", "content": user},
    ]


def free_messages(question: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_FREE},
        {"role": "user", "content": "顾客问题：" + normalize(question)},
    ]
