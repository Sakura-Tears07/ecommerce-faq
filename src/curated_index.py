"""带版本校验的小知识库索引。页面回答只用这一份，不用五万条闲聊当事实。"""

import hashlib
import json
from datetime import datetime, timezone

import numpy as np

from bm25 import CharBM25
from config import ANSWER_VERSION, CURATED_PATH, EMB_PATH, INDEX_DIR, MAX_LENGTH, RETRIEVAL_CONFIG, TASK_INSTRUCTION
from hybrid import combine
from textutil import char_ngrams


def load_faqs() -> list[dict]:
    return json.loads(CURATED_PATH.read_text(encoding="utf-8"))


def _hash(faqs: list[dict], fields: list[str]) -> str:
    payload = json.dumps([{key: item.get(key) for key in fields} for item in faqs], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def encoding_hash(faqs: list[dict]) -> str:
    """只覆盖被编码的文本。变了就必须重建向量。"""
    return _hash(faqs, ["faq_id", "question", "answer"])


def business_hash(faqs: list[dict]) -> str:
    """商品范围、条件和保留词变了也要拒绝旧索引。"""
    return _hash(
        faqs,
        [
            "faq_id",
            "question",
            "answer",
            "product_id",
            "product_scope",
            "category",
            "conditions",
            "claim_key",
            "claim_value",
            "must_keep",
            "valid_from",
            "valid_to",
            "intent",
        ],
    )


def manifest_path():
    return INDEX_DIR / "curated_manifest.json"


class ManifestError(RuntimeError):
    pass


class CuratedIndex:
    def __init__(self):
        self.faqs = load_faqs()
        manifest = json.loads(manifest_path().read_text(encoding="utf-8"))
        if manifest.get("encoding_sha256") != encoding_hash(self.faqs):
            raise ManifestError("编码内容已变，请重新运行 src/build_curated_index.py")
        if manifest.get("business_sha256") != business_hash(self.faqs):
            raise ManifestError("商品范围或条件已变，请重新运行 src/build_curated_index.py")
        if manifest.get("model") != EMB_PATH:
            raise ManifestError("清单里的模型和当前 FAQ_EMB_PATH 不一致")
        if manifest.get("task_instruction") != TASK_INSTRUCTION:
            raise ManifestError("清单里的检索任务说明和当前配置不一致")
        if manifest.get("faq_ids") != [item["faq_id"] for item in self.faqs]:
            raise ManifestError("FAQ 顺序和索引不一致，请重建索引。")
        if manifest.get("dim") != 1024 or manifest.get("max_length") != MAX_LENGTH:
            raise ManifestError("编码参数和索引不一致，请重建索引。")
        self.manifest = manifest
        self.question_emb = np.load(INDEX_DIR / "curated_question.npy").astype(np.float32)
        self.qa_emb = np.load(INDEX_DIR / "curated_qa.npy").astype(np.float32)
        self.question_bm25 = CharBM25.load(INDEX_DIR, "curated_question")
        if not RETRIEVAL_CONFIG.is_file():
            raise ManifestError(f"缺少检索配置 {RETRIEVAL_CONFIG}。页面不使用另一套默认权重或门槛。")
        retrieval = json.loads(RETRIEVAL_CONFIG.read_text(encoding="utf-8"))
        self.alpha = float(retrieval["alpha"])
        self.alpha_note = retrieval.get("alpha_note", "")
        self.gate = {
            "overlap_min": float(retrieval["overlap_min"]),
            "cosine_min": float(retrieval["cosine_min"]),
            "overlap_floor": float(retrieval["overlap_floor"]),
        }
        self.retrieval_config = str(RETRIEVAL_CONFIG)

    def rank(
        self,
        query_emb: np.ndarray,
        question: str,
        alpha: float | None = None,
        mode: str = "question",
        allowed_scopes: set[str] | None = None,
    ) -> list[dict]:
        alpha = self.alpha if alpha is None else alpha
        matrix = self.question_emb if mode == "question" else self.qa_emb
        cosine = matrix @ query_emb.astype(np.float32)
        sparse = self.question_bm25.score(char_ngrams(question))
        indices = [
            index
            for index, item in enumerate(self.faqs)
            if allowed_scopes is None or item["product_scope"] in allowed_scopes
        ]
        if not indices:
            return []
        sub_cosine = cosine[indices]
        sub_sparse = sparse[indices]
        order_score = combine(sub_cosine.reshape(-1, 1), sub_sparse.reshape(-1, 1), alpha)[:, 0]
        hits = []
        for local, index in enumerate(indices):
            item = self.faqs[index]
            hits.append(
                {
                    "faq_id": item["faq_id"],
                    "intent": item["intent"],
                    "product_scope": item["product_scope"],
                    "product_id": item["product_id"],
                    "conditions": item["conditions"],
                    "claim_key": item["claim_key"],
                    "claim_value": item["claim_value"],
                    "question": item["question"],
                    "answer": item["answer"],
                    "must_keep": item["must_keep"],
                    "source": item["source"],
                    "valid_from": item["valid_from"],
                    "valid_to": item["valid_to"],
                    "cosine": float(sub_cosine[local]),
                    "rank_score": float(order_score[local]),
                }
            )
        hits.sort(key=lambda hit: hit["rank_score"], reverse=True)
        return hits


def write_manifest(faqs: list[dict], dim: int) -> None:
    payload = {
        "answer_version": ANSWER_VERSION,
        "encoding_sha256": encoding_hash(faqs),
        "business_sha256": business_hash(faqs),
        "faq_ids": [item["faq_id"] for item in faqs],
        "count": len(faqs),
        "model": EMB_PATH,
        "max_length": MAX_LENGTH,
        "dim": dim,
        "pooling": "last_token",
        "normalized": True,
        "task_instruction": TASK_INSTRUCTION,
        "index_modes": ["question", "question_plus_answer"],
        "built_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path().write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
