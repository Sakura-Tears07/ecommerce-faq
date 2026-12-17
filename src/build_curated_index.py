"""编码整理后的 FAQ。默认用 CPU，避免和四卡上的 Qwen3-14B 抢显存。"""

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bm25 import CharBM25
from config import INDEX_DIR
from curated_index import load_faqs, write_manifest
from embedder import Embedder
from textutil import char_ngrams


def main() -> None:
    device = os.environ.get("FAQ_EMB_DEVICE", "cpu")
    faqs = load_faqs()
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    embedder = Embedder(device)
    questions = [item["question"] for item in faqs]
    qa_texts = [item["question"] + "\n" + item["answer"] for item in faqs]
    print(f"encode {len(faqs)} faqs on {device}", flush=True)
    question_emb = embedder.encode(questions, as_query=False).numpy().astype(np.float16)
    qa_emb = embedder.encode(qa_texts, as_query=False).numpy().astype(np.float16)
    np.save(INDEX_DIR / "curated_question.npy", question_emb)
    np.save(INDEX_DIR / "curated_qa.npy", qa_emb)
    CharBM25.fit([char_ngrams(text) for text in questions]).save(INDEX_DIR, "curated_question")
    write_manifest(faqs, int(question_emb.shape[1]))
    print("curated index ready", question_emb.shape, flush=True)


if __name__ == "__main__":
    main()
