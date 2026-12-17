"""为训练集 FAQ、以及验证/测试的问句和答案建立向量与 BM25。"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bm25 import CharBM25
from config import EMB_DEVICE, INDEX_DIR, PROCESSED_DIR
from embedder import Embedder
from textutil import char_ngrams


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
    return rows


def save_matrix(path: Path, matrix) -> None:
    array = matrix.numpy().astype(np.float16)
    np.save(path, array)
    print(f"saved {path.name} {array.shape}", flush=True)


def faq_text(row: dict) -> str:
    return f"问题：{row['question']}\n回答：{row['answer']}"


def main() -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    splits = {name: load_jsonl(PROCESSED_DIR / f"{name}.jsonl") for name in ("train", "dev", "test")}
    print(
        "counts",
        {name: len(rows) for name, rows in splits.items()},
        "device",
        EMB_DEVICE,
        flush=True,
    )
    embedder = Embedder(EMB_DEVICE)

    train_docs = [faq_text(row) for row in splits["train"]]
    print("embed train FAQ", len(train_docs), flush=True)
    save_matrix(INDEX_DIR / "train_faq.npy", embedder.encode(train_docs, as_query=False))
    CharBM25.fit([char_ngrams(text) for text in train_docs]).save(INDEX_DIR, "train_faq")

    for name in ("dev", "test"):
        questions = [row["question"] for row in splits[name]]
        answers = [row["answer"] for row in splits[name]]
        print(f"embed {name} questions", len(questions), flush=True)
        save_matrix(INDEX_DIR / f"{name}_query.npy", embedder.encode(questions, as_query=True))
        print(f"embed {name} answers", len(answers), flush=True)
        save_matrix(INDEX_DIR / f"{name}_answer.npy", embedder.encode(answers, as_query=False))
        CharBM25.fit([char_ngrams(answer) for answer in answers]).save(INDEX_DIR, f"{name}_answer")

    print("index ready", flush=True)


if __name__ == "__main__":
    main()
