import json
from collections import Counter

import numpy as np
import scipy.sparse as sp


class CharBM25:
    """字、二字片段上的 BM25。权重预先写入稀疏矩阵，多条查询一次矩阵乘法。"""

    def __init__(self, vocab: dict[str, int], weights: sp.csr_matrix, k1: float, b: float):
        self.vocab = vocab
        self.weights = weights.tocsr().astype(np.float32)
        self.k1 = k1
        self.b = b

    @classmethod
    def fit(cls, documents: list[list[str]], k1: float = 1.5, b: float = 0.75) -> "CharBM25":
        df: Counter[str] = Counter()
        for tokens in documents:
            df.update(set(tokens))
        vocab = {token: i for i, token in enumerate(sorted(df))}
        n_docs = len(documents)
        idf = np.zeros(len(vocab), dtype=np.float32)
        for token, freq in df.items():
            idf[vocab[token]] = np.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
        avgdl = sum(len(tokens) for tokens in documents) / max(n_docs, 1)
        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []
        for doc_id, tokens in enumerate(documents):
            tf = Counter(tokens)
            length_norm = k1 * (1 - b + b * len(tokens) / max(avgdl, 1e-6))
            for token, count in tf.items():
                weight = idf[vocab[token]] * (count * (k1 + 1)) / (count + length_norm)
                rows.append(doc_id)
                cols.append(vocab[token])
                data.append(float(weight))
        matrix = sp.csr_matrix(
            (np.asarray(data, dtype=np.float32), (rows, cols)),
            shape=(n_docs, len(vocab)),
            dtype=np.float32,
        )
        return cls(vocab, matrix, k1, b)

    def score(self, tokens: list[str]) -> np.ndarray:
        column = np.zeros(len(self.vocab), dtype=np.float32)
        for token in set(tokens):
            index = self.vocab.get(token)
            if index is not None:
                column[index] = 1.0
        return np.asarray(self.weights.dot(column), dtype=np.float32).ravel()

    def score_many(self, queries: list[list[str]]) -> np.ndarray:
        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []
        for query_id, tokens in enumerate(queries):
            seen: set[int] = set()
            for token in tokens:
                index = self.vocab.get(token)
                if index is None or index in seen:
                    continue
                seen.add(index)
                rows.append(index)
                cols.append(query_id)
                data.append(1.0)
        query_matrix = sp.csr_matrix(
            (np.asarray(data, dtype=np.float32), (rows, cols)),
            shape=(len(self.vocab), len(queries)),
            dtype=np.float32,
        )
        return np.asarray(self.weights.dot(query_matrix).todense(), dtype=np.float32)

    def save(self, directory, stem: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        sp.save_npz(directory / f"{stem}_bm25.npz", self.weights)
        payload = {"vocab": self.vocab, "k1": self.k1, "b": self.b}
        (directory / f"{stem}_bm25_vocab.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory, stem: str) -> "CharBM25":
        payload = json.loads((directory / f"{stem}_bm25_vocab.json").read_text(encoding="utf-8"))
        weights = sp.load_npz(directory / f"{stem}_bm25.npz")
        return cls(payload["vocab"], weights, payload["k1"], payload["b"])
