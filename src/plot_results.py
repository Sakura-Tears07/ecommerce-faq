import json

import matplotlib.pyplot as plt

from config import PROCESSED_DIR, RESULTS_DIR


def _font() -> None:
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _bar(path, labels, series: dict[str, list[float]], ylabel: str, title: str) -> None:
    _font()
    figure, axis = plt.subplots(figsize=(8.2, 4.6))
    import numpy as np

    x = np.arange(len(labels))
    width = 0.8 / max(len(series), 1)
    for offset, (name, values) in enumerate(series.items()):
        axis.bar(x + offset * width, values, width, label=name)
    axis.set_xticks(x + width * (len(series) - 1) / 2, labels)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.set_ylim(0, 1)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot(metrics: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    retrieval = metrics.get("retrieval") or {}
    closed = retrieval.get("closed_set_answer_retrieval_test")
    if closed:
        _bar(
            RESULTS_DIR / "closed_set_retrieval.png",
            ["Recall@1", "Recall@5", "MRR"],
            {
                "BM25": [closed["bm25"]["recall@1"], closed["bm25"]["recall@5"], closed["bm25"]["mrr"]],
                "向量检索": [closed["dense"]["recall@1"], closed["dense"]["recall@5"], closed["dense"]["mrr"]],
                "混合": [closed["hybrid"]["recall@1"], closed["hybrid"]["recall@5"], closed["hybrid"]["mrr"]],
            },
            "分数",
            "答案闭集检索：用问题找回对应回答",
        )
    ranking = retrieval.get("ten_candidate_ranking_test")
    if ranking:
        _bar(
            RESULTS_DIR / "candidate_ranking.png",
            ["Recall@1", "MRR"],
            {
                "BM25": [ranking["bm25"]["recall@1"], ranking["bm25"]["mrr"]],
                "向量检索": [ranking["dense"]["recall@1"], ranking["dense"]["mrr"]],
                "混合": [ranking["hybrid"]["recall@1"], ranking["hybrid"]["mrr"]],
            },
            "分数",
            "10 选 1：正确回答混在 9 条随机回答里",
        )
    kb = retrieval.get("kb_retrieval_test")
    if kb:
        _bar(
            RESULTS_DIR / "kb_retrieval.png",
            ["Char-F1@1", "Char-F1@5"],
            {
                "BM25": [kb["bm25"]["char_f1@1"], kb["bm25"]["char_f1@5"]],
                "向量检索": [kb["dense"]["char_f1@1"], kb["dense"]["char_f1@5"]],
                "混合": [kb["hybrid"]["char_f1@1"], kb["hybrid"]["char_f1@5"]],
            },
            "与标准回答的字重合",
            "知识库检索：测试问句不在库中",
        )
    generation = (metrics.get("generation") or {}).get("metrics")
    if generation:
        _bar(
            RESULTS_DIR / "generation.png",
            ["Char-F1", "ROUGE-L"],
            {
                "不检索，直接生成": [generation["no_retrieval"]["char_f1"], generation["no_retrieval"]["rouge_l"]],
                "直接返回 Top1": [generation["extractive_top1"]["char_f1"], generation["extractive_top1"]["rouge_l"]],
                "检索后生成": [generation["rag"]["char_f1"], generation["rag"]["rouge_l"]],
            },
            "与标准回答的重合",
            "Qwen3-14B 生成对比",
        )
    stats_path = PROCESSED_DIR / "stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        counts = stats["train"]["categories"]
        _font()
        figure, axis = plt.subplots(figsize=(7.2, 4.4))
        names = list(counts)
        axis.bar(names, [counts[name] for name in names])
        axis.set_title("知识库问题类别")
        axis.set_ylabel("条数")
        figure.tight_layout()
        figure.savefig(RESULTS_DIR / "categories.png", dpi=140)
        plt.close(figure)
