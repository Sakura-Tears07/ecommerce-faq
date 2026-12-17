"""检索对比，以及可选的 Qwen3-14B 生成对比。"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bm25 import CharBM25
from config import INDEX_DIR, PROCESSED_DIR, RESULTS_DIR, SEED
from engine import FAQIndex, free_messages, rag_messages
from llm_client import QwenClient
from plot_results import plot
from textutil import char_f1, char_ngrams, mean, rouge_l


ALPHAS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]


def load_jsonl(name: str) -> list[dict]:
    with (PROCESSED_DIR / f"{name}.jsonl").open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def load_emb(name: str) -> np.ndarray:
    return np.load(INDEX_DIR / name).astype(np.float32)


def metric_block(f1_at_1: list[float], f1_at_5: list[float]) -> dict:
    return {
        "char_f1@1": round(mean(f1_at_1), 4),
        "char_f1@5": round(mean(f1_at_5), 4),
        "n": len(f1_at_1),
    }


def kb_f1(scores: np.ndarray, answers: list[str], golds: list[str]) -> dict:
    f1_at_1 = []
    f1_at_5 = []
    for column, gold in enumerate(golds):
        chosen = np.argpartition(-scores[:, column], 4)[:5]
        chosen = chosen[np.argsort(-scores[chosen, column])]
        predicted = [answers[int(index)] for index in chosen]
        f1_at_1.append(char_f1(predicted[0], gold))
        f1_at_5.append(max(char_f1(text, gold) for text in predicted))
    return metric_block(f1_at_1, f1_at_5)


def candidate_ranking(scores: np.ndarray, negatives: int = 9) -> dict:
    """每个问题只在「正确回答 + 若干随机回答」里排序，和客服检索论文的候选重排设置一致。"""
    rng = np.random.default_rng(SEED)
    n = scores.shape[1]
    recall_at_1 = []
    reciprocal = []
    for column in range(n):
        drawn = rng.choice(n - 1, size=negatives, replace=False)
        drawn = drawn + (drawn >= column)
        candidates = np.concatenate(([column], drawn))
        order = np.argsort(-scores[candidates, column])
        rank = int(np.where(candidates[order] == column)[0][0]) + 1
        recall_at_1.append(1.0 if rank == 1 else 0.0)
        reciprocal.append(1.0 / rank)
    return {
        "candidates": negatives + 1,
        "recall@1": round(mean(recall_at_1), 4),
        "mrr": round(mean(reciprocal), 4),
        "n": n,
    }


def closed_set(scores: np.ndarray, answers: list[str]) -> dict:
    recall_at_1 = []
    recall_at_5 = []
    reciprocal = []
    for column, gold in enumerate(answers):
        order = np.argsort(-scores[:, column])
        rank = None
        for position, index in enumerate(order, start=1):
            if answers[int(index)] == gold:
                rank = position
                break
        recall_at_1.append(1.0 if rank is not None and rank <= 1 else 0.0)
        recall_at_5.append(1.0 if rank is not None and rank <= 5 else 0.0)
        reciprocal.append(0.0 if rank is None else 1.0 / rank)
    return {
        "recall@1": round(mean(recall_at_1), 4),
        "recall@5": round(mean(recall_at_5), 4),
        "mrr": round(mean(reciprocal), 4),
        "n": len(answers),
        "unique_answer_ratio": round(len(set(answers)) / max(len(answers), 1), 4),
    }


def dense_and_sparse(doc_emb: np.ndarray, query_emb: np.ndarray, bm25: CharBM25, questions: list[str]) -> tuple[np.ndarray, np.ndarray]:
    dense = doc_emb @ query_emb.T
    sparse = bm25.score_many([char_ngrams(question) for question in questions])
    return dense, sparse


def run_retrieval() -> dict:
    index = FAQIndex()
    dev = load_jsonl("dev")
    test = load_jsonl("test")
    rng = np.random.default_rng(SEED)
    tune_n = min(1000, len(dev))
    tune_ids = np.sort(rng.choice(len(dev), size=tune_n, replace=False))
    dev_q = load_emb("dev_query.npy")[tune_ids]
    dev_questions = [dev[int(i)]["question"] for i in tune_ids]
    dev_golds = [dev[int(i)]["answer"] for i in tune_ids]
    print(f"tune hybrid alpha on {tune_n} dev questions", flush=True)
    dev_dense, dev_sparse = dense_and_sparse(index.doc_emb, dev_q, index.bm25, dev_questions)

    from engine import combine

    tune_table = []
    best_alpha = 0.6
    best_f1 = -1.0
    for alpha in ALPHAS:
        scores = combine(dev_dense, dev_sparse, alpha)
        block = kb_f1(scores, index.answers, dev_golds)
        block["alpha"] = alpha
        tune_table.append(block)
        print(" alpha", alpha, block, flush=True)
        if block["char_f1@1"] > best_f1:
            best_f1 = block["char_f1@1"]
            best_alpha = alpha
    (INDEX_DIR / "alpha.json").write_text(
        json.dumps({"alpha": best_alpha, "dev_char_f1@1": best_f1}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    index.alpha = best_alpha

    print("evaluate test KB retrieval", flush=True)
    test_q = load_emb("test_query.npy")
    test_questions = [row["question"] for row in test]
    test_golds = [row["answer"] for row in test]
    test_dense, test_sparse = dense_and_sparse(index.doc_emb, test_q, index.bm25, test_questions)
    kb_metrics = {}
    for name, alpha in (("bm25", 0.0), ("dense", 1.0), ("hybrid", best_alpha)):
        kb_metrics[name] = kb_f1(combine(test_dense, test_sparse, alpha), index.answers, test_golds)
        print(" kb", name, kb_metrics[name], flush=True)

    print("evaluate closed-set answer retrieval", flush=True)
    answer_emb = load_emb("test_answer.npy")
    answer_bm25 = CharBM25.load(INDEX_DIR, "test_answer")
    answer_dense, answer_sparse = dense_and_sparse(answer_emb, test_q, answer_bm25, test_questions)
    closed = {}
    ranking = {}
    for name, alpha in (("bm25", 0.0), ("dense", 1.0), ("hybrid", best_alpha)):
        mixed = combine(answer_dense, answer_sparse, alpha)
        closed[name] = closed_set(mixed, test_golds)
        ranking[name] = candidate_ranking(mixed)
        print(" closed", name, closed[name], flush=True)
        print(" rank10", name, ranking[name], flush=True)

    return {
        "alpha": best_alpha,
        "alpha_tune_dev": tune_table,
        "kb_retrieval_test": kb_metrics,
        "closed_set_answer_retrieval_test": closed,
        "ten_candidate_ranking_test": ranking,
    }


def run_generation(limit: int) -> dict:
    from engine import FAQIndex

    index = FAQIndex()
    client = QwenClient()
    test = load_jsonl("test")
    query_emb = load_emb("test_query.npy")
    rng = np.random.default_rng(SEED)
    candidate = [i for i, row in enumerate(test) if len(row["question"]) >= 6]
    chosen = np.sort(rng.choice(candidate, size=min(limit, len(candidate)), replace=False))
    records = []
    groups = {"no_retrieval": [], "extractive_top1": [], "rag": []}
    for number, index_in_test in enumerate(chosen, start=1):
        row = test[int(index_in_test)]
        hits = index.search(query_emb[int(index_in_test)], row["question"], top_k=3)
        extractive = hits[0]["answer"]
        free = client.generate(free_messages(row["question"]))
        guided = client.generate(rag_messages(row["question"], hits))
        item = {
            "id": row["id"],
            "category": row["category"],
            "question": row["question"],
            "gold": row["answer"],
            "retrieved": hits,
            "no_retrieval": free,
            "extractive_top1": extractive,
            "rag": guided,
        }
        records.append(item)
        for key, text in (("no_retrieval", free), ("extractive_top1", extractive), ("rag", guided)):
            groups[key].append({"f1": char_f1(text, row["answer"]), "rouge_l": rouge_l(text, row["answer"])})
        print(f"generated {number}/{len(chosen)}", row["question"][:24], flush=True)

    summary = {}
    for key, values in groups.items():
        summary[key] = {
            "char_f1": round(mean([item["f1"] for item in values]), 4),
            "rouge_l": round(mean([item["rouge_l"] for item in values]), 4),
            "n": len(values),
        }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "generation_examples.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"model": client.model_name, "tp_size": 4, "metrics": summary}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["retrieval", "generate", "all"], default="retrieval")
    parser.add_argument("--gen-samples", type=int, default=40)
    args = parser.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "metrics.json"
    metrics = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if args.stage in ("retrieval", "all"):
        metrics["retrieval"] = run_retrieval()
    if args.stage in ("generate", "all"):
        metrics["generation"] = run_generation(args.gen_samples)
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    plot(metrics)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
