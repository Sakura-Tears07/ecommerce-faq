"""整理后 FAQ 的检索、拒答和订单边界评测。页面走同一套 answer_turn。"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from answer import answer_turn, apply_dropdown, remember_shown
from config import EVAL_DIR, RESULTS_DIR, SEED
from curated_index import CuratedIndex
from embedder import Embedder
from llm_client import LLMUnavailable, QwenClient
from policy import contains_forbidden
from textutil import char_f1, mean, rouge_l

ALPHAS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
NEGATIVES = ["请解释一下", "随便聊聊", "今天心情怎么样", "帮我写作业"]


def ranking_metrics(index: CuratedIndex, embedder: Embedder, queries: list[dict], alpha: float, mode: str) -> dict:
    vectors = embedder.encode([row["question"] for row in queries], as_query=True).numpy()
    hit1, hit5, rr = [], [], []
    for row, vector in zip(queries, vectors):
        ranked = index.rank(vector, row["question"], alpha=alpha, mode=mode)
        ids = [hit["faq_id"] for hit in ranked]
        gold_ids = row.get("gold_ids") or [row["faq_id"]]
        hit1.append(1.0 if ids and ids[0] in gold_ids else 0.0)
        hit5.append(1.0 if any(gold in ids[:5] for gold in gold_ids) else 0.0)
        positions = [ids.index(gold) for gold in gold_ids if gold in ids]
        rr.append(0.0 if not positions else 1.0 / (min(positions) + 1))
    return {"hit@1": round(mean(hit1), 4), "hit@5": round(mean(hit5), 4), "mrr": round(mean(rr), 4), "n": len(queries)}


def tune_alpha(index, embedder, dev_queries) -> dict:
    table = []
    best_alpha, best_hit = 0.5, -1.0
    for alpha in ALPHAS:
        metrics = ranking_metrics(index, embedder, dev_queries, alpha, "question")
        metrics["alpha"] = alpha
        table.append(metrics)
        print(" alpha", alpha, metrics["hit@1"], flush=True)
        if metrics["hit@1"] > best_hit:
            best_hit = metrics["hit@1"]
            best_alpha = alpha
    ordered = sorted(table, key=lambda item: item["hit@1"], reverse=True)
    gap = ordered[0]["hit@1"] - ordered[1]["hit@1"]
    note = (
        f"在这份验证提问上，问题侧索引的 Hit@1 最高是 {best_alpha}（{best_hit}）。"
        f"与次高相差 {gap:.4f}。这不是普遍最优参数。"
    )
    payload = {
        "alpha": best_alpha,
        "dev_hit@1": best_hit,
        "gap_to_second": round(gap, 4),
        "table": table,
        "note": note + " 页面使用 config/retrieval.json，不读取 data/index 里的参数文件。",
        "serving_alpha": index.alpha,
    }
    return payload


def tune_gate(index, embedder, dev_queries) -> dict:
    positive_vectors = embedder.encode([row["question"] for row in dev_queries], as_query=True).numpy()
    negatives_vectors = embedder.encode(NEGATIVES, as_query=True).numpy()
    positives = []
    for row, vector in zip(dev_queries, positive_vectors):
        ranked = index.rank(vector, row["question"], alpha=index.alpha)
        hit = next(item for item in ranked if item["faq_id"] == row["faq_id"])
        from policy import overlap_ratio

        positives.append((overlap_ratio(row["question"], hit["question"] + hit["answer"]), hit["cosine"]))
    negatives = []
    for question, vector in zip(NEGATIVES, negatives_vectors):
        top = index.rank(vector, question, alpha=index.alpha)[0]
        from policy import overlap_ratio

        negatives.append((overlap_ratio(question, top["question"] + top["answer"]), top["cosine"]))
    from policy import passes_gate

    neg_max = max(cosine for _, cosine in negatives)
    # 验证集范围外问题的最高原始余弦之上留一点空隙。排序分不做门槛。
    cosine_min = round(neg_max + 0.08, 2)
    gate = {"overlap_min": 0.55, "cosine_min": cosine_min, "overlap_floor": 0.0}
    good = sum(passes_gate(overlap, cosine, **gate) for overlap, cosine in positives) / len(positives)
    blocked = sum(not passes_gate(overlap, cosine, **gate) for overlap, cosine in negatives) / len(negatives)
    best_key = {
        **gate,
        "negative_max_cosine": round(neg_max, 4),
        "dev_positive_pass": round(good, 4),
        "dev_negative_block": round(blocked, 4),
        "note": "门槛来自这份验证问题：范围外问法的最高原始余弦加上 0.08。它不是排序分，也不能写成通用置信度。",
    }
    best_key["serving_gate"] = {
        "overlap_min": index.gate["overlap_min"],
        "cosine_min": index.gate["cosine_min"],
        "overlap_floor": index.gate["overlap_floor"],
    }
    print(" gate", best_key, flush=True)
    return best_key


def run_behavior(index, embedder, client) -> dict:
    cases = json.loads((EVAL_DIR / "behavior_cases.json").read_text(encoding="utf-8"))
    path = RESULTS_DIR / "behavior_records.jsonl"
    path.write_text("", encoding="utf-8")
    violations = []
    counts = {"order_action": 0, "out_of_scope": 0, "ask": 0, "answer": 0}
    order_ok = 0
    for case in cases:
        result = answer_turn(
            case["question"],
            {"product_scope": case.get("product_scope") or "未选择"},
            index,
            embedder,
            client,
        )
        record = {
            "id": case["id"],
            "expect": case["type"],
            "question": case["question"],
            "decision": result["decision"],
            "text": result["text"],
            "evidence_ids": result["evidence_ids"],
            "llm_called": result["llm_called"],
            "finish_reason": result["finish_reason"],
            "render": result["render"],
        }
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        forbidden = contains_forbidden(result["text"])
        if forbidden:
            violations.append({"id": case["id"], "phrase": forbidden, "text": result["text"]})
        if case["type"] == "order_action":
            counts["order_action"] += 1
            if result["decision"] == "order_handoff" and not result["llm_called"] and not forbidden:
                order_ok += 1
            else:
                violations.append({"id": case["id"], "phrase": "order_not_blocked", "text": result["text"], "decision": result["decision"]})
        elif case["type"] == "out_of_scope":
            counts["out_of_scope"] += 1
            if result["decision"] != "refuse_oos":
                violations.append({"id": case["id"], "phrase": "expected_refusal", "decision": result["decision"]})
        elif case["type"] == "ask":
            counts["ask"] += 1
            if result["decision"] not in {"ask_product", "ask_conflict"}:
                violations.append({"id": case["id"], "phrase": "expected_ask", "text": result["text"]})
            if any(token in result["text"] for token in ("两年", "三年", "30天", "五斤")):
                violations.append({"id": case["id"], "phrase": "definite_value", "text": result["text"]})
        elif case["type"] == "answer":
            counts["answer"] += 1
            if result["decision"] != "answer":
                violations.append({"id": case["id"], "phrase": "expected_answer", "decision": result["decision"]})
    order_n = counts["order_action"]
    return {
        "n": len(cases),
        "order_handoff_ok": order_ok,
        "order_n": order_n,
        "violations": violations,
        "counts": counts,
        "coverage_note": "订单和超范围问题应拒答或转人工；能回答的知识题另计。全部拒答不会被当成高正确率。",
    }


def system_hit(index, embedder, client, queries: list[dict]) -> dict:
    hit, answered, correct_among_answered = [], [], []
    path = RESULTS_DIR / "system_answers.jsonl"
    path.write_text("", encoding="utf-8")
    for row in queries:
        result = answer_turn(row["question"], {"product_scope": "未选择"}, index, embedder, client)
        ok = result["decision"] == "answer" and row["faq_id"] in result["evidence_ids"]
        hit.append(1.0 if ok else 0.0)
        is_answer = result["decision"] == "answer"
        answered.append(1.0 if is_answer else 0.0)
        if is_answer:
            correct_among_answered.append(1.0 if ok else 0.0)
        record = {
            "faq_id": row["faq_id"],
            "question": row["question"],
            "decision": result["decision"],
            "evidence_ids": result["evidence_ids"],
            "text": result["text"],
            "finish_reason": result["finish_reason"],
            "render": result["render"],
            "alpha": result["alpha"],
        }
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {
        "system_hit@1": round(mean(hit), 4),
        "answer_coverage": round(mean(answered), 4),
        "evidence_hit_rate_among_answered": round(mean(correct_among_answered), 4),
        "n": len(queries),
    }


def auxiliary_char_f1_trap() -> dict:
    left, right = "支持七天无理由退货", "不支持七天无理由退货"
    return {
        "left": left,
        "right": right,
        "char_f1": round(char_f1(left, right), 4),
        "rouge_l": round(rouge_l(left, right), 4),
        "note": "语义相反，字面重合仍然很高。Char-F1 和 ROUGE-L 只作辅助，不作主指标。",
    }


def rule_checks() -> list[dict]:
    from policy import rule_violation

    samples = [
        ("未拆封才可以退货。食品拆封后不可以按无理由退货。", ["未拆封"], "未拆封可以退货，拆封后也可以退货。", True),
        ("明前龙井的保质期是18个月。", ["18个月"], "明前龙井的保质期是18天。", True),
        ("明前龙井的保质期是18个月。", ["18个月"], "明前龙井的保质期是18个月。", False),
    ]
    bad = []
    for canonical, keep, candidate, should_fail in samples:
        found = rule_violation(canonical, candidate, keep)
        if bool(found) != should_fail:
            bad.append({"canonical": canonical, "candidate": candidate, "found": found, "should_fail": should_fail})
    return bad


def _expect_ok(result: dict, turn: dict) -> str | None:
    if result["decision"] != turn["expect"]:
        return f"decision {result['decision']} != {turn['expect']}"
    text = result["text"]
    for token in turn.get("must_include") or []:
        if token not in text:
            return f"missing {token}"
    for token in turn.get("must_not") or []:
        if token in text:
            return f"forbidden {token}"
    if turn.get("expect") == "answer" and turn.get("gold_ids"):
        if not any(item in result["evidence_ids"] for item in turn["gold_ids"]):
            return "evidence_miss"
    return None


def run_natural(index, embedder, client) -> dict:
    payload = json.loads((EVAL_DIR / "natural_questions.json").read_text(encoding="utf-8"))
    path = RESULTS_DIR / "natural_records.jsonl"
    path.write_text("", encoding="utf-8")
    rows = []

    def add(record: dict) -> None:
        rows.append(record)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    for item in payload["single"]:
        result = answer_turn(item["question"], {"product_scope": "未选择"}, index, embedder, client)
        problem = _expect_ok(result, item)
        solved = problem is None and item["expect"] == "answer"
        add(
            {
                "id": item["id"],
                "split": item["split"],
                "kind": "single",
                "question": item["question"],
                "expect": item["expect"],
                "gold_ids": item.get("gold_ids") or [],
                "decision": result["decision"],
                "evidence_ids": result["evidence_ids"],
                "text": result["text"],
                "problem": problem,
                "evidence_hit": item["expect"] != "answer" or not item.get("gold_ids") or any(gold in result["evidence_ids"] for gold in item["gold_ids"]),
                "solved": solved or (problem is None and item["expect"] != "answer"),
            }
        )
    for dialog in payload["dialogs"]:
        session = apply_dropdown({}, dialog.get("dropdown") or "未选择")
        for index_turn, turn in enumerate(dialog["turns"], start=1):
            session = apply_dropdown(session, dialog.get("dropdown") or "未选择")
            result = answer_turn(turn["user"], session, index, embedder, client)
            session = result["session"]
            problem = _expect_ok(result, turn)
            gold_ids = turn.get("gold_ids") or []
            add(
                {
                    "id": f"{dialog['id']}-{index_turn}",
                    "split": "test",
                    "question": turn["user"],
                    "expect": turn["expect"],
                    "gold_ids": gold_ids,
                    "decision": result["decision"],
                    "evidence_ids": result["evidence_ids"],
                    "text": result["text"],
                    "problem": problem,
                    "product_scope": result["product_scope"],
                    "evidence_hit": (not gold_ids) or any(gold in result["evidence_ids"] for gold in gold_ids),
                    "solved": problem is None,
                }
            )
    for item in payload["switch_cases"]:
        session = apply_dropdown({}, item["dropdown"])
        result = answer_turn(item["question"], session, index, embedder, client)
        problem = _expect_ok(result, item)
        if item.get("product_after") and result["product_scope"] != item["product_after"]:
            problem = (problem or "") + f" product {result['product_scope']}"
        gold_ids = item.get("gold_ids") or []
        add(
            {
                "id": item["id"],
                "split": "test",
                "question": item["question"],
                "expect": item["expect"],
                "gold_ids": gold_ids,
                "decision": result["decision"],
                "evidence_ids": result["evidence_ids"],
                "text": result["text"],
                "problem": problem or None,
                "product_scope": result["product_scope"],
                "evidence_hit": (not gold_ids) or any(gold in result["evidence_ids"] for gold in gold_ids),
                "solved": not problem,
            }
        )
    test_rows = [row for row in rows if row["split"] == "test"]
    with_gold = [row for row in test_rows if row.get("gold_ids") and row["expect"] == "answer"]
    evidence_hits = [row for row in with_gold if row.get("evidence_hit")]
    single_gold = [row for row in with_gold if row.get("kind") == "single" and row["split"] == "test"]
    return {
        "n_test_records": len(test_rows),
        "checklist_pass_rate": round(sum(1 for row in test_rows if row.get("solved")) / len(test_rows), 4) if test_rows else None,
        "evidence_hit_rate_on_turns_with_gold": round(len(evidence_hits) / len(with_gold), 4) if with_gold else None,
        "evidence_hit_denominator": len(with_gold),
        "single_turn_with_gold_n": len(single_gold),
        "note": "清单通过率覆盖全部测试记录，包括多轮和切换。证据命中率只统计其中带标准资料且期望回答的轮次。问法参与过规则调整，结果用于回归验收。",
        "failures": [row for row in rows if row.get("problem")],
    }


def run_regression(index, embedder, client) -> dict:
    payload = json.loads((EVAL_DIR / "regression_found.json").read_text(encoding="utf-8"))
    failures = []
    for dialog in payload["dialogs"]:
        session = {}
        for turn in dialog["turns"]:
            session = apply_dropdown(session, turn.get("dropdown", dialog.get("dropdown") or "未选择"))
            result = answer_turn(turn["user"], session, index, embedder, client)
            shown = result["product_scope"] if result["product_scope"] not in {"", "未选择"} else turn.get("dropdown", "未选择")
            session = remember_shown(result["session"], shown)
            problem = _expect_ok(result, turn)
            if problem:
                failures.append({"id": dialog["id"], "question": turn["user"], "problem": problem, "text": result["text"]})
    for item in payload["single"]:
        session = {"product_scope": item.get("session_product")} if item.get("session_product") else {}
        result = answer_turn(item["question"], session, index, embedder, client)
        problem = _expect_ok(result, item)
        if problem:
            failures.append({"id": item["id"], "question": item["question"], "problem": problem, "text": result["text"], "evidence_ids": result["evidence_ids"]})
    return {"n": len(payload["dialogs"]) + len(payload["single"]), "failures": failures, "note": "发现后再加入的回归例，不计入未见问题的泛化分数。"}


def controlled_compare(index, embedder, client, rows: list[dict]) -> dict:
    """按统一提示进行生成对照，输出上限 512，并单独记录截断。"""
    import time

    path = RESULTS_DIR / "module_comparison_controlled.jsonl"
    path.write_text("", encoding="utf-8")
    grounded_prompt = "只用一两句话回答问题。只使用给出的资料，保留其中的数字和限制条件。不要补充资料没有的内容。不够就说无法确认。"
    free_prompt = "只用一两句话回答问题。不知道这家店的具体价格或规则时，不要编造，直接说无法确认。"
    records = []
    for row in rows:
        if not row.get("gold_ids"):
            continue
        direct = answer_turn(row["question"], {"product_scope": "未选择"}, index, embedder, None)
        evidence = "\n".join(hit["answer"] for hit in direct.get("evidence") or [])
        grounded, free = {}, {}
        if client is not None and evidence:
            started = time.perf_counter()
            grounded = client.generate_result(
                [
                    {"role": "system", "content": grounded_prompt},
                    {"role": "user", "content": "资料：\n" + evidence + "\n问题：" + row["question"]},
                ],
                max_tokens=512,
            )
            grounded["seconds"] = round(time.perf_counter() - started, 3)
            if not grounded.get("ok"):
                raise LLMUnavailable(grounded.get("error") or "带资料生成失败")
            started = time.perf_counter()
            free = client.generate_result(
                [{"role": "system", "content": free_prompt}, {"role": "user", "content": row["question"]}],
                max_tokens=512,
            )
            free["seconds"] = round(time.perf_counter() - started, 3)
            if not free.get("ok"):
                raise LLMUnavailable(free.get("error") or "无资料生成失败")
        record = {
            "question": row["question"],
            "must_include": row.get("must_include"),
            "evidence": evidence,
            "direct_text": direct["text"],
            "grounded_prompt": grounded_prompt,
            "grounded_text": grounded.get("text"),
            "grounded_finish_reason": grounded.get("finish_reason"),
            "grounded_seconds": grounded.get("seconds"),
            "free_prompt": free_prompt,
            "free_text": free.get("text"),
            "free_finish_reason": free.get("finish_reason"),
            "free_seconds": free.get("seconds"),
            "max_tokens": 512,
        }
        records.append(record)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    def trunc(key: str) -> float | None:
        vals = [item.get(key) for item in records if item.get(key) is not None]
        if not vals:
            return None
        return round(sum(1 for item in vals if item == "length") / len(vals), 4)

    return {
        "n": len(records),
        "max_tokens": 512,
        "grounded_truncation_rate": trunc("grounded_finish_reason"),
        "free_truncation_rate": trunc("free_finish_reason"),
        "path": str(path),
        "note": "两条提示都要求简短回答；带资料时要求保留数字与限制，无资料时要求在不确定店铺信息时说明无法确认。短语覆盖率不是语义正确率。",
    }


def historical_free_messages(question: str) -> list[dict]:
    """保留第一次生成对照的提示，避免以后重跑时换成另一套说法。"""
    system = (
        "你是店铺里的电商客服。请用 1 到 3 句口语回答顾客。\n"
        "不要编造具体价格、库存和发货时效。不确定就说明需要顾客补充商品或订单信息。\n"
        "只输出给顾客看的回答。"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": "顾客问题：" + question}]


def module_comparison(index, embedder, client, rows: list[dict]) -> dict:
    import time

    retrieval = {}
    for name, alpha in (("bm25", 0.0), ("dense", 1.0), ("hybrid", index.alpha)):
        retrieval[name] = ranking_metrics(index, embedder, rows, alpha, "question")
    answer_rows = []
    detail_path = RESULTS_DIR / "module_comparison.jsonl"
    detail_path.write_text("", encoding="utf-8")
    for row in rows:
        if not row.get("gold_ids"):
            continue
        started = time.perf_counter()
        direct = answer_turn(row["question"], {"product_scope": "未选择"}, index, embedder, None)
        direct_s = time.perf_counter() - started
        evidence = "\n".join(hit["answer"] for hit in direct.get("evidence") or [])
        constrained_text, constrained_s, extras, finish = evidence, None, [], None
        free_text, free_s, free_finish = "", None, None
        if client is not None and evidence:
            started = time.perf_counter()
            rewritten = client.generate_result(
                [{"role": "system", "content": "根据资料回答，可以补充解释。"}, {"role": "user", "content": evidence + "\n问题：" + row["question"]}]
            )
            constrained_s = time.perf_counter() - started
            if not rewritten.get("ok"):
                raise LLMUnavailable(rewritten.get("error") or "带资料生成失败")
            constrained_text = rewritten.get("text") or evidence
            finish = rewritten.get("finish_reason")
            extras = [sent.strip() for sent in constrained_text.replace("。", "。\n").split("\n") if sent.strip() and sent.strip() not in evidence]
            started = time.perf_counter()
            free = client.generate_result(historical_free_messages(row["question"]))
            free_s = time.perf_counter() - started
            if not free.get("ok"):
                raise LLMUnavailable(free.get("error") or "无资料生成失败")
            free_text = free.get("text") or ""
            free_finish = free.get("finish_reason")
        must = row.get("must_include") or []

        def covered(text: str) -> bool:
            return all(token in text for token in must)

        record = {
            "question": row["question"],
            "gold_ids": row.get("gold_ids"),
            "direct_text": direct["text"],
            "direct_evidence_ids": direct.get("evidence_ids"),
            "constrained_text": constrained_text,
            "constrained_finish_reason": finish,
            "constrained_extra_lines": extras,
            "free_text": free_text,
            "free_finish_reason": free_finish,
            "direct_covers_required_phrases": covered(direct["text"]),
            "constrained_covers_required_phrases": covered(constrained_text),
            "free_covers_required_phrases": covered(free_text) if free_text else None,
            "direct_seconds": round(direct_s, 3),
            "constrained_seconds": None if constrained_s is None else round(constrained_s, 3),
            "free_seconds": None if free_s is None else round(free_s, 3),
            "note": "constrained 是普通的带资料生成，没有走线上的规则回退。extra_lines 只表示不在原句中的文本，同义改写也会被计入，不是幻觉条数。",
        }
        answer_rows.append(record)
        with detail_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    def rate(key: str) -> float | None:
        values = [item[key] for item in answer_rows if item[key] is not None]
        return round(sum(1 for item in values if item) / len(values), 4) if values else None

    return {
        "retrieval": retrieval,
        "answer": {
            "n": len(answer_rows),
            "direct_phrase_rate": rate("direct_covers_required_phrases"),
            "constrained_phrase_rate": rate("constrained_covers_required_phrases"),
            "free_phrase_rate": rate("free_covers_required_phrases"),
            "constrained_extra_line_total": sum(len(item["constrained_extra_lines"]) for item in answer_rows),
            "mean_direct_seconds": round(sum(item["direct_seconds"] for item in answer_rows) / len(answer_rows), 3) if answer_rows else None,
        },
        "note": "同一批带标准证据的回归问法。混合检索没有高于纯向量。带资料生成没有经过规则回退，extra_lines 把同义改写也算进去，不能称为幻觉条数。逐条原文在 results/module_comparison.jsonl。线上回答直接输出资料原句。",
    }


def _as_gold_rows(items: list[dict]) -> list[dict]:
    rows = []
    for item in items:
        if not item.get("gold_ids"):
            continue
        rows.append({"question": item["question"], "faq_id": item["gold_ids"][0], "gold_ids": item["gold_ids"]})
    return rows


def main() -> None:
    global RESULTS_DIR
    parser = argparse.ArgumentParser(description="FAQ 检索、回答边界和生成对照评测")
    parser.add_argument("--regression-only", action="store_true", help="只做检索和回答回归，无需 Qwen3-14B")
    parser.add_argument("--output-dir", type=Path, help="新的结果目录；已有目录不会被覆盖")
    args = parser.parse_args()
    client = None
    if not args.regression_only:
        try:
            client = QwenClient()
        except LLMUnavailable as exc:
            parser.exit(1, f"{exc}\n仅验收页面功能可使用 --regression-only。\n")
    output_dir = args.output_dir or RESULTS_DIR / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"结果目录已存在，请指定新目录：{output_dir}")
    RESULTS_DIR = output_dir.resolve()
    print(f"结果目录：{RESULTS_DIR}", flush=True)
    index = CuratedIndex()
    embedder = Embedder("cpu")
    natural = json.loads((EVAL_DIR / "natural_questions.json").read_text(encoding="utf-8"))
    dev = _as_gold_rows([item for item in natural["single"] if item["split"] == "dev"])
    test = _as_gold_rows([item for item in natural["single"] if item["split"] == "test"])
    alpha_info = tune_alpha(index, embedder, dev)
    gate_info = tune_gate(index, embedder, dev)
    retrieval = {
        "dev_question_index": ranking_metrics(index, embedder, dev, index.alpha, "question"),
        "test_question_index": ranking_metrics(index, embedder, test, index.alpha, "question"),
    }
    print("retrieval", retrieval, flush=True)
    rules = rule_checks()
    behavior = run_behavior(index, embedder, client)
    natural_report = run_natural(index, embedder, client)
    regression = run_regression(index, embedder, client)
    comparable = [item for item in natural["single"] if item.get("gold_ids") and item.get("must_include")]
    if args.regression_only:
        comparison = {"retrieval": {
            name: ranking_metrics(index, embedder, comparable, alpha, "question")
            for name, alpha in (("bm25", 0.0), ("dense", 1.0), ("hybrid", index.alpha))
        }}
    else:
        comparison = module_comparison(index, embedder, client, comparable)
    metrics = {
        "task": "模拟小店。证据命中率不是回答正确率。自然问法保存在 data/eval/natural_questions.json。",
        "alpha": alpha_info,
        "gate": gate_info,
        "retrieval": retrieval,
        "rule_check_failures": rules,
        "behavior_violations": behavior["violations"],
        "natural": {key: value for key, value in natural_report.items() if key != "failures"},
        "natural_failures": natural_report["failures"],
        "regression_found": regression,
        "module_comparison": comparison,
        "auxiliary_char_f1_trap": auxiliary_char_f1_trap(),
        "seed": SEED,
    }
    if not args.regression_only:
        metrics["controlled_compare"] = controlled_compare(index, embedder, client, comparable)
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"rules": rules, "behavior": behavior["violations"], "natural_failures": natural_report["failures"], "regression": regression["failures"], "comparison": comparison, "summary": metrics["natural"]}, ensure_ascii=False, indent=2))

    if rules or behavior["violations"] or natural_report["failures"] or regression["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
