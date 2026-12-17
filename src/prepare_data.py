"""把魔搭电商客服单轮对话整理成 FAQ 条目。

原始记录是 messages：system（数据集作者加的统一提示）+ user + assistant。
这里丢掉 system，只保留顾客问题和客服回答。
"""

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import DATASET_ID, DATASET_LICENSE, DATASET_NAME, DATASET_URL, MAX_TRAIN, PROCESSED_DIR, RAW_DIR, RAW_FILES, SAMPLE_DIR, SEED
from textutil import categorize, is_ack, normalize


def read_split(split: str) -> list[dict]:
    path = RAW_DIR / RAW_FILES[split]
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle):
            messages = json.loads(line)["messages"]
            question = answer = ""
            for message in messages:
                if message["role"] == "user":
                    question = normalize(message["content"])
                elif message["role"] == "assistant":
                    answer = normalize(message["content"])
            rows.append(
                {
                    "question": question,
                    "answer": answer,
                    "category": categorize(question, answer),
                    "source_line": line_no,
                }
            )
    return rows


def keep(row: dict) -> bool:
    question, answer = row["question"], row["answer"]
    if len(question) < 4 or len(answer) < 4:
        return False
    if is_ack(question) or is_ack(answer):
        return False
    if question == answer:
        return False
    return True


def dedupe(rows: list[dict]) -> list[dict]:
    best: dict[str, dict] = {}
    for row in rows:
        current = best.get(row["question"])
        if current is None or len(row["answer"]) > len(current["answer"]):
            best[row["question"]] = row
    return list(best.values())


def subsample(rows: list[dict], limit: int, seed: int) -> list[dict]:
    if len(rows) <= limit:
        return rows
    rng = random.Random(seed)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["category"]].append(row)
    names = list(grouped)
    raw = {name: len(grouped[name]) / len(rows) * limit for name in names}
    alloc = {name: min(len(grouped[name]), int(raw[name])) for name in names}
    leftover = limit - sum(alloc.values())
    order = sorted(names, key=lambda name: raw[name] - alloc[name], reverse=True)
    while leftover > 0:
        progressed = False
        for name in order:
            if leftover <= 0:
                break
            if alloc[name] < len(grouped[name]):
                alloc[name] += 1
                leftover -= 1
                progressed = True
        if not progressed:
            break
    chosen = []
    for name in names:
        pool = grouped[name][:]
        rng.shuffle(pool)
        chosen.extend(pool[: alloc[name]])
    rng.shuffle(chosen)
    return chosen


def assign_ids(split: str, rows: list[dict]) -> list[dict]:
    output = []
    for index, row in enumerate(rows):
        item = dict(row)
        item["id"] = f"{split}-{index:06d}"
        item["split"] = split
        output.append(item)
    return output


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def pick_examples(test_rows: list[dict]) -> list[dict]:
    wanted = ["物流发货", "价格优惠", "退换售后", "尺码规格", "库存订单", "其他"]
    picked = []
    used = set()
    for category in wanted:
        for row in test_rows:
            if row["category"] == category and row["id"] not in used and len(row["question"]) >= 6:
                picked.append({"question": row["question"], "category": category})
                used.add(row["id"])
                break
    for row in test_rows:
        if len(picked) >= 8:
            break
        if row["id"] not in used and len(row["question"]) >= 8:
            picked.append({"question": row["question"], "category": row["category"]})
            used.add(row["id"])
    return picked


def main() -> None:
    raw = {split: read_split(split) for split in ("train", "dev", "test")}
    filtered = {split: dedupe([row for row in rows if keep(row)]) for split, rows in raw.items()}
    holdout = {row["question"] for row in filtered["dev"] + filtered["test"]}
    train_clean = [row for row in filtered["train"] if row["question"] not in holdout]
    train_rows = assign_ids("train", subsample(train_clean, MAX_TRAIN, SEED))
    dev_rows = assign_ids("dev", filtered["dev"])
    test_rows = assign_ids("test", filtered["test"])

    write_jsonl(PROCESSED_DIR / "train.jsonl", train_rows)
    write_jsonl(PROCESSED_DIR / "dev.jsonl", dev_rows)
    write_jsonl(PROCESSED_DIR / "test.jsonl", test_rows)
    examples = pick_examples(test_rows)
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    (SAMPLE_DIR / "demo_examples.json").write_text(
        json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    def pack(rows: list[dict]) -> dict:
        return {"count": len(rows), "categories": dict(Counter(row["category"] for row in rows))}

    stats = {
        "dataset_id": DATASET_ID,
        "dataset_name": DATASET_NAME,
        "dataset_url": DATASET_URL,
        "license": DATASET_LICENSE,
        "note": "公开电商客服单轮问答，数据卡片没有标注为淘宝官方语料。不是 COLING 2018 的 Taobao ECD。",
        "raw_count": {split: len(rows) for split, rows in raw.items()},
        "filtered_count": {split: len(rows) for split, rows in filtered.items()},
        "train_after_removing_holdout_questions": len(train_clean),
        "max_train": MAX_TRAIN,
        "seed": SEED,
        "train": pack(train_rows),
        "dev": pack(dev_rows),
        "test": pack(test_rows),
        "filter": "去掉过短、纯寒暄、问句和答句完全相同的样本；问句完全相同只留最长回答；训练集删掉与验证/测试问句相同的条目。",
    }
    (PROCESSED_DIR / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
