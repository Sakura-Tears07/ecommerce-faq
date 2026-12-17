"""整理对话语料，供检索实验使用。这份语料不是店铺事实，页面不拿它直接回答。"""

import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    DATASET_ID,
    DATASET_LICENSE,
    DATASET_NAME,
    DATASET_URL,
    MAX_TRAIN,
    PROCESSED_DIR,
    RAW_DIR,
    RAW_FILES,
    SAMPLE_DIR,
    SEED,
)
from textutil import categorize, group_key, has_information, is_ack, normalize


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
                    "source_split": split,
                }
            )
    return rows


def context_status(question: str) -> str:
    if not has_information(question):
        return "needs_context"
    key = group_key(question)
    key = "".join(ch for ch in key if ch not in "这那你我它他她")
    if len(key) < 2:
        return "needs_context"
    return "has_topic"


def keep(row: dict) -> bool:
    if not has_information(row["question"]) or not has_information(row["answer"]):
        return False
    if row["question"] == row["answer"]:
        return False
    return True


def collapse_exact_duplicates(rows: list[dict]) -> list[dict]:
    """完全相同的问句加答句只留一条。问句相同但答句不同的都保留。"""
    seen = set()
    kept = []
    for row in rows:
        key = (row["question"], row["answer"])
        if key in seen:
            continue
        seen.add(key)
        kept.append(row)
    return kept


def assign_ids(split: str, rows: list[dict]) -> list[dict]:
    output = []
    for index, row in enumerate(rows):
        item = dict(row)
        item["id"] = f"{split}-{index:06d}"
        item["split"] = split
        item["context_status"] = context_status(row["question"])
        output.append(item)
    return output


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def resplit(dev: list[dict], test: list[dict]) -> tuple[list[dict], list[dict], int]:
    dev_keys = {group_key(row["question"]) for row in dev}
    test_keys = {group_key(row["question"]) for row in test}
    overlap = len(dev_keys & test_keys)
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in dev + test:
        groups[group_key(row["question"])].append(row)
    new_dev, new_test = [], []
    for key, rows in groups.items():
        bucket = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) % 2
        if bucket == 0:
            new_dev.extend(rows)
        else:
            new_test.extend(rows)
    return new_dev, new_test, overlap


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


def main() -> None:
    raw = {split: read_split(split) for split in ("train", "dev", "test")}
    filtered = {split: collapse_exact_duplicates([row for row in rows if keep(row)]) for split, rows in raw.items()}
    dev_rows, test_rows, overlap_before = resplit(filtered["dev"], filtered["test"])
    holdout = {group_key(row["question"]) for row in dev_rows + test_rows}
    train_rows = [row for row in filtered["train"] if group_key(row["question"]) not in holdout]
    train_rows = subsample(train_rows, MAX_TRAIN, SEED)
    dev_keys = {group_key(row["question"]) for row in dev_rows}
    test_keys = {group_key(row["question"]) for row in test_rows}
    multi_answer = Counter(row["question"] for row in train_rows)
    examples = [
        {"question": "能指定韵达吗", "category": "物流发货"},
        {"question": "可以优惠价么", "category": "价格优惠"},
        {"question": "保质期多久", "category": "尺码规格"},
        {"question": "我的订单已经退款了吗", "category": "退换售后"},
        {"question": "请解释一下量子纠缠", "category": "其他"},
        {"question": "支持七天无理由退货吗", "category": "退换售后"},
    ]
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    (SAMPLE_DIR / "demo_examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")
    write_jsonl(PROCESSED_DIR / "train.jsonl", assign_ids("train", train_rows))
    write_jsonl(PROCESSED_DIR / "dev.jsonl", assign_ids("dev", dev_rows))
    write_jsonl(PROCESSED_DIR / "test.jsonl", assign_ids("test", test_rows))
    probe = {
        "有货吗": has_information("有货吗") and not is_ack("有货吗"),
        "包邮吗": has_information("包邮吗"),
        "不包邮": has_information("不包邮"),
        "可以退": has_information("可以退"),
        "您好好的亲": is_ack("您好好的亲"),
        "嗯嗯好的": is_ack("嗯嗯好的"),
        "好的亲亲": is_ack("好的亲亲"),
        "price_keys_differ": group_key("19.9元") != group_key("199元"),
        "quote_same": group_key("今天发货吗‘") == group_key("今天发货吗"),
    }
    stats = {
        "dataset_id": DATASET_ID,
        "dataset_name": DATASET_NAME,
        "dataset_url": DATASET_URL,
        "license": DATASET_LICENSE,
        "role": "对话检索实验语料。页面回答使用 data/curated/shop.json，不把这里的原话当店铺事实。",
        "raw_count": {split: len(rows) for split, rows in raw.items()},
        "filtered_count": {split: len(rows) for split, rows in filtered.items()},
        "dev_test_group_overlap_before": overlap_before,
        "dev_test_group_overlap_after": len(dev_keys & test_keys),
        "train": len(train_rows),
        "dev": len(dev_rows),
        "test": len(test_rows),
        "train_questions_with_multiple_answers": sum(1 for count in multi_answer.values() if count > 1),
        "probes": probe,
        "filter": "按信息量而不是字数过滤；组合寒暄整句删除；问句和答句都相同才去重；验证/测试按近重复问题组重划分。",
    }
    (PROCESSED_DIR / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
