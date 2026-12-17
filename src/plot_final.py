"""当前模拟小店实验的三张图。分母写在标题里。"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _mean(rows: list[dict], key: str) -> float:
    vals = [row[key] for row in rows if isinstance(row.get(key), (int, float))]
    return round(sum(vals) / len(vals), 3) if vals else 0.0


def _rate(rows: list[dict], key: str, value: str) -> str:
    vals = [row.get(key) for row in rows if row.get(key) is not None]
    if not vals:
        return "—"
    return f"{sum(item == value for item in vals)}/{len(vals)}"


def main() -> None:
    metrics = json.loads((RESULTS / "metrics_v4.json").read_text(encoding="utf-8"))
    retrieval = metrics["module_comparison"]["retrieval"]
    summary = metrics["natural"]
    found = metrics.get("regression_found") or {}
    review = json.loads((RESULTS / "human_review_controlled.json").read_text(encoding="utf-8"))
    historical = [json.loads(line) for line in (RESULTS / "module_comparison.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    controlled_rows = [json.loads(line) for line in (RESULTS / "module_comparison_controlled.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    figure, axis = plt.subplots(figsize=(7.4, 4.4))
    names = ["BM25", "纯向量", "混合"]
    keys = ["bm25", "dense", "hybrid"]
    hit = [retrieval[key]["hit@1"] for key in keys]
    mrr = [retrieval[key]["mrr"] for key in keys]
    x = np.arange(len(names))
    axis.bar(x - 0.18, hit, 0.36, label="Hit@1")
    axis.bar(x + 0.18, mrr, 0.36, label="MRR")
    axis.set_xticks(x, names)
    axis.set_ylim(0, 1.15)
    axis.set_title("检索对照（n=17，固定回归问法；纯向量与混合打平）")
    axis.legend()
    figure.tight_layout()
    figure.savefig(RESULTS / "retrieval_compare.png", dpi=140)
    plt.close(figure)

    phrase = review["phrase_coverage"]
    grounded_review = review["grounded_summary"]
    table = [
        ["直接回原句", f"{phrase['direct']:.2f}", "不适用", f"{_mean(historical, 'direct_seconds')} 秒", "输出资料原句"],
        ["带资料生成，历史 160 tokens", f"{metrics['module_comparison']['answer']['constrained_phrase_rate']:.2f}", _rate(historical, "constrained_finish_reason", "length"), f"{_mean(historical, 'constrained_seconds')} 秒", "未做这次人工审核"],
        ["带资料生成，受控 512 tokens", f"{phrase['grounded']:.2f}", _rate(controlled_rows, "grounded_finish_reason", "length"), f"{_mean(controlled_rows, 'grounded_seconds')} 秒", f"答到{grounded_review['answers_the_question']}；完整{grounded_review['conditions_complete']}；无依据{grounded_review['new_unsupported_assertion']}"],
        ["不给资料生成，受控 512 tokens", f"{phrase['free']:.2f}", _rate(controlled_rows, "free_finish_reason", "length"), f"{_mean(controlled_rows, 'free_seconds')} 秒", "不知道本店价格时说无法确认，是预期"],
    ]
    figure, axis = plt.subplots(figsize=(13.6, 3.6))
    axis.axis("off")
    axis.set_title("回答方案对照（n=17，固定回归问法）。短语覆盖不是语义正确率", pad=8)
    shown = axis.table(cellText=table, colLabels=["方案", "短语覆盖", "截断", "平均耗时", "人工查看"], loc="center")
    shown.auto_set_font_size(False)
    shown.set_fontsize(10)
    shown.scale(1, 1.7)
    figure.tight_layout()
    figure.savefig(RESULTS / "answer_compare.png", dpi=140)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7.6, 4.2))
    labels = ["原有回归\n记录", "带标准证据的\n回答轮次", "单轮且有\n标准证据", "后来加入的\n回归例"]
    counts = [summary["n_test_records"], summary["evidence_hit_denominator"], summary["single_turn_with_gold_n"], found.get("n", 0)]
    axis.bar(labels, counts, color="#54A24B")
    axis.set_ylabel("条数")
    axis.set_title("回归检查的分母，不是同一次实验的正确率")
    for index, value in enumerate(counts):
        axis.text(index, value + 0.3, str(value), ha="center")
    figure.tight_layout()
    figure.savefig(RESULTS / "regression_denominators.png", dpi=140)
    plt.close(figure)


if __name__ == "__main__":
    main()
