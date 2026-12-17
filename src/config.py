import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
INDEX_DIR = ROOT / "data" / "index"
RESULTS_DIR = ROOT / "results"
SAMPLE_DIR = ROOT / "data" / "samples"

LLM_PATH = os.environ.get("FAQ_LLM_PATH", "/data/model/Qwen3-14B")
EMB_PATH = os.environ.get("FAQ_EMB_PATH", "/data/model/Qwen3-Embedding-0.6B")
EMB_DEVICE = os.environ.get("FAQ_EMB_DEVICE", "cuda:0")
SGLANG_BASE = os.environ.get("FAQ_SGLANG_URL", "http://127.0.0.1:30000/v1")

# 对话语料抽样上限。回答页面不使用这份语料当店铺事实。
MAX_TRAIN = int(os.environ.get("FAQ_MAX_TRAIN", "50000"))
SEED = 42
MAX_LENGTH = 128
BATCH_SIZE = 64
# 页面和评测共用。这是进入冲突判断的候选窗口，不是可信度阈值。
EVIDENCE_WINDOW = 8
ANSWER_VERSION = "v6-attribute"
# 页面回答用模拟小店。检索权重和门槛在 config/retrieval.json，不跟索引文件走。
CURATED_PATH = ROOT / "data" / "curated" / "shop.json"
EVAL_DIR = ROOT / "data" / "eval"
RETRIEVAL_CONFIG = ROOT / "config" / "retrieval.json"

# Qwen3-Embedding 建议查询侧使用英文任务说明。
TASK_INSTRUCTION = (
    "Given a shopper question to an online store, retrieve the FAQ entry that answers the question"
)

DATASET_ID = "modelscope_mp_677764216/E_commerce_Customer_Service"
DATASET_NAME = "电商客服_单轮对话"
DATASET_URL = (
    "https://www.modelscope.cn/datasets/modelscope_mp_677764216/E_commerce_Customer_Service"
)
DATASET_LICENSE = "Apache License 2.0"

RAW_FILES = {
    "train": "train_clean_v2_small.jsonl",
    "dev": "dev_clean_v2.jsonl",
    "test": "test_clean_v2.jsonl",
}
