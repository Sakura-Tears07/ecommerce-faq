# 简易购物自动问答（电商客服 FAQ）

初版演示：顾客提问后，先从历史客服问答里检索，再由 **Qwen3-14B（四卡张量并行）** 组织成回答。

## 数据集是什么

用的是魔搭公开数据集，**不是淘宝官方语料**。

| 项 | 内容 |
| --- | --- |
| 名称 | 电商客服_单轮对话 |
| ID | `modelscope_mp_677764216/E_commerce_Customer_Service` |
| 地址 | https://www.modelscope.cn/datasets/modelscope_mp_677764216/E_commerce_Customer_Service |
| 许可 | Apache License 2.0 |
| 划分 | `train_clean_v2_small.jsonl` 226600 条，`dev_clean_v2.jsonl` 16205 条，`test_clean_v2.jsonl` 3320 条 |
| 字段 | `messages`：统一的 system 提示 + 一条顾客问题 + 一条客服回答 |

语料是中文电商售前/售后口语，常见内容是发货、快递、议价、退换。训练集里出现「淘宝」699 次（约 0.3%）、「天猫」193 次，数据卡片没有写明来自淘宝。

淘宝官方公开语料是 Zhang 等人 COLING 2018 的 E-commerce Dialogue Corpus（ECD），全集在 Google Drive。这份初版没有用 ECD。

预处理：

- 丢掉 system 提示，只留问题和回答。
- 去掉过短、纯寒暄（如「你好」「好的呢」）、问句和答句完全相同的样本。
- 问句完全相同只保留最长回答。
- 训练集删掉与验证集、测试集问句完全相同的条目，避免检索时直接命中原句。
- 过滤后训练集约 6.0 万条，按类别抽样 **50000** 条做知识库（种子 42）。验证集 9472 条，测试集 2135 条。
- 类别按关键词归到：物流发货、价格优惠、退换售后、尺码规格、库存订单、其他。很多对话缺少上文，所以「其他」最多。

## 模型

```text
顾客问题
  ├─ Qwen3-Embedding-0.6B（查询向量，CPU）
  ├─ 字 / 二字 BM25
  └─ 混合分数 = 0.8 * 向量 + 0.2 * BM25
        │
        ▼
   Top-k 历史问答
        │
        ▼
   Qwen3-14B（sglang，4 卡张量并行，关闭思考模式）
        │
        ▼
   给顾客的短回答
```

- 生成模型：`/data/model/Qwen3-14B`，bfloat16，张量并行 4，上下文 4096。
- 检索模型：`/data/model/Qwen3-Embedding-0.6B`，左侧 padding，末 token 池化后 L2 归一化。查询侧加英文任务说明，文档侧不加。
- 混合权重在验证集 1000 条上按 Char-F1@1 网格搜索，选中 **0.8**。
- 四张 RTX 5090 上，FlashInfer 认不出 sm_120，所以注意力用 Triton，采样用 PyTorch，并关掉 CUDA Graph。JIT 需要 CUDA 13.3 的 nvcc（环境内 `nvidia/cu13`），系统自带的 CUDA 12.0 nvcc 不支持 `compute_120f`。

生成时要求模型只根据检索到的历史问答回答，不编造价格、库存和发货承诺。

## 怎么跑

环境复用本机 `sglang_pc`（已有 PyTorch 和 Transformers），项目虚拟环境只补了 Gradio、Matplotlib、SciPy：

```bash
cd school/Deeplearning/BIG/ecommerce-faq
bash scripts/download_data.sh          # 原始数据已在 data/raw 时可跳过
.venv/bin/python src/prepare_data.py
.venv/bin/python src/build_index.py    # 用一张卡编码，约 1 分钟
.venv/bin/python src/evaluate.py --stage retrieval
bash scripts/serve_qwen3_14b.sh        # 四卡常驻，端口 30000
.venv/bin/python src/evaluate.py --stage generate --gen-samples 40
.venv/bin/python app.py                # http://127.0.0.1:7860
```

演示页要等 30000 端口上的模型起来。检索索引在 `data/index/`，不进 git。

## 实验结果

硬件：4 × NVIDIA RTX 5090（每卡 32GB）。服务起来后四卡各占用约 27GB（含 KV cache 预留）。

测试集 2135 条。10 选 1 是「正确回答 + 9 条随机回答」：

| 方法 | 10 选 1 Recall@1 | 10 选 1 MRR | 全库答案 Recall@1 | 知识库 Char-F1@1 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.424 | 0.593 | 0.046 | 0.180 |
| 向量检索 | 0.469 | 0.618 | 0.052 | 0.176 |
| 混合（α=0.8） | **0.488** | **0.634** | **0.059** | **0.186** |

全库 2135 选 1 很低，因为回答都很短，而且很多问句离开上文就指代不清。10 选 1 里混合检索稳定高于 BM25 和纯向量。

生成对比抽了 40 条测试问句，和标准回答算字级重合。重合分偏低，改写得更通顺时分数不一定更高：

| 方法 | Char-F1 | ROUGE-L |
| --- | ---: | ---: |
| 不检索，Qwen3-14B 直接答 | 0.113 | 0.092 |
| 直接返回检索 Top1 | 0.162 | 0.140 |
| 检索后由 Qwen3-14B 生成 | 0.161 | 0.132 |

直接生成更容易编造快递和价格。检索把回答拉回历史说法。例如「取消重新加双袜子重新拍你说不用」：

- 标准回答：没有付款的情况下
- 不检索：请提供订单号，我帮您核实
- 检索后：不用取消订单，直接在原订单里加双袜子就可以了

图在 `results/candidate_ranking.png`、`results/kb_retrieval.png`、`results/closed_set_retrieval.png`、`results/generation.png`、`results/categories.png`。

## 这版还没做的

- 没有微调 14B。下一步可以对回答风格做 LoRA，或把短对话整理成更干净的 FAQ。
- 字面重合分不适合评价「改写后的客服口吻」，报告里需要配合人工例子。
- 作业还要一段 10 秒到 2 分钟的本人操作视频。演示页起来后，对着页面提问并录屏即可。
