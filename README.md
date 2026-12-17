# 基于预训练语义表示与混合检索的电商 FAQ 自动应答系统

李浩然，学号 PB24000199。课程：深度学习实践。

模拟小店「山里杂货」根据商品资料回答规格、保存、冲泡和退货问题，回答使用资料原句。订单进度和改地址转到订单详情或人工。资料里没有的属性会说明无法确认。

语义检索使用 Qwen3-Embedding-0.6B，字面检索使用自写的字符 BM25。本次使用预训练权重，没有微调。Qwen3-14B 只用于生成对照。

## 数据

公开语料是魔搭 [电商客服_单轮对话](https://www.modelscope.cn/datasets/modelscope_mp_677764216/E_commerce_Customer_Service)，许可证 Apache-2.0。它用于清洗和早期检索。

页面使用 `data/curated/shop.json`：5 个商品、21 条为演示编写的资料。

检索参数在 `config/retrieval.json`：混合权重 α=0.6，余弦门槛 0.42，字面重合门槛 0.55。

## 最小演示

编码在 CPU 上完成，不需要 14B 和公开语料。`requirements.txt` 列出 numpy、scipy、gradio、matplotlib。torch 和 transformers 使用本机已有环境：conda `sglang_pc` 中为 torch 2.11.0+cu130、transformers 5.12.1。项目 `.venv` 另装 gradio 6.33.1、scipy 1.17.1、matplotlib 3.11.2、numpy 2.3.5。

```bash
.venv/bin/python src/build_shop.py
FAQ_EMB_DEVICE=cpu .venv/bin/python src/build_curated_index.py
FAQ_EMB_DEVICE=cpu .venv/bin/python app.py
```

页面地址是 http://127.0.0.1:7860 。构建索引会编码这 21 条资料，权重和门槛读取配置文件。

## 完整实验

需要公开语料和本机的 Qwen3-14B。下面的命令会重新生成对照记录。

```bash
bash scripts/download_data.sh
.venv/bin/python src/prepare_data.py
bash scripts/serve_qwen3_14b.sh
FAQ_EMB_DEVICE=cpu .venv/bin/python src/evaluate_v2.py
.venv/bin/python src/plot_final.py
```

## 结果

问法在调整系统时使用过，下面的数字是这批问法上的回归结果。原有记录 19 条，其中 12 条回答轮次标了标准资料，9 条是单轮问题，后来补充 18 条。

17 条问法上，BM25 / 纯向量 / 混合的 Hit@1 是 0.8824 / 1.00 / 1.00。纯向量和混合结果相同。

短语覆盖看回答里有没有预先写好的短语。直接输出原句是 17/17。生成上限 160 token 时，带资料为 13/17，不给资料为 2/17，带资料的 11/17 条在长度上限处结束。上限改为 512 token 后，带资料仍是 13/17，不给资料是 3/17，输出都正常结束。2026-12-17 看过受控实验里 17 条带资料回答：都答到了问题，12 条保留了所问事项的限制，1 条把「不能保证」写成了「不能」。

报告、演示 MP4 和预览 GIF 在仓库根目录，文件名是「PB24000199_李浩然_基于预训练语义表示与混合检索的电商FAQ自动应答系统」。仓库地址：<https://github.com/Sakura-Tears07/ecommerce-faq>。
