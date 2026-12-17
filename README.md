# 基于预训练语义表示与混合检索的电商 FAQ 自动应答系统

李浩然，学号 PB24000199。课程：深度学习实践。

模拟小店「山里杂货」用资料原句回答商品问题。查订单、改地址没有接口，固定转去订单详情或人工。资料里没有的属性会说明无法确认，不用另一项属性来答。

线上回答不调用、也不探测 Qwen3-14B。深度学习部分是 Qwen3-Embedding-0.6B 编码器。BM25 是自己写的字面检索对照。建索引不是训练，没有微调。

## 数据

公开语料是魔搭 [电商客服_单轮对话](https://www.modelscope.cn/datasets/modelscope_mp_677764216/E_commerce_Customer_Service)，Apache-2.0，不是淘宝官方 ECD。它只用于清洗和早期检索实验。

页面事实是 `data/curated/shop.json`：5 个商品、21 条资料，来源字段写明是为演示编写的。

检索参数在 `config/retrieval.json`，受 Git 管理。混合权重 α=0.6，余弦门槛 0.42，字面重合门槛 0.55。最小演示不会因为缺少 `data/index/` 里的参数文件而改用另一套默认值。

## 最小演示

不需要 14B，也不需要公开对话。编码在 CPU 上完成。依赖见 `requirements.txt`：在已经能导入 torch 和 transformers 的环境里安装 numpy、scipy、gradio、matplotlib。本机 conda `sglang_pc` 提供 torch 2.11.0+cu130、transformers 5.12.1；项目 `.venv` 继承它，并安装 gradio 6.33.1、scipy 1.17.1、matplotlib 3.11.2、numpy 2.3.5。

```bash
.venv/bin/python src/build_shop.py
FAQ_EMB_DEVICE=cpu .venv/bin/python src/build_curated_index.py
FAQ_EMB_DEVICE=cpu .venv/bin/python app.py
```

页面是 http://127.0.0.1:7860 。构建索引只编码 21 条资料，不重新选择 α 和门槛。

## 完整实验

需要公开语料和本机的 Qwen3-14B 服务。下面的命令会重写生成对照，已经保存的记录不要随便覆盖。

```bash
bash scripts/download_data.sh
.venv/bin/python src/prepare_data.py
bash scripts/serve_qwen3_14b.sh
FAQ_EMB_DEVICE=cpu .venv/bin/python src/evaluate_v2.py
.venv/bin/python src/plot_final.py
```

## 实验怎么读

问法已经参与过修改，通过断言不是未见问题的泛化。分母分开：原有回归记录 19 条，其中带标准证据的回答轮次 12 条，单轮且有标准证据 9 条，后来加入的回归例 18 条。

同一批 17 条上，BM25 / 纯向量 / 混合的 Hit@1 是 0.8824 / 1.00 / 1.00。纯向量和混合打平。

短语覆盖要分两次实验看。直接回原句是 17/17。历史设定上限 160 token：带资料 13/17，不给资料 2/17，其中带资料有 11/17 条被截断。受控复跑上限 512 token：带资料仍是 13/17，不给资料是 3/17，两条生成路径都正常结束。2026-12-17 的人工重读把「是否答到问题」和「是否保留关键资料」分开：带资料生成 17 条都答到了问题，12 条保留了所问事项的关键信息，1 条把「不能保证」说成了「不能」。不给资料时不知道本店价格，是预期。

报告、演示 MP4 和预览 GIF 都在仓库根目录，文件名是「PB24000199_李浩然_基于预训练语义表示与混合检索的电商FAQ自动应答系统」。代码仓库：<https://github.com/Sakura-Tears07/ecommerce-faq>。早期公开对话检索脚本和旧图已经从这棵树里拿掉，报告正文仍说明那一阶段为什么不能和现在连成提升曲线。
