# 基于预训练语义表示与混合检索的电商 FAQ 自动应答系统

李浩然，学号 PB24000199。课程：深度学习实践。

模拟小店「山里杂货」根据商品资料回答规格、保存、冲泡和退货问题，回答使用资料原句。订单进度和改地址转到订单详情或人工。资料里没有的属性会说明无法确认。

语义检索使用 Qwen3-Embedding-0.6B，字面检索使用自写的字符 BM25。本次使用预训练权重，没有微调。Qwen3-14B 只用于生成对照。

## 数据

公开语料是魔搭 [电商客服_单轮对话](https://www.modelscope.cn/datasets/modelscope_mp_677764216/E_commerce_Customer_Service)，许可证 Apache-2.0。项目保留其清洗、去重和划分流程；页面和下述对照实验使用模拟店铺资料。

页面使用 `data/curated/shop.json`：5 个商品、21 条为演示编写的资料。

检索参数在 `config/retrieval.json`：混合权重 α=0.6，余弦门槛 0.42，字面重合门槛 0.55。

## 最小演示

编码在 CPU 上完成，不需要 14B 和公开语料。使用 Python 3.11，在能导入 torch 和 transformers 的环境中创建虚拟环境：

```bash
python -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
```

本机验证环境为 torch 2.11.0+cu130、transformers 5.12.1。若基础环境没有这两项依赖，先安装适合当前机器的 PyTorch 和 Transformers；CPU 演示无需配置 CUDA。`requirements.txt` 固定了其余四项依赖。

准备 [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) 权重，将 `FAQ_EMB_PATH` 设为本地权重目录。默认路径是 `/data/model/Qwen3-Embedding-0.6B`。然后执行：

```bash
.venv/bin/python src/build_shop.py
FAQ_EMB_DEVICE=cpu .venv/bin/python src/build_curated_index.py
FAQ_EMB_DEVICE=cpu .venv/bin/python app.py
```

页面地址是 http://127.0.0.1:7860 。构建索引会编码这 21 条资料，权重和门槛读取配置文件。

## 实验复现

只检查检索和回答边界时运行：

```bash
.venv/bin/python src/evaluate.py --regression-only
```

完整对照还需要 Qwen3-14B 服务。`scripts/serve_qwen3_14b.sh` 记录本机四卡的启动配置；换机器时需调整模型、环境和 CUDA 路径。服务就绪后运行：

```bash
.venv/bin/python src/evaluate.py
```

每次评测将输出目录打印在终端，默认保存到 `results/runs/` 下的独立目录，不覆盖报告采用的记录。生成输出有变化时，需要重新做人工复核，不能沿用现有的人工统计。`src/plot_final.py` 根据仓库保留的记录生成报告图表。

公开客服语料的清洗可以单独复现：

```bash
bash scripts/download_data.sh
.venv/bin/python src/prepare_data.py
```

## 结果

下面的数字来自参与过规则调整的固定验收问法，只描述这组问法上的结果。基础回归有 19 条测试记录，其中 12 条回答轮次标了标准资料，9 条是单轮问题；另有 18 条补充回归例。这几组计数存在包含关系，不应相加。

检索对照合并了 8 条验证问法和 9 条测试问法。17 条上，BM25 / 纯向量 / 混合的 Hit@1 是 0.8824 / 1.00 / 1.00。纯向量和混合结果相同。

短语覆盖看回答里有没有预先写好的短语。直接输出原句是 17/17。生成上限 160 token 时，带资料为 13/17，不给资料为 2/17，带资料的 11/17 条在长度上限处结束。上限改为 512 token 后，带资料仍是 13/17，不给资料是 3/17，输出都正常结束。2026-12-17 看过受控实验里 17 条带资料回答：都答到了问题，12 条保留了所问事项的限制，1 条把「不能保证」写成了「不能」。

提交材料：[报告 PDF](PB24000199_李浩然_基于预训练语义表示与混合检索的电商FAQ自动应答系统.pdf)、[演示视频 MP4](PB24000199_李浩然_基于预训练语义表示与混合检索的电商FAQ自动应答系统.mp4)（约 52 秒）、[GIF 预览](PB24000199_李浩然_基于预训练语义表示与混合检索的电商FAQ自动应答系统.gif)。文件名均包含学号、姓名和题目。

代码仓库：[ecommerce-faq](https://github.com/Sakura-Tears07/ecommerce-faq)。
