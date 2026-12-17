# 简易购物自动问答（电商客服 FAQ）

模拟小店「山里杂货」：商品规格、保存、冲泡和退货规则能直接回答；查订单、改地址仍然转人工。没有证据时追问或说明缺失，不用别的商品把答案补上。

## 数据

原始语料仍是魔搭 [电商客服_单轮对话](https://www.modelscope.cn/datasets/modelscope_mp_677764216/E_commerce_Customer_Service)，不是淘宝官方 ECD。闲聊只做清洗实验，不直接当商品事实。

页面使用 `data/curated/shop.json`，5 个商品加店铺规则，来源字段写明是**为演示编写的模拟资料**。保质期和价格因此可以查，但不能说成从某一条闲聊里核对过。

清洗已放宽：「怎么保存」「密封避光」「纯棉材质」「可以机洗」算有信息。验证集和测试集的近重复组交集为 0。「19.9」和「199」不会并组。

## 回答规则

页面和评测都走 `answer_turn`。

- 「帮我介绍」「天气热，茶叶怎么保存」是咨询，不是订单，也不是超范围。「我的订单已经退款了吗」「这个订单改成发顺丰」才转人工。
- 下拉框停在「未选择」不会清掉已经记住的商品。另有「清空会话」。话里明确出现另一种商品时会改过去。
- 先按商品范围筛选，再排序。范围内没有这项资料就说明缺失，不会退回其他商品。
- 期限、金额、能不能退，优先用资料原句。规则校验会拦住「拆封后也可以」这种否定翻转，以及「18个月」被说成「18天」。这只是规则，不是已经保证语义一致。

线上回答使用资料原句。Qwen3-14B 只在生成对照里调用，四卡张量并行。检索编码器是 `/data/model/Qwen3-Embedding-0.6B`。建索引不是训练。资料里没有的属性（现货、产地、礼盒）会说明无法确认，不用别的属性来答。「灰枣怎么放」仍按保存回答。「帮我查一下龙井的价格」是商品咨询，「换一下话题」不是订单操作。

索引清单分开记录编码哈希和业务字段哈希，并核对模型路径和任务说明。只改商品范围或条件也会要求重建。

## 两条运行路径

已跑通的环境：conda `sglang_pc` 提供 torch 2.11.0+cu130、transformers 5.12.1、sglang 0.5.16。项目 `.venv` 继承这个环境，另装 gradio 6.33.1、scipy 1.17.1、matplotlib 3.11.2、numpy 2.3.5。`requirements.txt` 只锁定这四项，不再重复安装 torch。

最小演示不需要 14B，也不需要公开对话语料。编码在 CPU 上完成。

```bash
cd /home/lihaoran/school/Deeplearning/BIG/ecommerce-faq
.venv/bin/python src/build_shop.py
FAQ_EMB_DEVICE=cpu .venv/bin/python src/build_curated_index.py
FAQ_EMB_DEVICE=cpu .venv/bin/python app.py
```

页面是 http://127.0.0.1:7860 。每一轮只做检索和原句回答，不探测 14B 是否在线。

完整实验才需要公开语料和 14B：

```bash
bash scripts/download_data.sh
.venv/bin/python src/prepare_data.py
bash scripts/serve_qwen3_14b.sh
FAQ_EMB_DEVICE=cpu .venv/bin/python src/evaluate_v2.py
.venv/bin/python src/plot_final.py
```

`evaluate_v2.py` 会重写 `module_comparison.jsonl` 和受控记录。已经生成的对照不要随便覆盖。

## 实验

三套对象分开看：公开对话只用于清洗和早期检索；21 条模拟资料是当前事实；8 条验证问法、19 条原有回归记录、后来加入的 18 条回归例用于调参和验收。这些问法已经参与过修改，满分不是未见问题的泛化。

| 分母 | 本次断言 |
| --- | --- |
| 原有回归记录 19 条 | 清单检查通过 |
| 其中带标准证据且期望回答的轮次 12 条 | 证据命中 12/12 |
| 单轮且有标准证据 9 条 | Hit@1 为 1.00 |
| 后来加入的回归例 18 条 | 断言失败为空 |

同一批 17 条回归问法：BM25 / 纯向量 / 混合的 Hit@1 是 0.8824 / 1.00 / 1.00，MRR 是 0.9412 / 1.00 / 1.00。纯向量和混合打平。

回答对照不要叫正确率。历史设定上限 160 token，带资料生成 11/17 条被截断，短语覆盖 1.00 / 0.76 / 0.12。受控复跑上限 512，截断率为 0，短语覆盖 1.00 / 0.76 / 0.18。人工查看受控的带资料输出：17 条都答到问题，14 条条件完整，没有新增无依据断言。不给资料时模型不知道本店价格，这是预期。逐条记录在 `results/module_comparison.jsonl`、`results/module_comparison_controlled.jsonl` 和 `results/human_review_controlled.json`。图是 `results/retrieval_compare.png`、`results/answer_compare.png`、`results/regression_denominators.png`。

`results/metrics_v4.json` 这个文件名早于后面的修改，读的时候以其中的说明和 `results/run_stamp.json` 为准。

8 条验证问法上 α=0.6、0.8、1.0 的 Hit@1 都是 1.0，这个小集合分不出它们。「支持」和「不支持」七天无理由的 Char-F1 是 0.947，所以字面重合不作主指标。早期公开对话实验不和这次连成上升曲线。

## 还没做

没有微调，也没有损失曲线。模拟商品只有 5 个。演示视频需要本人录，仓库里没有。报告在 `docs/大作业报告.md`，文件名还要改成「学号+姓名+选题题目」，学号没有写在仓库里。
