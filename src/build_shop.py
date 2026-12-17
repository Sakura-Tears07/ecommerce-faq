"""模拟店铺「山里杂货」。数字和规则是为演示编写的，不是从闲聊里抽出来的。"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import CURATED_PATH

SOURCE = "模拟店铺「山里杂货」的商品卡和店铺规则，为课程演示编写，不是对话语料里的原句，也不能查询真实订单。"


def item(
    faq_id,
    product_scope,
    category,
    intent,
    claim_key,
    claim_value,
    question,
    answer,
    must_keep,
    conditions,
):
    for token in must_keep:
        if token not in answer:
            raise SystemExit(f"{faq_id} 缺少原句中的前提：{token}")
    if "需要保留的前提" in answer:
        raise SystemExit(faq_id)
    return {
        "faq_id": faq_id,
        "intent": intent,
        "product_id": product_scope if product_scope != "通用" else None,
        "product_scope": product_scope,
        "category": category,
        "conditions": conditions,
        "claim_key": claim_key,
        "claim_value": claim_value,
        "question": question,
        "answer": answer,
        "must_keep": must_keep,
        "source": SOURCE,
        "valid_from": None,
        "valid_to": None,
    }


def build() -> list[dict]:
    rows = [
        item("lj-spec", "明前龙井", "茶叶", "spec", "spec", "50克128元", "明前龙井多大一罐、卖多少钱", "明前龙井是50克一罐，标价128元。", ["50克", "128元"], ["只适用于明前龙井"]),
        item("lj-shelf", "明前龙井", "茶叶", "shelf", "shelf_life", "18个月", "明前龙井保质期多久", "明前龙井的保质期是18个月，从包装上的生产日期起算。", ["18个月", "明前龙井"], ["只适用于明前龙井"]),
        item("lj-storage", "明前龙井", "茶叶", "storage", "storage", "密封避光", "明前龙井怎么保存", "明前龙井要密封、避光，放在阴凉干燥处，不要放冰箱。", ["密封", "不要放冰箱", "明前龙井"], ["只适用于明前龙井"]),
        item("lj-brew", "明前龙井", "茶叶", "brew", "brew", "85℃", "明前龙井怎么泡", "明前龙井用85℃的水，3克配150毫升，不用蒸。", ["85℃", "不用蒸", "明前龙井"], ["只适用于明前龙井"]),
        item("rg-spec", "武夷肉桂", "茶叶", "spec", "spec", "8克96元", "武夷肉桂什么规格、多少钱", "武夷肉桂是8克一泡、一袋10泡，标价96元。", ["8克", "96元"], ["只适用于武夷肉桂"]),
        item("rg-shelf", "武夷肉桂", "茶叶", "shelf", "shelf_life", "24个月", "武夷肉桂能放多久", "武夷肉桂的保质期是24个月，从包装上的生产日期起算。", ["24个月", "武夷肉桂"], ["只适用于武夷肉桂"]),
        item("rg-storage", "武夷肉桂", "茶叶", "storage", "storage", "密封防潮", "武夷肉桂怎么存放", "武夷肉桂要密封防潮、避开阳光，不要放冰箱。", ["密封", "不要放冰箱", "武夷肉桂"], ["只适用于武夷肉桂"]),
        item("rg-brew", "武夷肉桂", "茶叶", "brew", "brew", "100℃", "武夷肉桂用什么水泡", "武夷肉桂用100℃沸水，一泡8克，不用蒸。", ["100℃", "不用蒸", "武夷肉桂"], ["只适用于武夷肉桂"]),
        item("ht-spec", "纸皮核桃", "干货", "spec", "spec", "500克39.9元", "纸皮核桃一袋多少克、多少钱", "纸皮核桃是500克一袋，标价39.9元。", ["500克", "39.9元"], ["只适用于纸皮核桃"]),
        item("ht-shelf", "纸皮核桃", "干货", "shelf", "shelf_life", "12个月", "纸皮核桃保质期", "纸皮核桃的保质期是12个月，从包装上的生产日期起算。", ["12个月", "纸皮核桃"], ["只适用于纸皮核桃"]),
        item("ht-storage", "纸皮核桃", "干货", "storage", "storage", "阴凉密封", "纸皮核桃怎么保存", "纸皮核桃要放在阴凉干燥处并密封，不要放冰箱，也不用蒸。", ["阴凉", "不要放冰箱", "纸皮核桃"], ["只适用于纸皮核桃"]),
        item("hz-spec", "新疆灰枣", "干货", "spec", "spec", "250克29.9元", "新疆灰枣怎么卖", "新疆灰枣是250克一袋、两袋一份，标价29.9元。", ["250克", "29.9元"], ["只适用于新疆灰枣"]),
        item("hz-shelf", "新疆灰枣", "干货", "shelf", "shelf_life", "12个月", "灰枣能放多久", "新疆灰枣的保质期是12个月，从包装上的生产日期起算。", ["12个月", "新疆灰枣"], ["只适用于新疆灰枣"]),
        item("hz-storage", "新疆灰枣", "干货", "storage", "storage", "阴凉密封", "灰枣怎么放", "新疆灰枣要阴凉密封，不要受潮，不要放冰箱。", ["阴凉", "不要放冰箱", "新疆灰枣"], ["只适用于新疆灰枣"]),
        item("tw-spec", "纯棉面巾", "家居", "spec", "spec", "34厘米19.9元", "纯棉面巾多大、多少钱", "纯棉面巾是34厘米乘76厘米，一条标价19.9元。它没有食品保质期。", ["34厘米", "19.9元", "没有食品保质期"], ["只适用于纯棉面巾"]),
        item("tw-wash", "纯棉面巾", "家居", "wash", "wash", "40℃机洗", "纯棉面巾能机洗吗", "纯棉面巾可以用40℃机洗。深色第一次建议单独洗，可能轻微掉色。", ["40℃", "单独洗"], ["只适用于纯棉面巾"]),
        item("tw-shelf", "纯棉面巾", "家居", "shelf", "shelf_life", "无食品保质期", "纯棉面巾有保质期吗", "纯棉面巾没有食品保质期。它是日用品，不按食品的月份计算。", ["没有食品保质期", "纯棉面巾"], ["只适用于纯棉面巾"]),
        item(
            "store-return",
            "通用",
            "通用",
            "return",
            "return_rule",
            "unopened_7_days",
            "未拆封能不能退货",
            "食品未拆封可以在签收后7天内退货。食品拆封后不可以按无理由退货。纯棉面巾没洗过可以退，洗过以后不可以按无理由退。",
            ["未拆封", "拆封后不可以", "7天"],
            ["本店规则", "拆封或洗涤后不再适用无理由"],
        ),
        item(
            "store-freight",
            "通用",
            "通用",
            "freight",
            "freight",
            "99元",
            "满多少钱包邮",
            "同一订单满99元包邮。不满99元的运费以结算页显示为准。",
            ["99元", "结算页"],
            ["按整单金额，不是按单个历史聊天"],
        ),
        item(
            "store-ship",
            "通用",
            "通用",
            "shipping",
            "carrier",
            "not_guaranteed",
            "可以指定韵达或顺丰吗",
            "本店不能保证指定韵达或顺丰，由仓库随机安排。这里也查不到某一单实际发了哪一家。",
            ["不能保证", "随机"],
            ["没有承运商接口"],
        ),
        item(
            "store-price",
            "通用",
            "通用",
            "discount",
            "discount",
            "no_extra",
            "还可以再便宜吗",
            "不能另报一个优惠价。请按商品标价购买，上面的价格就是模拟店铺的标价。",
            ["不能另报", "标价"],
            ["没有当前满减活动"],
        ),
    ]
    return rows


def main() -> None:
    rows = build()
    CURATED_PATH.parent.mkdir(parents=True, exist_ok=True)
    CURATED_PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(len(rows), CURATED_PATH)


if __name__ == "__main__":
    main()
