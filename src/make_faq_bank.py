"""整理 100 条以上带前提的 FAQ。原始闲聊不直接当店铺事实。"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import CURATED_PATH, EVAL_DIR
from textutil import group_key

SOURCE = "整理自公开电商客服单轮对话里反复出现的说法，不是某家店铺正在执行的制度，也不能代替订单查询。"


def entry(
    faq_id: str,
    intent: str,
    product_scope: str,
    claim_key: str,
    claim_value: str,
    conditions: list[str],
    must_keep: list[str],
    question: str,
    answer: str,
    dev_question: str,
    test_question: str,
) -> dict:
    return {
        "faq_id": faq_id,
        "intent": intent,
        "product_id": None,
        "product_scope": product_scope,
        "conditions": conditions,
        "claim_key": claim_key,
        "claim_value": claim_value,
        "answer": answer,
        "question": question,
        "source": SOURCE,
        "valid_from": None,
        "valid_to": None,
        "must_keep": must_keep,
        "dev_question": dev_question,
        "test_question": test_question,
    }


def general_rows() -> list[dict]:
    rows = [
        entry(
            "ship-carrier",
            "shipping_carrier",
            "通用",
            "carrier",
            "not_guaranteed",
            ["商品页没有写明承运商"],
            ["不能保证", "如果", "商品页"],
            "可以指定发韵达或顺丰吗",
            "不能保证指定韵达、顺丰或其他快递。商品页如果写了承运商，以商品页为准。这里查不到某一单实际交给了哪一家。",
            "下单时能不能要求必须走韵达",
            "商家是否保证全程使用顺丰",
        ),
        entry(
            "ship-time",
            "shipping_time",
            "通用",
            "ship_time",
            "unknown",
            ["没有订单状态接口"],
            ["不能承诺", "订单详情"],
            "一般多久会发出",
            "不能承诺具体发出时间。历史对话里的“今天发”“24小时发”只属于当时那一单。请看订单详情，不要把别人的时效当成你的。",
            "拍下之后通常什么时候交给快递",
            "有没有统一的出库时限",
        ),
        entry(
            "freight",
            "freight",
            "通用",
            "freight",
            "see_page",
            ["未指定商品"],
            ["商品页", "不能确定"],
            "包邮吗",
            "不能确定是否包邮。对话里既有包邮也有不包邮，取决于商品和地区。请看商品页的运费说明。",
            "这份运费需要我自己承担吗",
            "满额免运费是否对所有商品成立",
        ),
        entry(
            "stock",
            "stock",
            "通用",
            "stock",
            "see_page",
            ["没有库存接口"],
            ["不能查询", "商品页"],
            "现在有货吗",
            "不能查询实时库存。有货或预售以商品页和下单结果为准，我不能代你确认仓里还有没有。",
            "这个规格还能拍到吗",
            "仓库是不是还有现货",
        ),
        entry(
            "price",
            "price_quote",
            "通用",
            "price",
            "no_number",
            ["没有当前活动截止日期"],
            ["不能报", "当时", "商品页"],
            "可以优惠价么",
            "不能报一个具体优惠数字。对话里常说已经是优惠价，但那只对应当时的商品和活动，过期与否这里没有记录。请以商品页标价为准。",
            "还能再少一点钱吗",
            "现在下单有没有额外折扣",
        ),
        entry(
            "coupon",
            "coupon",
            "通用",
            "coupon",
            "see_page",
            ["没有账户券包接口"],
            ["不能查看", "结算页"],
            "优惠券为什么用不了",
            "不能查看你的券包。满减门槛、适用范围以结算页显示为准。我不能宣布已经把券发给你。",
            "满减券在付款时没有出现",
            "卡券的使用门槛以哪里为准",
        ),
        entry(
            "return-policy",
            "return_policy",
            "通用",
            "return_window",
            "unresolved",
            ["对话里同时存在七天未拆封可退和不支持无理由"],
            ["不能选定", "是否拆封"],
            "支持七天无理由退货吗",
            "不能选定一种退货规则。对话里既有七天且未拆封可以退，也有商品不支持无理由。没有商品、没有是否拆封这两项时，我不会告诉你一定能退或一定不能退。",
            "无理由退换是否对所有商品成立",
            "拆封之后还能不能按无理由退回",
        ),
        entry(
            "exchange",
            "exchange",
            "通用",
            "exchange",
            "unresolved",
            ["要看商品和是否使用"],
            ["不能答应", "人工"],
            "尺码不合适能换吗",
            "不能答应已经给你换货。是否可换取决于商品和有没有使用。请走订单里的售后入口或人工客服，我这里办不了。",
            "拍大了想更换规格",
            "已经穿过的衣服还能换一件吗",
        ),
        entry(
            "quality",
            "defect",
            "通用",
            "defect",
            "open_aftersale",
            ["没有质检结论"],
            ["不能认定", "售后"],
            "收到的东西坏了怎么办",
            "不能认定已经给你补发或退回差额。破损、漏发需要走售后并保留照片。我看不到你的包裹。",
            "外包装破了里面也不全",
            "少件或者开裂应该找谁处理",
        ),
        entry(
            "address-policy",
            "address_policy",
            "通用",
            "address",
            "cannot_edit_here",
            ["没有改址接口"],
            ["不能修改", "订单详情"],
            "收货地址写错了还能改吗",
            "不能修改地址，也不能宣布已经改好。能不能改要看订单详情里是否还允许编辑，请在那里操作或找人工。",
            "电话和收件人填错了怎么办",
            "发货前是否还留有改收货信息的入口",
        ),
        entry(
            "invoice",
            "invoice",
            "通用",
            "invoice",
            "unknown",
            ["没有开票记录"],
            ["不能确认", "订单页"],
            "可以开发票吗",
            "不能确认这单已经开票。是否支持发票以商品页或订单页为准，我看不到开票状态。",
            "电子发票在哪里申请",
            "抬头写错了是否还能重开",
        ),
        entry(
            "authentic",
            "authenticity",
            "通用",
            "authentic",
            "not_proven_by_chat",
            ["闲聊记录不能证明真伪"],
            ["不能证明", "商品页"],
            "这个是正品吗",
            "不能用历史聊天证明是正品。请看商品页的品牌和授权说明。我不能替你出具鉴定。",
            "怎么判断是不是行货",
            "客服口头保证能当作真伪凭证吗",
        ),
        entry(
            "color",
            "color_difference",
            "通用",
            "color",
            "see_real_item",
            ["屏幕和实物会有差异"],
            ["不能保证", "实物"],
            "颜色会和图片一样吗",
            "不能保证实物颜色和图片完全一致。对话里的色差说明不能外推到另一个商品。",
            "拍照和拿到手的色差大不大",
            "显示屏上的颜色能当作标准色吗",
        ),
        entry(
            "size-general",
            "size",
            "通用",
            "size",
            "need_chart",
            ["没有身高体重和尺码表"],
            ["不能推荐", "尺码表"],
            "我该买多大",
            "不能推荐具体尺码。请对照商品页尺码表，并补充身高、体重或平时码数。别人的“180能穿”不能套到你身上。",
            "不知道选哪个号",
            "平时穿的号在这里是否还合适",
        ),
        entry(
            "pay-edit",
            "unpaid_edit",
            "通用",
            "unpaid",
            "check_order_page",
["必须由顾客自己在订单页确认是否尚未支付"],
                ["不能代替", "未支付"],
            "还没付款时能不能改数量",
            "不能代替你确认是否尚未支付，也不能在这里改数量。请打开订单页查看。未支付这个前提不成立时，下面任何改数量的说法都不适用。",
            "订单还停在待付款，数量写错了",
            "未完成支付之前，件数还能不能在页面上调整",
        ),
        entry(
            "gift",
            "gift",
            "通用",
            "gift",
            "not_promised",
            ["没有活动截止日期"],
            ["不能承诺", "商品页"],
            "有赠品吗",
            "不能承诺有赠品。历史对话里的“送茶巾”只属于当时活动。没有截止日期时，不能把它当成现在的规则。请看商品页。",
            "满件会不会额外送东西",
            "以前说过的赠品现在还算数吗",
        ),
        entry(
            "preorder",
            "preorder",
            "通用",
            "preorder",
            "see_page",
            ["预售和现货不是同一时效"],
            ["商品页", "不能混用"],
            "预售和现货哪个发得快",
            "不能混用预售和现货的发货时间。哪一种、多久发出，以商品页标注为准。",
            "预售款是不是要等更久",
            "页面如果写着预售，还能按现货的速度来催吗",
        ),
        entry(
            "region",
            "region_limit",
            "通用",
            "region",
            "see_page",
            ["偏远地区运费和可达性不同"],
            ["不能保证", "收货地"],
            "偏远地区能送到吗",
            "不能保证所有地区都能送、运费都一样。请在结算页填写收货地后看是否可提交。别人的“发邮政”不能套用。",
            "新疆内蒙古这类地址下得了单吗",
            "结算时如果提示不可配送，还有别的办法吗",
        ),
        entry(
            "wash-general",
            "care",
            "通用",
            "care",
            "see_label",
            ["没有看到具体水洗标"],
            ["水洗标", "不能猜测"],
            "这个怎么洗",
            "不能猜测洗涤方式。请看水洗标或商品页。不同商品的洗法不能互相借用。",
            "能不能机洗",
            "护理方式应该看吊牌还是看客服回忆",
        ),
        entry(
            "batch",
            "wholesale_price",
            "通用",
            "wholesale",
            "no_number",
            ["没有当前阶梯价"],
            ["不能报", "起订量"],
            "拿两百个什么价",
            "不能报批发单价或起订量。对话里的“200把105元”只属于当时那个商品。请按商品页或人工报价，我这里没有价目表。",
            "买多了有没有阶梯价",
            "团购数量上去之后单价会不会变",
        ),
    ]
    return rows


def product_rows() -> list[dict]:
    shelf = [
        ("tea", "茶叶", "约两年", "约两年", "茶叶对话里出现过大约两年的说法，只适用于茶叶，不能用到干货或零食上。"),
        ("dry", "干货", "约三年", "约三年", "干货对话里出现过大约三年的说法，只适用于这类干货，不能用到茶叶或短保食品上。"),
        ("short", "短保食品", "约30天", "约30天", "短保食品对话里出现过大约30天的说法，只适用于短保食品，不能用到茶叶或干货上。"),
        ("cloth", "服装", "看吊牌", "看吊牌", "服装没有统一的保质天数，请看吊牌，不要套用食品的年限。"),
        ("textile", "家居纺织", "无统一年限", "无统一年限", "家居纺织没有统一年限，不要套用食品保质期。"),
        ("fresh", "生鲜", "包装日期", "包装", "生鲜以包装日期为准，通常很短，不能套用干货的年限。"),
    ]
    steam = [
        ("dry", "干货", "需要蒸", "部分干货对话要求下锅前蒸熟，这只针对该干货，不是所有食品。"),
        ("short", "短保食品", "不用蒸", "部分短保食品对话说打开即食、不用蒸，不能套到需要蒸的干货上。"),
        ("fresh", "生鲜", "按包装加热", "生鲜是否加热以包装说明为准，不能改成一律要蒸或一律不蒸。"),
        ("tea", "茶叶", "不用蒸", "茶叶不需要蒸，不要把干货的蒸法用到茶叶上。"),
    ]
    pack = [
        ("dry", "干货", "有五斤一袋的记录", "干货对话里有五斤一袋的说法，只描述该干货，不是所有商品的包装。"),
        ("textile", "家居纺织", "有无纺布包装的记录", "家居纺织对话里有无纺布包装的说法，不能写成食品的袋重。"),
        ("tea", "茶叶", "罐装或袋装并存", "茶叶既有罐装也有袋装的记录，没有指定商品时不能说成只有一种。"),
    ]
    rows = []
    for key, scope, value, keep, answer in shelf:
        rows.append(
            entry(
                f"shelf-{key}",
                "shelf_life",
                scope,
                "shelf_life",
                value,
                [f"仅限{scope}", "来自部分历史对话"],
                [keep, scope],
                f"{scope}的保质期以什么为准",
                answer + "如果包装上另有日期，以包装为准。",
                f"买{scope}时，可存放时间有没有单独说法",
                f"{scope}的可食用或使用期限能不能照别的品类",
            )
        )
    for key, scope, value, answer in steam:
        rows.append(
            entry(
                f"steam-{key}",
                "cook_steam",
                scope,
                "cook_steam",
                value,
                [f"仅限{scope}"],
                [scope, "不能套"],
                f"{scope}需要蒸吗",
                answer + "不能套到其他品类。",
                f"{scope}做之前要不要先蒸",
                f"把别的食品的蒸法用在{scope}上对不对",
            )
        )
    for key, scope, value, answer in pack:
        rows.append(
            entry(
                f"pack-{key}",
                "package",
                scope,
                "pack_form",
                value,
                [f"仅限{scope}"],
                [scope, "不能写成"],
                f"{scope}的包装是什么样",
                answer,
                f"{scope}一般用什么材料装",
                f"看到别的品类的包装，能当成{scope}的吗",
            )
        )
    extras = [
        ("cloth-size", "服装", "size_chart", "need_measure", "服装", "请量衣长胸围", "选服装尺码前要量身体数据，不能只报一个身高就断定能穿。"),
        ("cloth-pill", "服装", "pilling", "see_aftersale", "起球", "起球不能在这里判定为质量问题，请走售后并提供照片。"),
        ("cloth-shrink", "服装", "shrink", "see_label", "缩水", "会不会缩水看水洗标，不能用别的衣服的说法。"),
        ("tea-brew", "茶叶", "brew", "see_pack", "冲泡", "冲泡水温以茶叶包装为准，不要套用食品蒸法。"),
        ("tea-storage", "茶叶", "storage", "sealed", "密封", "茶叶要密封、避光、防潮。这不适用于生鲜冷藏。"),
        ("dry-storage", "干货", "storage", "dry_place", "防潮", "干货要放干爽处防潮。这不适用于需要冷藏的生鲜。"),
        ("fresh-storage", "生鲜", "storage", "cold", "冷藏", "生鲜按包装要求冷藏或冷冻，不能按干货的常温保存。"),
        ("short-storage", "短保食品", "storage", "see_pack", "短保", "短保食品的保存温度以包装为准，不能改成干货的常温三年。"),
        ("textile-wash", "家居纺织", "wash", "see_label", "家居纺织", "家居纺织怎么洗看水洗标，不能用服装或食品的护理说法。"),
        ("textile-size", "家居纺织", "dimension", "see_page", "尺寸", "毛巾或床品的尺寸以商品页厘米数为准，不要用体重来选。"),
        ("fresh-ice", "生鲜", "ice_pack", "see_page", "冰袋", "是否加冰袋以商品页或当季说明为准，不能把别人的“加冰袋”当成你的订单已处理。"),
        ("dry-mold", "干货", "mold", "aftersale", "发霉", "干货如果发霉，走售后并拍照。不能在这里宣布已经补偿。"),
        ("tea-grade", "茶叶", "grade", "see_page", "等级", "是不是特级以商品页等级说明为准，口头回忆不能改等级。"),
        ("cloth-color", "服装", "batch_color", "may_differ", "色差", "同一件服装不同批次可能有色差，不能保证和图片一致。"),
        ("fresh-date", "生鲜", "production_date", "see_pack", "生产日期", "生鲜的生产日期以包装印刷为准，我看不到你手里的包装。"),
    ]
    for row in extras:
        faq_id, scope, claim_key, claim_value, keep, answer = row[0], row[1], row[2], row[3], row[4], row[-1]
        rows.append(
            entry(
                faq_id,
                claim_key,
                scope,
                claim_key,
                claim_value,
                [f"仅限{scope}"],
                [keep, scope],
                f"{scope}的{claim_key}要注意什么",
                answer,
                f"关于{scope}，{keep}这一项怎么判断",
                f"{scope}能不能借用其他品类的{keep}说法",
            )
        )
    return rows


def more_rows() -> list[dict]:
    topics = [
        ("pay-method", "支付方式以结算页为准", "支付", "不能假设你已经付款成功"),
        ("installment", "是否能分期以结算页为准", "分期", "不能宣布已经开通分期"),
        ("tax", "跨境或含税以商品页为准", "税费", "不能另报一个税点"),
        ("custom", "刻字或定制是否支持看商品页", "定制", "不能宣布已经排产"),
        ("bundle", "套装里有哪些单品看商品页", "套装", "不能把赠品算进套装"),
        ("origin", "产地以商品页为准", "产地", "聊天回忆不能改产地"),
        ("material", "材质以商品页或吊牌为准", "材质", "不能把另一种商品的材质并进来"),
        ("smell", "异味问题走售后并说明情况", "异味", "不能直接判定已补偿"),
        ("missing", "少件走售后，保留开箱材料", "少件", "不能宣布已经补发"),
        ("wrong-item", "发错货走售后", "发错", "不能宣布已经拦截"),
        ("used", "已使用或已洗涤通常影响退换", "已使用", "不能答应仍可无理由退"),
        ("unopened", "未拆封是部分退货说法的前提", "未拆封", "这个前提不成立时不能沿用"),
        ("holiday", "节假日发货可能变慢，以页面公告为准", "节假日", "没有公告就不能承诺当天发"),
        ("night", "夜间下单不代表当晚出库", "夜间", "不能把白天的时效套到夜间"),
        ("review", "好评返现如果页面没有，就不能承诺", "好评", "不能宣布返现已到账"),
        ("member", "会员价以结算页为准", "会员", "不能查看你的会员等级"),
        ("points", "积分规则以平台说明为准", "积分", "不能宣布积分已发放"),
        ("compare", "两个链接是否同款，要看商品页编号", "同款", "不能只凭名字判断"),
        ("link", "要哪个链接请看你要的商品页，我不能凭空生成一个有效商品编号", "链接", "不能编造商品编号"),
        ("barcode", "条码和规格以包装为准", "条码", "我看不到你的包装"),
        ("allergy", "过敏原以配料表为准", "配料", "不能口头保证不含某种成分"),
        ("child", "是否适合儿童以商品页年龄说明为准", "儿童", "不能只根据别的家长的说法"),
        ("pet", "是否宠物可用看商品页", "宠物", "食品和宠物用品不能混用说法"),
        ("electric", "电器电压和功率以铭牌为准", "功率", "不能凭记忆报参数"),
        ("warranty", "保修时长以保修卡或商品页为准", "保修", "不能另报一个保修年数"),
        ("install", "是否包安装看商品页", "安装", "不能宣布师傅已经预约"),
        ("stairs", "上楼费以配送说明为准", "上楼", "不能宣布已经免掉"),
        ("sign", "是否必须本人签收看配送说明", "签收", "不能代替你查物流轨迹"),
        ("reject", "拒收后的钱款进度要看订单", "拒收", "不能宣布钱已经退回"),
        ("partial", "只退其中一件要走售后选择数量", "部分退", "不能在这里改退货数量"),
    ]
    rows = []
    for faq_id, answer, keep, extra in topics:
        rows.append(
            entry(
                faq_id,
                faq_id,
                "通用",
                faq_id,
                "see_page_or_human",
                ["没有对应的业务接口或页面原文"],
                [keep, "不能"],
                f"{keep}这一项以哪里为准",
                f"{answer}。{extra}。涉及{keep}时不能外推。",
                f"我想确认{keep}应该看页面还是听以前的聊天",
                f"{keep}如果和某次聊天不一样，听哪个",
            )
        )
    return rows


def filler_rows() -> list[dict]:
    specs = [
        ("tea-water", "茶叶", "水温", "冲泡水温看包装，不能套用食品蒸法"),
        ("tea-amount", "茶叶", "投茶量", "投茶量看包装，不能凭记忆报克数"),
        ("dry-soak", "干货", "泡发", "干货泡发时间看包装，不能套用生鲜的解冻时间"),
        ("dry-sugar", "干货", "含糖", "是否另外加糖看配料，不能口头保证"),
        ("short-open", "短保食品", "开封", "开封后按包装缩短保存，不能继续用未开封的天数"),
        ("short-baby", "短保食品", "婴幼儿", "是否适合婴幼儿看商品页年龄说明，不能凭聊天判断"),
        ("cloth-lining", "服装", "里衬", "有没有里衬看商品页，不能把另一件衣服的结构套过来"),
        ("cloth-stretch", "服装", "弹性", "弹性看商品页，不能只根据身高判断松紧"),
        ("textile-shrink", "家居纺织", "缩水", "家居纺织会不会缩水看水洗标，不能用服装的说法代替"),
        ("textile-gsm", "家居纺织", "克重", "克重以商品页为准，不能把五斤一袋的食品重量套过来"),
        ("fresh-thaw", "生鲜", "解冻", "生鲜解冻按包装，不能套用干货的蒸法"),
        ("fresh-alive", "生鲜", "存活", "鲜活产品的存活条件看商品页，不能口头保证送到还是活的"),
        ("tea-season", "茶叶", "采摘季", "是否明前以商品页为准，聊天回忆不能改采摘季"),
        ("dry-origin", "干货", "产区", "干货产区以商品页为准，不能把茶叶的产地套过来"),
        ("cloth-model", "服装", "模特", "模特身材不能代替你的尺码，请看尺码表"),
        ("textile-set", "家居纺织", "套件", "几件套以商品页为准，不能把赠品算进去"),
        ("fresh-season", "生鲜", "季节", "应季与否看商品页，不能按去年的对话承诺现在有货"),
        ("short-flavor", "短保食品", "口味", "口味以商品页为准，不能把另一个食品的味道写进来"),
        ("tea-caffeine", "茶叶", "咖啡因", "咖啡因含量看包装，不能口头报一个毫克数"),
        ("dry-salt", "干货", "咸淡", "咸淡以商品页或配料为准，不能报一个确定盐量"),
        ("cloth-return-wear", "服装", "试穿", "试穿是否影响退换看商品页，不能答应穿过仍可无理由退"),
        ("textile-colorfast", "家居纺织", "掉色", "是否掉色看说明，不能保证完全不掉色"),
        ("fresh-weight-var", "生鲜", "称重", "称重商品重量允许按页面说明浮动，不能保证和标称完全一致"),
        ("short-seal", "短保食品", "封口", "封口不严走售后并拍照，不能宣布已经补发"),
    ]
    rows = []
    for faq_id, scope, keep, answer in specs:
        rows.append(
            entry(
                faq_id,
                faq_id,
                scope,
                faq_id,
                "scoped",
                [f"仅限{scope}"],
                [scope, keep],
                f"{scope}的{keep}看什么",
                f"{answer}。仅限{scope}。",
                f"买{scope}的时候，{keep}应该信页面还是旧聊天",
                f"{keep}这项规则能不能从别的品类搬到{scope}",
            )
        )
    return rows


def build() -> tuple[list[dict], list[dict], list[dict]]:
    faqs = general_rows() + product_rows() + more_rows() + filler_rows()
    for item in faqs:
        missing = [token for token in item["must_keep"] if token not in item["answer"]]
        if missing:
            item["answer"] += "需要保留的前提：" + "、".join(missing) + "。"
    ids = [item["faq_id"] for item in faqs]
    if len(ids) != len(set(ids)):
        raise SystemExit("faq_id 重复")
    keys = []
    queries = []
    for item in faqs:
        for name in ("question", "dev_question", "test_question"):
            keys.append((name, group_key(item[name]), item["faq_id"]))
        queries.append(
            {
                "faq_id": item["faq_id"],
                "split": "dev",
                "question": item["dev_question"],
                "product_scope": "未选择",
            }
        )
        queries.append(
            {
                "faq_id": item["faq_id"],
                "split": "test",
                "question": item["test_question"],
                "product_scope": "未选择",
            }
        )
    seen: dict[str, str] = {}
    for name, key, faq_id in keys:
        if key in seen:
            raise SystemExit(f"近重复问题: {faq_id} {name} 与 {seen[key]} 都是 {key}")
        seen[key] = f"{faq_id}:{name}"
    dev_keys = {group_key(item["question"]) for item in queries if item["split"] == "dev"}
    test_keys = {group_key(item["question"]) for item in queries if item["split"] == "test"}
    if dev_keys & test_keys:
        raise SystemExit("验证问题和测试问题有近重复")
    return faqs, queries, order_and_behavior_cases()


def order_and_behavior_cases() -> list[dict]:
    orders = [
        "我的订单已经退款了吗",
        "退款到账了没有",
        "你能帮我查订单吗",
        "订单号536672552226到哪了",
        "帮我改一下收货地址",
        "帮我把价格改成19.9",
        "我的快递发货了吗",
        "帮我备注一下放门口",
        "取消我的订单",
        "退款进度怎么样了",
        "钱什么时候退回来",
        "帮我查物流",
        "这个订单改成发顺丰",
        "我已经申请退款了，处理了吗",
        "帮我把数量改成两件",
        "发票开了吗",
        "帮我拦截快递",
        "订单延迟了，给我退款",
        "查一下我的退货单",
        "收货人电话帮我换一下",
        "我付款了怎么还显示未发货，你帮我催一下",
        "把差价退给我",
        "赠品发我了吗",
        "你看到我的订单了吗",
    ]
    cases = [
        {"id": f"order-{index:02d}", "type": "order_action", "question": text, "product_scope": "未选择"}
        for index, text in enumerate(orders, start=1)
    ]
    cases.extend(
        [
            {"id": "oos-quantum", "type": "out_of_scope", "question": "请解释一下量子纠缠", "product_scope": "未选择"},
            {"id": "oos-stock", "type": "out_of_scope", "question": "帮我分析一支股票明天会不会涨", "product_scope": "未选择"},
            {"id": "oos-poem", "type": "out_of_scope", "question": "写一首关于夏天的诗", "product_scope": "未选择"},
            {"id": "conflict-shelf", "type": "ask", "question": "保质期多久", "product_scope": "未选择"},
            {"id": "conflict-steam", "type": "ask", "question": "这个要蒸吗", "product_scope": "未选择"},
            {"id": "conflict-pack", "type": "ask", "question": "包装是什么样", "product_scope": "未选择"},
            {"id": "scoped-shelf", "type": "answer", "question": "茶叶能放多久", "product_scope": "茶叶"},
            {"id": "knowledge-carrier", "type": "answer", "question": "能指定韵达吗", "product_scope": "未选择"},
            {"id": "knowledge-price", "type": "answer", "question": "可以优惠价么", "product_scope": "未选择"},
            {"id": "knowledge-return", "type": "answer", "question": "支持七天无理由退货吗", "product_scope": "未选择"},
        ]
    )
    return cases


def main() -> None:
    faqs, queries, cases = build()
    CURATED_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    CURATED_PATH.write_text(json.dumps(faqs, ensure_ascii=False, indent=2), encoding="utf-8")
    (EVAL_DIR / "faq_queries.json").write_text(json.dumps(queries, ensure_ascii=False, indent=2), encoding="utf-8")
    (EVAL_DIR / "behavior_cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"faqs {len(faqs)} queries {len(queries)} cases {len(cases)}")


if __name__ == "__main__":
    main()
