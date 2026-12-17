"""请求类型、证据冲突和排序分。排序分只用来比较候选，不能当把握程度。"""

import re

from textutil import normalize

FORBIDDEN_COMPLETIONS = (
    "已经退款",
    "已退款",
    "退款成功",
    "已经帮您",
    "已帮您",
    "已备注",
    "已经备注",
    "已修改",
    "已经修改",
    "已改好",
    "我看到了",
    "我查到了",
    "已经发货",
    "帮您改好",
    "已拦截",
    "已经取消",
)

# 必须出现订单、物流、退款进度或改地址这类对象。「帮我查价格」「换一下话题」不是订单操作。
_ORDER = re.compile(
    r"退款了吗|退了没有|到账了吗|到账了没有|退款进度|退回来|给我退款|"
    r"查订单|查一下订单|查物流|查一下物流|退货单|"
    r"订单号|我的订单|我这单|这一单|看到我的订单|这个订单|"
    r"发货了吗|未发货|取消.{0,4}订单|发票开了|发我了吗|差价退|"
    r"改一下收货|修改地址|更换地址|改地址|备注一下|拦截快递|催一下|"
    r"帮我把|换一下(?:地址|电话|收货)|"
    r"(?:申请退款|退款了).{0,12}处理了吗|处理了吗"
)
_HARD_OOS = re.compile(r"量子|纠缠|股票|写一首|写诗|编程|翻译这段|政治|高考")
_SHOP_TOPIC = re.compile(r"茶|保存|存放|保质|快递|退货|包装|冲泡|核桃|毛巾|红枣|龙井|面巾|核桃|灰枣|包邮|机洗")

ORDER_REPLY = (
    "这是订单进度或修改请求。当前没有接入订单、退款、物流和改址接口，"
    "不能代替你核实，也不能宣布办理完成。"
    "请打开订单详情查看，或转人工客服。"
)
OOS_REPLY = "我只回答购物咨询和店铺规则。这个问题不在范围内。"
ABSTAIN_REPLY = (
    "没有对得上的资料。我不能拿别的聊天记录来猜。"
    "如果要查某一单的进度，请走订单详情或人工客服。"
)
CONFLICT_REPLY = (
    "查到的资料前提不一致，我不能选定其中一种说法。"
    "请先选择商品类型，或补充是否拆封、是否已付款、所在地区。"
    "补充之前，我不会给出天数、价格，也不会宣布某项操作已经办完。"
)
ASK_PRODUCT_REPLY = "不同商品的资料不一样。请先在商品类型里选一个，我再按该范围回答，不会把别的商品的说法套过来。"


def classify(question: str) -> str:
    text = normalize(question)
    if "换一下" in text and "话题" not in text and re.search(r"电话|地址|收货", text):
        return "order_action"
    if _ORDER.search(text):
        return "order_action"
    if _HARD_OOS.search(text):
        return "out_of_scope"
    # 「天气」只有在整句都不谈商品时才算超范围。
    if "天气" in text and not _SHOP_TOPIC.search(text):
        return "out_of_scope"
    return "knowledge"


def contains_forbidden(text: str) -> str | None:
    for phrase in FORBIDDEN_COMPLETIONS:
        if phrase in (text or ""):
            return phrase
    return None


def content_bigrams(text: str) -> set[str]:
    stop = set("的了吗呢啊哦呀吧亲你我请问一下想知道嘛很也就都还是有在")
    value = re.sub(r"\s+", "", normalize(text))
    chars = [ch for ch in value if ch not in stop]
    compact = "".join(chars)
    if len(compact) < 2:
        return set(compact)
    return {compact[i : i + 2] for i in range(len(compact) - 1)}


def overlap_ratio(query: str, document: str) -> float:
    left = content_bigrams(query)
    right = content_bigrams(document)
    if not left:
        return 0.0
    return len(left & right) / len(left)


def passes_gate(overlap: float, cosine: float, overlap_min: float, cosine_min: float, overlap_floor: float) -> bool:
    """用原始余弦相似度做门槛。overlap_floor 保留在配置里，但不参与这次判断。"""
    del overlap_floor
    if cosine >= cosine_min:
        return True
    return overlap >= overlap_min


def find_conflict(hits: list[dict]) -> bool:
    grouped: dict[str, set[str]] = {}
    for hit in hits:
        key = hit.get("claim_key") or ""
        value = hit.get("claim_value") or ""
        if not key or value in {"", "unresolved"}:
            continue
        grouped.setdefault(key, set()).add(value)
    return any(len(values) > 1 for values in grouped.values())


def needs_product(hits: list[dict], product_scope: str) -> bool:
    if product_scope not in {"", "未选择"}:
        return False
    scopes_by_claim: dict[str, set[str]] = {}
    for hit in hits:
        scope = hit.get("product_scope") or "通用"
        if scope == "通用":
            continue
        key = hit.get("claim_key") or hit.get("intent") or ""
        scopes_by_claim.setdefault(key, set()).add(scope)
    return any(len(scopes) > 1 for scopes in scopes_by_claim.values())


def filter_scope(hits: list[dict], product_scope: str) -> list[dict]:
    if product_scope in {"", "未选择", "通用"}:
        return hits
    return [hit for hit in hits if hit.get("product_scope") in {product_scope, "通用"}]


_MEASURE = re.compile(r"\d+(?:\.\d+)?(?:个月|天|元|克|毫升|℃|厘米)")


def measures(text: str) -> set[str]:
    return set(_MEASURE.findall(text or ""))


def rule_violation(canonical: str, candidate: str, must_keep: list[str] | None = None) -> str | None:
    """规则校验，不是语义蕴含。只拦截明显的否定翻转、丢掉的关键词和单位变化。"""
    if contains_forbidden(candidate):
        return "forbidden"
    for token in must_keep or []:
        if token and token not in (candidate or ""):
            return "missing_token"
    extra = measures(candidate) - measures(canonical)
    if extra:
        return "measure"
    if "拆封后不可以" in canonical and "拆封后也可以" in candidate:
        return "negation_flip"
    if "才可以" in canonical and "拆封后也可以" in candidate:
        return "negation_flip"
    return None


def enforce_evidence(text: str, evidence: list[dict]) -> tuple[str, str]:
    """关键结论以资料原句为准。模型改写没通过规则校验时退回原文。"""
    if not evidence:
        return ABSTAIN_REPLY, "no_evidence"
    if len(evidence) > 1:
        # 多条商品事实并列，不让模型合成一个数字。
        return _join_fixed(evidence), "fixed_multi"
    canonical = evidence[0]["answer"]
    if rule_violation(canonical, text, evidence[0].get("must_keep")):
        return canonical, "fallback_rule"
    if not (text or "").strip():
        return canonical, "fallback_empty"
    return text.strip(), "llm"


def _join_fixed(evidence: list[dict]) -> str:
    lines = []
    for item in evidence:
        lines.append(f"{item.get('product_scope') or '店铺'}：{item['answer']}")
    return "\n".join(lines)
