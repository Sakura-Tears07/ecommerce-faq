"""页面和评测共用的回答入口。先定商品范围，再在范围内排序。"""

import re

from config import ANSWER_VERSION, EVIDENCE_WINDOW
from policy import (
    ABSTAIN_REPLY,
    ASK_PRODUCT_REPLY,
    OOS_REPLY,
    ORDER_REPLY,
    classify,
    contains_forbidden,
    enforce_evidence,
)
from textutil import normalize

# 长名称放前面，避免「茶」先吃掉「茶叶」。
PRODUCT_ALIASES = [
    ("明前龙井", "明前龙井"),
    ("龙井", "明前龙井"),
    ("武夷肉桂", "武夷肉桂"),
    ("肉桂", "武夷肉桂"),
    ("纸皮核桃", "纸皮核桃"),
    ("核桃", "纸皮核桃"),
    ("新疆灰枣", "新疆灰枣"),
    ("灰枣", "新疆灰枣"),
    ("红枣", "新疆灰枣"),
    ("纯棉面巾", "纯棉面巾"),
    ("面巾", "纯棉面巾"),
    ("毛巾", "纯棉面巾"),
    ("茶叶", "茶叶"),
    ("茶", "茶叶"),
    ("干货", "干货"),
    ("家居", "家居"),
]
CATEGORY_MEMBERS = {
    "茶叶": {"茶叶", "明前龙井", "武夷肉桂"},
    "干货": {"干货", "纸皮核桃", "新疆灰枣"},
    "家居": {"家居", "纯棉面巾"},
    "明前龙井": {"明前龙井"},
    "武夷肉桂": {"武夷肉桂"},
    "纸皮核桃": {"纸皮核桃"},
    "新疆灰枣": {"新疆灰枣"},
    "纯棉面巾": {"纯棉面巾"},
}
STORE_INTENTS = {"return", "freight", "shipping", "discount"}
MISSING_REPLY = "当前商品的资料里没有这一项。要问别的商品，请直接说出商品名，或点「清空会话」。"


def named_product(text: str) -> str | None:
    found = affirmed_products(text)
    return found[0] if found else None


def affirmed_products(text: str) -> list[str]:
    """按出现顺序取出没有被否定的商品。长别名优先，避免「茶」吃掉「茶叶」。"""
    occupied: list[tuple[int, int]] = []
    matches: list[tuple[int, str, bool]] = []
    for alias, scope in PRODUCT_ALIASES:
        start = 0
        while True:
            index = text.find(alias, start)
            if index < 0:
                break
            end = index + len(alias)
            if any(left <= index < right for left, right in occupied):
                start = index + 1
                continue
            occupied.append((index, end))
            prefix = text[max(0, index - 3) : index]
            negated = prefix.endswith("不是") or prefix.endswith("不要") or prefix.endswith("非")
            matches.append((index, scope, negated))
            start = end
    matches.sort()
    negated = {scope for _, scope, flag in matches if flag}
    affirmed: list[str] = []
    for _, scope, flag in matches:
        if flag or scope in negated or scope in affirmed:
            continue
        affirmed.append(scope)
    return affirmed


def is_pure_product_reply(text: str) -> bool:
    """只有「龙井」「就是龙井」这类补商品名才接上一轮。出现新意图就按新问题处理。"""
    compact = re.sub(r"^(就是|是|嗯|啊|哦)+", "", text)
    compact = re.sub(r"[啊呀呢吧哦的了，,\s]+", "", compact)
    products = affirmed_products(compact)
    if len(products) != 1:
        return False
    if buckets(compact):
        return False
    return compact in {alias for alias, _scope in PRODUCT_ALIASES} or compact in {"就是龙井", "就是肉桂", "就是茶叶"}


def member_scopes(product: str) -> set[str]:
    if product in {"", "未选择"}:
        return set()
    return set(CATEGORY_MEMBERS.get(product, {product}))


def is_product_only(text: str) -> bool:
    compact = re.sub(r"[\s啊呀呢吧哦的了]+", "", text)
    return named_product(compact) == named_product(text) and len(compact) <= 6


def apply_dropdown(session: dict | None, dropdown: str) -> dict:
    """只有用户把下拉框改成另一个商品时才覆盖会话。回显上轮商品、或停在「未选择」，都不清空历史。"""
    session = dict(session or {})
    shown = session.get("shown_product") or "未选择"
    if dropdown and dropdown != "未选择" and dropdown != shown:
        session["dropdown_product"] = dropdown
        session["product_scope"] = dropdown
        session["products"] = [dropdown]
    elif dropdown and dropdown != "未选择":
        session["dropdown_product"] = dropdown
    return session


def remember_shown(session: dict, shown: str) -> dict:
    session = dict(session)
    session["shown_product"] = shown or "未选择"
    return session


_BUCKETS = [
    ("storage", re.compile(r"保存|存放|避光|冰箱|怎么放|放哪|如何放")),
    ("shelf", re.compile(r"保质|放多久|能放|放多长")),
    ("brew", re.compile(r"冲泡|怎么泡|水温|沸水|开水|蒸")),
    ("wash", re.compile(r"机洗|怎么洗|掉色")),
    ("freight", re.compile(r"包邮|运费")),
    ("price", re.compile(r"(?<!满)多少钱|售价|价格|便宜|优惠")),
    ("spec", re.compile(r"规格|多少克|多大|尺寸|一袋|一罐|多重|包装")),
    ("return", re.compile(r"退货|无理由|拆封")),
    ("shipping", re.compile(r"快递|韵达|顺丰")),
]


_UNKNOWN_ATTRS = [
    ("现货", re.compile(r"现货|有货|库存|缺货")),
    ("产地", re.compile(r"产地|哪里产|哪儿产|产自")),
    ("礼盒", re.compile(r"礼盒|礼装")),
]


def buckets(question: str) -> list[str]:
    return [name for name, pattern in _BUCKETS if pattern.search(question)]


def unknown_attrs(question: str) -> list[str]:
    return [name for name, pattern in _UNKNOWN_ATTRS if pattern.search(question)]


def _bucket(question: str) -> str | None:
    found = buckets(question)
    return found[0] if found else None


def _allowed_scopes(product: str, bucket: str | None) -> set[str] | None:
    if bucket in STORE_INTENTS:
        return {"通用"}
    if bucket == "price" and product in {"", "未选择"}:
        return {"通用"}
    if product in {"", "未选择"}:
        return None
    return member_scopes(product)


def answer_turn(question: str, session: dict | None, index, embedder, client, alpha: float | None = None) -> dict:
    session = dict(session or {})
    question = normalize(question)
    dropdown = session.get("dropdown_product") or "未选择"
    remembered = session.get("product_scope") or "未选择"
    if remembered == "未选择":
        remembered = dropdown
    pending = session.get("pending")
    products = affirmed_products(question)
    switched = False
    if pending == "product" and is_pure_product_reply(question):
        products = affirmed_products(re.sub(r"^(就是|是)+", "", question))
        question = session.get("last_question") or question
        session["pending"] = None
    elif pending == "product" and (buckets(question) or len(products) != 1 or not is_pure_product_reply(question)):
        session["pending"] = None
    if len(products) == 1 and products[0] != remembered and remembered not in {"", "未选择"} and products[0] not in member_scopes(remembered):
        switched = True
    elif not products and session.get("products"):
        products = list(session["products"])
    elif not products and remembered not in {"", "未选择"}:
        products = [remembered]
    product = products[0] if len(products) == 1 else "未选择"
    session["products"] = products
    session["product_scope"] = product
    session["last_question"] = question
    kind = classify(question)
    base = {
        "version": ANSWER_VERSION,
        "question": question,
        "product_scope": product,
        "request_type": kind,
        "evidence_ids": [],
        "evidence": [],
        "llm_called": False,
        "finish_reason": None,
        "render": "template",
        "alpha": index.alpha if alpha is None else alpha,
        "alpha_note": getattr(index, "alpha_note", ""),
        "session": session,
        "switched": switched,
    }
    if kind == "order_action":
        return {**base, "decision": "order_handoff", "text": ORDER_REPLY}
    if kind == "out_of_scope":
        return {**base, "decision": "refuse_oos", "text": OOS_REPLY}

    wanted = buckets(question)
    unknown = unknown_attrs(question)
    if not wanted and unknown:
        who = "、".join(products) if products else "该商品"
        text = f"{who}的{'、'.join(unknown)}，资料里没有，无法确认。"
        return {**base, "decision": "missing", "text": text}
    if not wanted:
        return {
            **base,
            "decision": "ask_attribute",
            "text": "请说明要问价格、规格、保质期、保存、冲泡还是洗涤。没问到的属性，我不会拿其他资料来答。",
        }
    if unknown:
        base["unknown_attrs"] = unknown
    evidence, missing = _collect(question, products, wanted, index, embedder, alpha)
    if not evidence and product in {"", "未选择", "多种"} and missing:
        session["pending"] = "product"
        session["last_question"] = question
        return {**base, "decision": "ask_product", "text": ASK_PRODUCT_REPLY, "session": session}
    if not evidence:
        return {**base, "decision": "missing", "text": MISSING_REPLY, "evidence": []}
    if len(products) == 0 and _needs_choice(evidence):
        session["pending"] = "product"
        session["last_question"] = question
        return {
            **base,
            "decision": "ask_product",
            "text": ASK_PRODUCT_REPLY,
            "evidence": evidence,
            "evidence_ids": [hit["faq_id"] for hit in evidence],
            "session": session,
        }
    prefix = "你这句话说的是别的商品，我改按这个商品回答。\n" if switched else ""
    text = prefix + _fixed(evidence)
    if missing:
        text += "\n" + missing_sentence(missing)
    if unknown:
        who = "、".join(products) if products else "该商品"
        text += f"\n{who}的{'、'.join(unknown)}，资料里没有，无法确认。"
    return {
        **base,
        "decision": "answer",
        "text": text,
        "render": "fixed_fact",
        "llm_called": False,
        "finish_reason": None,
        "evidence": evidence,
        "evidence_ids": [hit["faq_id"] for hit in evidence],
        "session": session,
    }


def _intent_ok(hit: dict, bucket: str | None) -> bool:
    if bucket is None:
        return True
    if bucket == "price":
        return hit.get("intent") in {"spec", "discount"}
    return hit.get("intent") == bucket


_BUCKET_LABEL = {
    "price": "价格",
    "spec": "规格",
    "shelf": "保质期",
    "storage": "保存",
    "brew": "冲泡",
    "wash": "洗涤",
    "return": "退货",
    "freight": "运费",
    "shipping": "快递",
}


def _collect(question, products, wanted, index, embedder, alpha):
    """按「商品 + 所问属性」记录是否答到。同一条资料可以同时覆盖价格和规格。"""
    evidence = []
    seen = set()
    missing = []
    vector = embedder.encode([question], as_query=True).numpy()[0]
    targets = products or [None]
    for bucket in wanted:
        for product in targets:
            if bucket in STORE_INTENTS or (bucket == "price" and product is None):
                scopes = {"通用"}
            elif product:
                scopes = member_scopes(product)
            else:
                scopes = None
            ranked = index.rank(vector, question, alpha=alpha, allowed_scopes=scopes)
            kept = [hit for hit in _keep(question, ranked, index) if _intent_ok(hit, bucket)]
            if product and bucket not in STORE_INTENTS:
                members = member_scopes(product)
                kept = [hit for hit in kept if hit["product_scope"] in members and hit["product_scope"] != "通用"]
            picked = []
            seen_scope = set()
            for hit in kept:
                if hit["product_scope"] in seen_scope:
                    continue
                seen_scope.add(hit["product_scope"])
                picked.append(hit)
            if picked:
                for hit in picked:
                    if hit["faq_id"] not in seen:
                        seen.add(hit["faq_id"])
                        evidence.append(hit)
            elif bucket is not None:
                missing.append((product or "这一项", bucket))
    return evidence, missing


def missing_sentence(missing: list[tuple[str, str]]) -> str:
    parts = [f"{product}的{_BUCKET_LABEL.get(bucket, bucket)}" for product, bucket in missing]
    return "、".join(parts) + "，资料里没有。"


def _keep(question: str, ranked: list[dict], index) -> list[dict]:
    from policy import overlap_ratio, passes_gate

    gate = index.gate
    kept = []
    for hit in ranked:
        if hit.get("cosine", -1) < 0:
            continue
        overlap = overlap_ratio(question, hit["question"] + hit["answer"])
        hit["overlap"] = overlap
        if passes_gate(overlap, hit["cosine"], gate["overlap_min"], gate["cosine_min"], gate.get("overlap_floor", 0)):
            kept.append(hit)
    return kept


def _needs_choice(hits: list[dict]) -> bool:
    scopes = {hit["product_scope"] for hit in hits if hit["product_scope"] != "通用"}
    values = {hit["claim_value"] for hit in hits}
    return len(scopes) > 1 and len(values) > 1


def _pick(hits: list[dict], bucket: str | None) -> list[dict]:
    if bucket == "price":
        specs = [hit for hit in hits if hit.get("intent") in {"spec", "discount"}]
        if specs:
            hits = specs
    elif bucket:
        same = [hit for hit in hits if hit.get("intent") == bucket]
        if same:
            hits = same
    # 同一意图下每个商品留一条，避免用别的商品补齐。
    chosen = []
    seen = set()
    for hit in hits:
        key = (hit.get("intent"), hit.get("product_scope"))
        if key in seen:
            continue
        seen.add(key)
        chosen.append(hit)
        if len(chosen) >= 4:
            break
    return chosen or hits[:1]


def _fixed(evidence: list[dict]) -> str:
    if len(evidence) == 1:
        return evidence[0]["answer"]
    return "\n".join(f"{hit['product_scope']}：{hit['answer']}" for hit in evidence)


def _render(question: str, evidence: list[dict], client) -> tuple[str, str, bool, str | None]:
    fixed = _fixed(evidence)
    if len(evidence) > 1 or client is None:
        return fixed, "fixed_fact", False, None
    result = client.generate_result(_messages(question, evidence))
    if not result.get("ok"):
        return fixed, "fixed_fact", True, result.get("finish_reason")
    text, how = enforce_evidence(result.get("text") or "", evidence)
    return text, how, True, result.get("finish_reason")


def _messages(question: str, evidence: list[dict]) -> list[dict]:
    item = evidence[0]
    system = (
        "只复述资料原句里的期限、金额和是否允许，不要改数字，不要把否定说反。\n"
        "可以加一句口语衔接。不要宣布订单已经办完。"
    )
    user = f"资料：{item['answer']}\n顾客问题：{question}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
