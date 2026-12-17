import re
import unicodedata
from collections import Counter

# 去掉首尾客套之后，整句只剩这些词，才当成寒暄。
# 「有货吗」「不包邮」「可以退」剥掉语气词后仍有内容，不会被丢掉。
_ACK_CORES = {
    "好", "好的", "好好", "嗯", "嗯嗯", "嗯好", "哦", "啊", "噢", "在", "在的",
    "亲", "你好", "您好", "嗨", "hi", "hello", "谢谢", "谢谢你", "谢谢您", "感谢",
    "恩", "是", "是的", "对", "对的", "收到", "明白", "不客气", "没事", "可以",
    "行", "行的", "ok", "okay", "哈哈", "呵呵", "嗯好的",
}
_LEAD = re.compile(r"^(?:亲+|亲亲|您|你好|您好|嗯+|哦+|啊+|噢+|恩+)+")
_TAIL = re.compile(r"(?:亲+|亲亲|您|呀|啊|哦|呢|吧|哈|哟|呦|的|了|哒|滴|嘛|哇|[!！。.~～,，、？?\s])+$")

_SPACE = re.compile(r"\s+")

CATEGORIES = [
    ("退换售后", ("退货", "退款", "换货", "七天", "无理由", "破损", "质量", "坏了", "维修", "售后", "退掉", "退回")),
    ("物流发货", ("快递", "发货", "物流", "韵达", "圆通", "中通", "申通", "顺丰", "邮政", "极兔", "运费", "包邮", "几天到", "到货", "揽收", "派送", "发什么")),
    ("价格优惠", ("优惠", "便宜", "多少钱", "价格", "打折", "折扣", "满减", "券", "元", "块钱", "贵", "少点")),
    ("尺码规格", ("尺码", "尺寸", "大小", "厘米", "颜色", "色差", "材质", "重量", "克", "容量", "型号", "规格")),
    ("库存订单", ("有货", "库存", "现货", "下单", "拍下", "付款", "订单", "预售", "缺货", "补货")),
]


def normalize(text: str) -> str:
    return _SPACE.sub(" ", (text or "").replace("\u3000", " ")).strip()


def is_ack(text: str) -> bool:
    value = normalize(text)
    if not value:
        return True
    previous = None
    while previous != value and value:
        previous = value
        value = _LEAD.sub("", value)
        value = _TAIL.sub("", value)
        value = value.strip()
    core = value.lower()
    return core in _ACK_CORES or core == ""


def group_key(text: str) -> str:
    """近重复分组。小数点夹在数字中间时保留，所以 19.9 和 199 不会并成一组。"""
    value = unicodedata.normalize("NFKC", normalize(text)).lower()
    value = re.sub(r"(?<=\d)\.(?=\d)", "§", value)
    value = re.sub(r"[^\w§]+", "", value, flags=re.UNICODE)
    return value.replace("§", ".")


_INFO_WORDS = (
    "不", "没", "无", "别", "非", "包邮", "邮", "退", "换", "货", "价", "元", "块",
    "天", "斤", "克", "码", "色", "发", "快递", "券", "折", "坏", "破",
    "保存", "存放", "密封", "避光", "纯棉", "机洗", "怎么", "冲泡", "洗涤",
)
_INFO_RE = re.compile(r"\d|(?:不|没|无|别)")


def has_information(text: str) -> bool:
    value = normalize(text)
    if is_ack(value):
        return False
    if _INFO_RE.search(value):
        return True
    return any(word in value for word in _INFO_WORDS)


def categorize(question: str, answer: str) -> str:
    blob = question + " " + answer
    for name, words in CATEGORIES:
        if any(word in blob for word in words):
            return name
    return "其他"


def char_ngrams(text: str) -> list[str]:
    text = _SPACE.sub("", normalize(text))
    if not text:
        return ["<empty>"]
    tokens = list(text)
    tokens.extend(text[i : i + 2] for i in range(len(text) - 1))
    return tokens


def _lcs_len(a: str, b: str) -> int:
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0]
        for j, cb in enumerate(b, start=1):
            if ca == cb:
                cur.append(prev[j - 1] + 1)
            else:
                cur.append(max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def char_f1(pred: str, gold: str) -> float:
    pred = _SPACE.sub("", normalize(pred))
    gold = _SPACE.sub("", normalize(gold))
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    overlap = sum((Counter(pred) & Counter(gold)).values())
    precision = overlap / len(pred)
    recall = overlap / len(gold)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def rouge_l(pred: str, gold: str) -> float:
    pred = _SPACE.sub("", normalize(pred))
    gold = _SPACE.sub("", normalize(gold))
    if not pred or not gold:
        return 0.0
    match = _lcs_len(pred, gold)
    precision = match / len(pred)
    recall = match / len(gold)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def mean(xs: list[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else 0.0
